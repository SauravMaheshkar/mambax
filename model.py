import dataclasses
import functools
import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from einops import einsum, rearrange, repeat
from flax import nnx
from flax.typing import PathParts
from huggingface_hub import hf_hub_download
from jax.typing import DTypeLike
from jaxtyping import Array, Bool, Float, Int
from safetensors import safe_open

from configs.default import Block, Config


def dt_kernel_init(dt_rank: int) -> nnx.Initializer:
    """Uniform in [-dt_rank^-0.5, dt_rank^-0.5], so the projection keeps unit variance."""
    bound = dt_rank**-0.5

    def init(key: Array, shape: tuple[int, ...], dtype=jnp.float32) -> Array:
        return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

    return init


def dt_bias_init(
    dt_min: float = 1e-3, dt_max: float = 1e-1, dt_floor: float = 1e-4
) -> nnx.Initializer:
    """Bias such that softplus(bias) = Δ is log-uniform in [dt_min, dt_max].

    Δ sets each channel's timescale: small Δ remembers long context, large Δ
    tracks the latest input. The default init (bias = 0) pins every channel at
    Δ = softplus(0) ≈ 0.69, so all of them start out forgetting fast.
    """

    def init(key: Array, shape: tuple[int, ...], dtype=jnp.float32) -> Array:
        log_dt = jax.random.uniform(
            key, shape, dtype, minval=jnp.log(dt_min), maxval=jnp.log(dt_max)
        )
        dt = jnp.maximum(jnp.exp(log_dt), dt_floor)
        # Inverse of softplus(x) = log(1 + e^x).
        return dt + jnp.log(-jnp.expm1(-dt))

    return init


def _scan_combine(
    left: tuple[Array, Array], right: tuple[Array, Array]
) -> tuple[Array, Array]:
    """Composes two steps of the linear recurrence h_t = a_t * h_{t-1} + b_t.

    Applying `left` then `right` is the same as one step with
    a = a_l * a_r and b = a_r * b_l + b_r, which is associative, so
    `jax.lax.associative_scan` can evaluate the whole sequence in O(log L) depth.
    """
    a_left, b_left = left
    a_right, b_right = right
    return a_left * a_right, a_right * b_left + b_right


class MixerState(NamedTuple):
    """All a mixer remembers of the tokens before the ones it is given.

    Its size doesn't depend on how many tokens that was, so extending a sequence by
    one token costs the same at any length. Zeros stand for "no tokens yet".
    """

    # The last conv_dim - 1 inputs of the causal convolution.
    conv: Float[Array, "batch context channels"]
    # h after the last token: (batch, hidden, state) for Mamba-1 and
    # (batch, heads, head_dim, state) for Mamba-2.
    ssm: Float[Array, "batch ..."]


def _causal_conv(
    conv: nnx.Conv,
    x: Float[Array, "batch seq channels"],
    context: Float[Array, "batch context channels"],
) -> tuple[Float[Array, "batch seq channels"], Float[Array, "batch context channels"]]:
    """Convolves x preceded by its context, and returns the context for what follows."""
    x = jnp.concatenate([context.astype(x.dtype), x], axis=1)
    return conv(x), x[:, x.shape[1] - context.shape[1] :]


class MambaBlock(nnx.Module):
    """Mamba block."""

    def __init__(
        self,
        *,
        model_dim: int,
        hidden_dim: int,
        conv_dim: int,
        dt_rank: int,
        state_dim: int,
        use_bias: bool = False,
        conv_bias: bool = True,
        scan_chunk_size: int = 32,
        dtype: DTypeLike = jnp.float32,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.conv_dim = conv_dim
        self.dt_rank = dt_rank
        self.state_dim = state_dim
        self.use_bias = use_bias
        self.conv_bias = conv_bias
        self.scan_chunk_size = scan_chunk_size
        self.dtype = dtype

        self.in_proj = nnx.Linear(
            in_features=model_dim,
            out_features=hidden_dim * 2,
            use_bias=use_bias,
            dtype=dtype,
            rngs=rngs,
        )

        # Depthwise, and causal because `_causal_conv` prepends the past conv_dim - 1
        # steps instead of padding here.
        self.conv1d = nnx.Conv(
            in_features=hidden_dim,
            out_features=hidden_dim,
            use_bias=conv_bias,
            kernel_size=conv_dim,
            feature_group_count=hidden_dim,
            padding="VALID",
            dtype=dtype,
            rngs=rngs,
        )

        self.x_proj = nnx.Linear(
            in_features=hidden_dim,
            out_features=dt_rank + state_dim * 2,
            use_bias=False,
            dtype=dtype,
            rngs=rngs,
        )

        # Kept in float32 whatever the compute dtype: Δ sets the decay exp(ΔA), and
        # bf16's 8 mantissa bits would visibly distort long timescales.
        self.dt_proj = nnx.Linear(
            in_features=dt_rank,
            out_features=hidden_dim,
            use_bias=True,
            kernel_init=dt_kernel_init(dt_rank),
            bias_init=dt_bias_init(),
            rngs=rngs,
        )

        A = repeat(
            jnp.arange(1, state_dim + 1, dtype=jnp.float32),
            "n -> d n",
            d=hidden_dim,
        )
        self.A_log = nnx.Param(jnp.log(A))
        self.D = nnx.Param(jnp.ones(hidden_dim))

        self.out_proj = nnx.Linear(
            in_features=hidden_dim,
            out_features=model_dim,
            use_bias=use_bias,
            dtype=dtype,
            rngs=rngs,
        )

    def init_state(self, batch_size: int) -> MixerState:
        return MixerState(
            conv=jnp.zeros((batch_size, self.conv_dim - 1, self.hidden_dim), self.dtype),
            ssm=jnp.zeros((batch_size, self.hidden_dim, self.state_dim), jnp.float32),
        )

    @jax.named_scope("mamba_block")
    def __call__(
        self, x: Float[Array, "batch seq model_dim"], state: MixerState
    ) -> tuple[Float[Array, "batch seq model_dim"], MixerState]:
        x, res = jnp.split(self.in_proj(x), [self.hidden_dim], axis=-1)

        x, context = _causal_conv(self.conv1d, x, state.conv)
        y, h = self.ssm(nnx.silu(x), state.ssm)
        y = y * nnx.silu(res)
        return self.out_proj(y), MixerState(conv=context, ssm=h)

    def ssm(
        self,
        x: Float[Array, "batch seq hidden_dim"],
        h: Float[Array, "batch hidden_dim state_dim"],
    ) -> tuple[
        Float[Array, "batch seq hidden_dim"], Float[Array, "batch hidden_dim state_dim"]
    ]:
        A = -jnp.exp(self.A_log[...])

        (delta, B, C) = jnp.split(
            self.x_proj(x), [self.dt_rank, self.dt_rank + self.state_dim], axis=-1
        )
        delta = nnx.softplus(self.dt_proj(delta.astype(jnp.float32)))

        # The recurrence accumulates over the whole sequence, so it runs in float32.
        f32 = jnp.float32
        y, h = self.selective_scan(
            x.astype(f32),
            delta,
            A,
            B.astype(f32),
            C.astype(f32),
            self.D[...],
            h,
            chunk_size=self.scan_chunk_size,
        )
        return y.astype(x.dtype), h

    @staticmethod
    def selective_scan(
        u: Float[Array, "batch seq hidden_dim"],
        delta: Float[Array, "batch seq hidden_dim"],
        A: Float[Array, "hidden_dim state_dim"],
        B: Float[Array, "batch seq state_dim"],
        C: Float[Array, "batch seq state_dim"],
        D: Float[Array, " hidden_dim"],
        h0: Float[Array, "batch hidden_dim state_dim"],
        chunk_size: int,
    ) -> tuple[
        Float[Array, "batch seq hidden_dim"], Float[Array, "batch hidden_dim state_dim"]
    ]:
        """Runs the discretized SSM over the sequence from h0, returns y and the last h.

        h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t u_t
        y_t = C_t h_t + D u_t

        A whole-sequence scan keeps several (batch, seq, hidden, state) tensors
        alive for the backward pass, per layer. Instead the sequence is split into
        chunks: each chunk runs as an associative scan seeded with the incoming
        state, only that state crosses chunk boundaries, and chunks are recomputed
        in the backward pass. Memory is ~(batch, hidden, state) * (seq / chunk_size)
        saved states plus one chunk's worth of temporaries:

                 chunk 0           chunk 1           chunk 2
              [t_0 .. t_c-1]    [t_c .. t_2c-1]   [t_2c .. ]
                    | scan            | scan            | scan
            h0 -----+------> h_c -----+------> h_2c ----+------> ...
                             (saved)           (saved)
        """
        seq_len = u.shape[1]
        chunk_size = min(chunk_size, seq_len)
        # Padded steps come last and their outputs are sliced off, so they can't
        # leak into real positions. Their Δ = 0 also leaves the final h untouched.
        pad = ((0, 0), (0, -seq_len % chunk_size), (0, 0))
        chunks = tuple(
            rearrange(jnp.pad(t, pad), "b (c l) x -> c b l x", l=chunk_size)
            for t in (u, delta, B, C)
        )

        @jax.checkpoint
        def scan_chunk(h, chunk):
            u_c, delta_c, B_c, C_c = chunk
            deltaA = jnp.exp(einsum(delta_c, A, "b l d, d n -> b l d n"))
            deltaB_u = einsum(delta_c, B_c, u_c, "b l d, b l n, b l d -> b l d n")
            # decay_t = prod of deltaA up to t, h_local_t = state if h started at 0.
            decay, h_local = jax.lax.associative_scan(
                _scan_combine, (deltaA, deltaB_u), axis=1
            )
            h_chunk = decay * h[:, None] + h_local
            return h_chunk[:, -1], einsum(h_chunk, C_c, "b l d n, b l n -> b l d")

        h, y = jax.lax.scan(scan_chunk, h0, chunks)
        y = rearrange(y, "c b l d -> b (c l) d")[:, :seq_len]
        return y + u * D, h


def _segment_sums(a: Float[Array, "... chunk"]) -> Float[Array, "... chunk chunk"]:
    """out[..., t, s] = a[s+1] + ... + a[t] for s <= t, and -inf above the diagonal.

    exp() of it is the decay from step s to step t within a chunk. Summing masked
    copies, instead of subtracting cumulative sums, keeps long chunks accurate.
    """
    length = a.shape[-1]
    below = jnp.tril(jnp.ones((length, length), bool), -1)
    sums = jnp.cumsum(jnp.where(below, a[..., :, None], 0.0), axis=-2)
    return jnp.where(jnp.tril(jnp.ones((length, length), bool)), sums, -jnp.inf)


class GatedRMSNorm(nnx.Module):
    """RMSNorm(y * silu(z)) per group of channels, Mamba-2's norm before out_proj."""

    def __init__(
        self, num_features: int, *, num_groups: int, epsilon: float, dtype: DTypeLike
    ):
        self.num_groups = num_groups
        self.epsilon = epsilon
        self.dtype = dtype
        self.scale = nnx.Param(jnp.ones(num_features))

    def __call__(
        self, y: Float[Array, "... hidden"], z: Float[Array, "... hidden"]
    ) -> Float[Array, "... hidden"]:
        f32 = jnp.float32
        gated = y.astype(f32) * nnx.silu(z.astype(f32))
        groups = rearrange(gated, "... (g d) -> ... g d", g=self.num_groups)
        groups = groups * jax.lax.rsqrt(
            jnp.mean(groups**2, axis=-1, keepdims=True) + self.epsilon
        )
        normed = rearrange(groups, "... g d -> ... (g d)") * self.scale[...]
        return normed.astype(self.dtype)


class Mamba2Block(nnx.Module):
    """Mamba-2 block (Dao & Gu, 2024): a scalar decay per head turns the scan into
    matmuls within chunks (SSD), which suits tensor cores and TPU MXUs.

        in_proj -> z | x B C | dt
        x B C -> causal depthwise conv -> silu
        y = SSD(x, dt, A, B, C) + D x       (heads of head_dim channels)
        out_proj(RMSNorm(y * silu(z)))
    """

    def __init__(
        self,
        *,
        model_dim: int,
        hidden_dim: int,
        conv_dim: int,
        state_dim: int,
        head_dim: int,
        num_groups: int,
        use_bias: bool = False,
        conv_bias: bool = True,
        norm_eps: float = 1e-5,
        scan_chunk_size: int = 256,
        dtype: DTypeLike = jnp.float32,
        rngs: nnx.Rngs,
    ):
        super().__init__()
        if hidden_dim % head_dim:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be a multiple of head_dim ({head_dim})"
            )
        num_heads = hidden_dim // head_dim
        if num_heads % num_groups:
            raise ValueError(
                f"num_heads ({num_heads}) must be a multiple of num_groups ({num_groups})"
            )

        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.conv_dim = conv_dim
        self.state_dim = state_dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_groups = num_groups
        self.scan_chunk_size = scan_chunk_size
        self.dtype = dtype

        conv_channels = hidden_dim + 2 * num_groups * state_dim
        self.conv_channels = conv_channels
        self.in_proj = nnx.Linear(
            in_features=model_dim,
            out_features=hidden_dim + conv_channels + num_heads,
            use_bias=use_bias,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv1d = nnx.Conv(
            in_features=conv_channels,
            out_features=conv_channels,
            use_bias=conv_bias,
            kernel_size=conv_dim,
            feature_group_count=conv_channels,
            padding="VALID",
            dtype=dtype,
            rngs=rngs,
        )
        self.dt_bias = nnx.Param(dt_bias_init()(rngs.params(), (num_heads,)))
        # Decay rates A = -exp(A_log) spread uniformly over [1, 16], as in Mamba-2.
        self.A_log = nnx.Param(
            jnp.log(jax.random.uniform(rngs.params(), (num_heads,), minval=1, maxval=16))
        )
        self.D = nnx.Param(jnp.ones(num_heads))
        self.norm = GatedRMSNorm(
            hidden_dim, num_groups=num_groups, epsilon=norm_eps, dtype=dtype
        )
        self.out_proj = nnx.Linear(
            in_features=hidden_dim,
            out_features=model_dim,
            use_bias=use_bias,
            dtype=dtype,
            rngs=rngs,
        )

    def init_state(self, batch_size: int) -> MixerState:
        ssm_shape = (batch_size, self.num_heads, self.head_dim, self.state_dim)
        return MixerState(
            conv=jnp.zeros(
                (batch_size, self.conv_dim - 1, self.conv_channels), self.dtype
            ),
            ssm=jnp.zeros(ssm_shape, jnp.float32),
        )

    @jax.named_scope("mamba2_block")
    def __call__(
        self, u: Float[Array, "batch seq model_dim"], state: MixerState
    ) -> tuple[Float[Array, "batch seq model_dim"], MixerState]:
        z, xBC, dt = jnp.split(
            self.in_proj(u),
            [self.hidden_dim, self.hidden_dim + self.conv_channels],
            axis=-1,
        )
        xBC, context = _causal_conv(self.conv1d, xBC, state.conv)
        x, B, C = jnp.split(
            nnx.silu(xBC),
            [self.hidden_dim, self.hidden_dim + self.num_groups * self.state_dim],
            axis=-1,
        )

        # Like the Mamba-1 scan, the recurrence and Δ run in float32.
        f32 = jnp.float32
        x = rearrange(x, "b l (h p) -> b l h p", p=self.head_dim).astype(f32)
        B, C = (
            rearrange(t, "b l (g n) -> b l g n", g=self.num_groups).astype(f32)
            for t in (B, C)
        )
        dt = nnx.softplus(dt.astype(f32) + self.dt_bias[...])
        A = -jnp.exp(self.A_log[...])

        y, h = self.ssd(x, dt, A, B, C, state.ssm, chunk_size=self.scan_chunk_size)
        y = y + x * self.D[...][:, None]
        # The norm takes float32 y and returns the compute dtype for out_proj.
        y = rearrange(y, "b l h p -> b l (h p)")
        return self.out_proj(self.norm(y, z)), MixerState(conv=context, ssm=h)

    @staticmethod
    def ssd(
        x: Float[Array, "batch seq heads head_dim"],
        dt: Float[Array, "batch seq heads"],
        A: Float[Array, " heads"],
        B: Float[Array, "batch seq groups state_dim"],
        C: Float[Array, "batch seq groups state_dim"],
        h0: Float[Array, "batch heads head_dim state_dim"],
        chunk_size: int,
    ) -> tuple[
        Float[Array, "batch seq heads head_dim"],
        Float[Array, "batch heads head_dim state_dim"],
    ]:
        """The state space duality (SSD) form of the per-head scalar-decay SSM.

        Runs from h0 and returns y and the last h.

        h_t = exp(Δ_t A) h_{t-1} + Δ_t x_t B_t^T     (h: head_dim x state_dim)
        y_t = h_t C_t

        Within a chunk the recurrence unrolls into masked attention-like matmuls,
        y = (C B^T ∘ decay) (Δ x), quadratic in the chunk length. Chunks then hand
        their final state to the next, as in the Mamba-1 chunked scan, and are
        recomputed in the backward pass so memory stays ~one chunk:

                 chunk 0             chunk 1
              [matmuls in c]      [matmuls in c]
            h0 -------+-----> h_c -----+-----> h_2c ...
        """
        seq_len, heads = x.shape[1:3]
        chunk_size = min(chunk_size, seq_len)
        groups = B.shape[2]
        # Head i reads the B and C of group i // (heads / groups).
        B, C = (jnp.repeat(t, heads // groups, axis=2) for t in (B, C))
        # Padded steps have Δ = 0: no decay and no input, so they change nothing
        # and their outputs are sliced off.
        pad = -seq_len % chunk_size
        chunks = tuple(
            rearrange(
                jnp.pad(t, ((0, 0), (0, pad)) + ((0, 0),) * (t.ndim - 2)),
                "b (c l) ... -> c b l ...",
                l=chunk_size,
            )
            for t in (x, dt, B, C)
        )

        @jax.checkpoint
        def ssd_chunk(h, chunk):
            x_c, dt_c, B_c, C_c = chunk
            log_decay = rearrange(dt_c * A, "b l h -> b h l")
            cumulative = jnp.cumsum(log_decay, axis=-1)
            x_dt = x_c * dt_c[..., None]

            # Within the chunk: y_t = sum_{s <= t} C_t.B_s decay(s -> t) Δ_s x_s.
            decay = jnp.exp(_segment_sums(log_decay))
            y = einsum(
                C_c, B_c, decay, x_dt, "b t h n, b s h n, b h t s, b s h p -> b t h p"
            )
            # From the carried state: y_t += decay(start -> t) h C_t.
            y = y + einsum(
                C_c, h, jnp.exp(cumulative), "b t h n, b h p n, b h t -> b t h p"
            )
            # Carry: decay the state through the chunk and add what it absorbed.
            to_end = jnp.exp(cumulative[..., -1:] - cumulative)
            h = h * jnp.exp(cumulative[..., -1])[..., None, None] + einsum(
                B_c, to_end, x_dt, "b s h n, b h s, b s h p -> b h p n"
            )
            return h, y

        h, y = jax.lax.scan(ssd_chunk, h0, chunks)
        return rearrange(y, "c b l h p -> b (c l) h p")[:, :seq_len], h


class ResidualBlock(nnx.Module):
    """Pre-norm residual around a mixer (a Mamba-1 or Mamba-2 block)."""

    def __init__(
        self,
        mixer: "MambaBlock | Mamba2Block",
        *,
        model_dim: int,
        norm_eps: float = 1e-5,
        dtype: DTypeLike = jnp.float32,
        rngs: nnx.Rngs,
    ):
        super().__init__()
        self.mixer = mixer
        self.norm = nnx.RMSNorm(
            num_features=model_dim, epsilon=norm_eps, dtype=dtype, rngs=rngs
        )

    def __call__(
        self, x: Float[Array, "batch seq model_dim"], state: MixerState
    ) -> tuple[Float[Array, "batch seq model_dim"], MixerState]:
        y, state = self.mixer(self.norm(x), state)
        # x is the float32 residual stream, so the sum promotes back to float32.
        return y + x, state


def _sample(
    key: Array,
    logits: Float[Array, "batch vocab_size"],
    temperature: float,
    top_k: int | None,
) -> Int[Array, " batch"]:
    """Draws a token per row, among its `top_k` likeliest if set."""
    if top_k is not None:
        kth_largest = jax.lax.top_k(logits, top_k)[0][:, -1:]
        logits = jnp.where(logits < kth_largest, -jnp.inf, logits)
    return jax.random.categorical(key, logits / temperature, axis=-1)


class Mamba(nnx.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        model_dim: int,
        hidden_dim: int,
        conv_dim: int,
        dt_rank: int,
        state_dim: int,
        num_layers: int,
        block: Block = Block.MAMBA1,
        head_dim: int = 64,
        num_groups: int = 1,
        use_bias: bool = False,
        conv_bias: bool = True,
        norm_eps: float = 1e-5,
        scan_chunk_size: int = 32,
        dtype: DTypeLike = jnp.float32,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.conv_dim = conv_dim
        self.dt_rank = dt_rank
        self.state_dim = state_dim
        self.num_layers = num_layers
        self.block = block
        self.use_bias = use_bias
        self.conv_bias = conv_bias

        self.embedding = nnx.Embed(
            num_embeddings=vocab_size,
            features=model_dim,
            dtype=dtype,
            rngs=rngs,
        )

        def mixer() -> MambaBlock | Mamba2Block:
            match block:
                case Block.MAMBA1:
                    return MambaBlock(
                        model_dim=model_dim,
                        hidden_dim=hidden_dim,
                        conv_dim=conv_dim,
                        dt_rank=dt_rank,
                        state_dim=state_dim,
                        use_bias=use_bias,
                        conv_bias=conv_bias,
                        scan_chunk_size=scan_chunk_size,
                        dtype=dtype,
                        rngs=rngs,
                    )
                case Block.MAMBA2:
                    return Mamba2Block(
                        model_dim=model_dim,
                        hidden_dim=hidden_dim,
                        conv_dim=conv_dim,
                        state_dim=state_dim,
                        head_dim=head_dim,
                        num_groups=num_groups,
                        use_bias=use_bias,
                        conv_bias=conv_bias,
                        norm_eps=norm_eps,
                        scan_chunk_size=scan_chunk_size,
                        dtype=dtype,
                        rngs=rngs,
                    )

        self.layers = nnx.List(
            [
                ResidualBlock(
                    mixer(),
                    model_dim=model_dim,
                    norm_eps=norm_eps,
                    dtype=dtype,
                    rngs=rngs,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.norm_f = nnx.RMSNorm(
            num_features=model_dim, epsilon=norm_eps, dtype=dtype, rngs=rngs
        )

    @classmethod
    def from_config(cls, config: Config, *, rngs: nnx.Rngs) -> "Mamba":
        return cls(
            vocab_size=config.padded_vocab_size,
            model_dim=config.model_dim,
            hidden_dim=config.hidden_dim,
            conv_dim=config.conv_dim,
            dt_rank=config.resolved_dt_rank,
            state_dim=config.state_dim,
            num_layers=config.num_layers,
            block=config.block,
            head_dim=config.head_dim,
            num_groups=config.num_groups,
            use_bias=config.use_bias,
            conv_bias=config.conv_bias,
            norm_eps=config.norm_eps,
            scan_chunk_size=config.scan_chunk_size,
            dtype=jnp.dtype(config.compute_dtype),
            rngs=rngs,
        )

    def __call__(
        self, x: Int[Array, "batch seq"]
    ) -> Float[Array, "batch seq vocab_size"]:
        hidden, _ = self._backbone(x, self.init_state(x.shape[0]))
        return self._logits(hidden)

    def init_state(self, batch_size: int) -> list[MixerState]:
        """The state before any token, one entry per layer."""
        return [layer.mixer.init_state(batch_size) for layer in self.layers]

    def advance(
        self, tokens: Int[Array, "batch seq"], state: list[MixerState]
    ) -> tuple[Float[Array, "batch vocab_size"], list[MixerState]]:
        """Extends the sequence behind `state`, returns the next token's logits.

        Takes a whole prompt or a single token alike: feeding a sequence in pieces
        gives the same logits as feeding it at once.
        """
        hidden, state = self._backbone(tokens, state)
        return self._logits(hidden[:, -1]), state

    def generate(
        self,
        prompt: Int[Array, "batch seq"],
        *,
        max_new_tokens: int,
        key: Array | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
    ) -> Int[Array, "batch max_new_tokens"]:
        """Continues each prompt, returning only the new tokens.

        Samples with `key`, among the `top_k` likeliest tokens if set. Temperature 0
        is greedy and needs no key. A row that produces `eos_id` is filled with it
        from there on, and generation stops early once every row has.

        Prompts in a batch must have the same length: padding would enter the state
        like any other token. Compiles once per prompt shape and set of options.
        """
        if prompt.shape[1] == 0:
            raise ValueError("prompt is empty, start it with e.g. an EOS token")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        if temperature < 0:
            raise ValueError(f"temperature must not be negative, got {temperature}")
        if temperature > 0 and key is None:
            raise ValueError("sampling needs a key, or temperature=0 for greedy decoding")
        if top_k is not None and not 1 <= top_k <= self.vocab_size:
            raise ValueError(f"top_k must be in [1, {self.vocab_size}], got {top_k}")
        return self._generate(prompt, key, max_new_tokens, temperature, top_k, eos_id)

    @functools.partial(nnx.jit, static_argnums=(3, 4, 5, 6))
    def _generate(
        self,
        prompt: Int[Array, "batch seq"],
        key: Array | None,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        eos_id: int | None,
    ) -> Int[Array, "batch max_new_tokens"]:
        def next_token(logits: Float[Array, "batch vocab_size"], i: Int[Array, ""] | int):
            if key is None or temperature == 0:
                token = jnp.argmax(logits, axis=-1)
            else:
                token = _sample(jax.random.fold_in(key, i), logits, temperature, top_k)
            return token.astype(prompt.dtype)

        def is_eos(token: Int[Array, " batch"]) -> Bool[Array, " batch"]:
            return jnp.zeros(token.shape, bool) if eos_id is None else token == eos_id

        def unfinished(carry) -> Bool[Array, ""]:
            i, _, _, done, _ = carry
            return (i < max_new_tokens) & ~jnp.all(done)

        def extend(carry):
            i, token, tokens, done, state = carry
            logits, state = self.advance(token[:, None], state)
            token = next_token(logits, i)
            if eos_id is not None:
                token = jnp.where(done, eos_id, token)
            return i + 1, token, tokens.at[:, i].set(token), done | is_eos(token), state

        batch = prompt.shape[0]
        logits, state = self.advance(prompt, self.init_state(batch))
        token = next_token(logits, 0)
        # Steps skipped by stopping early keep this fill, which is only ever EOS.
        fill = 0 if eos_id is None else eos_id
        tokens = jnp.full((batch, max_new_tokens), fill, prompt.dtype)
        tokens = tokens.at[:, 0].set(token)
        carry = (jnp.int32(1), token, tokens, is_eos(token), state)
        return jax.lax.while_loop(unfinished, extend, carry)[2]

    def _backbone(
        self, tokens: Int[Array, "batch seq"], state: list[MixerState]
    ) -> tuple[Float[Array, "batch seq model_dim"], list[MixerState]]:
        # Params are float32 and matmuls run in the compute dtype, while the
        # residual stream, the scan and the logits stay float32 (mixed precision,
        # like Mamba's residual_in_fp32).
        x = self.embedding(tokens).astype(jnp.float32)
        new_state = []
        for layer, layer_state in zip(self.layers, state, strict=True):
            x, layer_state = layer(x, layer_state)
            new_state.append(layer_state)
        return x, new_state

    def _logits(
        self, hidden: Float[Array, "... model_dim"]
    ) -> Float[Array, "... vocab_size"]:
        # Output projection is tied to the embedding weights.
        return self.embedding.attend(self.norm_f(hidden)).astype(jnp.float32)

    @property
    def num_params(self) -> int:
        return sum(p.size for p in jax.tree.leaves(nnx.state(self, nnx.Param)))

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        revision: str | None = None,
        token: str | None = None,
    ) -> "Mamba":
        """Loads a `transformers`-format checkpoint, e.g. `state-spaces/mamba-130m-hf`.

        Loading is strict: any missing, unexpected or mis-shaped parameter raises.
        """

        def download(filename: str) -> str:
            return hf_hub_download(
                repo_id=repo_id, filename=filename, revision=revision, token=token
            )

        with open(download("config.json")) as f:
            hf_config = json.load(f)

        config = _config_from_hf(hf_config)

        # Every weight gets overwritten, so skip the random init.
        model = nnx.eval_shape(lambda: cls.from_config(config, rngs=nnx.Rngs(0)))
        expected = {
            path: param.shape for path, param in nnx.state(model, nnx.Param).flat_state()
        }

        with safe_open(download("model.safetensors"), framework="flax") as f:
            loaded = dict(_hf_to_nnx(key, f.get_tensor(key)) for key in f.keys())

        missing = sorted(map(str, expected.keys() - loaded.keys()))
        unexpected = sorted(map(str, loaded.keys() - expected.keys()))
        mismatched = sorted(
            f"{path}: expected {expected[path]}, got {loaded[path].shape}"
            for path in expected.keys() & loaded.keys()
            if expected[path] != loaded[path].shape
        )
        if missing or unexpected or mismatched:
            raise ValueError(
                f"Checkpoint {repo_id} does not match the model.\n"
                f"Missing: {missing}\nUnexpected: {unexpected}\nMismatched: {mismatched}"
            )

        nnx.update(model, nnx.State.from_flat_path(loaded))
        return model


def _config_from_hf(hf_config: dict) -> Config:
    """Our config for a `transformers` Mamba or Mamba2 config.json."""
    shared = Config(
        vocab_size=hf_config["vocab_size"],
        model_dim=hf_config["hidden_size"],
        num_layers=hf_config["num_hidden_layers"],
        state_dim=hf_config["state_size"],
        expand=hf_config["expand"],
        conv_dim=hf_config["conv_kernel"],
        use_bias=hf_config["use_bias"],
        conv_bias=hf_config["use_conv_bias"],
        norm_eps=hf_config["layer_norm_epsilon"],
    )
    match hf_config["model_type"]:
        case "mamba":
            return dataclasses.replace(shared, dt_rank=hf_config["time_step_rank"])
        case "mamba2":
            # We don't clamp Δ, so refuse checkpoints trained with a clamp.
            if hf_config.get("time_step_limit", [0.0, math.inf]) != [0.0, math.inf]:
                raise NotImplementedError(
                    f"time_step_limit {hf_config['time_step_limit']} is not supported"
                )
            config = dataclasses.replace(
                shared,
                block=Block.MAMBA2,
                head_dim=hf_config["head_dim"],
                num_groups=hf_config["n_groups"],
                scan_chunk_size=hf_config["chunk_size"],
            )
            if config.hidden_dim // config.head_dim != hf_config["num_heads"]:
                raise ValueError(
                    f"num_heads {hf_config['num_heads']} != "
                    f"hidden_dim {config.hidden_dim} / head_dim {config.head_dim}"
                )
            return config
        case model_type:
            raise ValueError(f"unsupported model_type {model_type!r}")


def _hf_to_nnx(key: str, tensor: Array) -> tuple[PathParts, Array]:
    """Maps a `transformers` Mamba tensor to its NNX parameter path and layout.

    torch Linear stores (out, in) and depthwise Conv1d stores (out, 1, kernel),
    while NNX expects (in, out) and (kernel, 1, out) respectively.
    """
    *module, leaf = key.removeprefix("backbone.").split(".")
    path = tuple(int(part) if part.isdigit() else part for part in module)

    if path == ("embeddings",):
        return ("embedding", "embedding"), tensor
    if leaf != "weight":
        return (*path, leaf), tensor
    if path[-1] in ("norm", "norm_f"):
        return (*path, "scale"), tensor
    if path[-1] == "conv1d":
        return (*path, "kernel"), tensor.transpose(2, 1, 0)
    return (*path, "kernel"), tensor.T
