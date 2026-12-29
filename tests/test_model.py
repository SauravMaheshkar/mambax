import functools
from typing import Any

import jax
import jax.extend
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from configs.default import Block, Config, Dtype
from model import Mamba, Mamba2Block, MambaBlock, _sample, dt_bias_init


PRETRAINED_REPO = "state-spaces/mamba-130m-hf"
# state-spaces/mamba2-130m converted to the `transformers` layout (the original is
# a pickled torch checkpoint), by the author of transformers' Mamba2 port.
PRETRAINED_MAMBA2_REPO = "AntonV/mamba2-130m-hf"
PRETRAINED_MAMBA2_REVISION = "05e8773fc4ac1cd067e8a18a5c45372ce5178405"


@pytest.fixture(scope="module")
def tiny_model() -> Mamba:
    config = Config(vocab_size=64, model_dim=16, num_layers=2, state_dim=4)
    return Mamba.from_config(config, rngs=nnx.Rngs(0))


@pytest.fixture(scope="module")
def tiny_mamba2() -> Mamba:
    config = Config(
        vocab_size=64,
        model_dim=16,
        num_layers=2,
        state_dim=4,
        block=Block.MAMBA2,
        head_dim=8,
        num_groups=2,
        scan_chunk_size=8,
    )
    return Mamba.from_config(config, rngs=nnx.Rngs(0))


@pytest.fixture(scope="module")
def pretrained_model() -> Mamba:
    return Mamba.from_pretrained(PRETRAINED_REPO)


@pytest.fixture(scope="module")
def pretrained_mamba2() -> Mamba:
    return Mamba.from_pretrained(
        PRETRAINED_MAMBA2_REPO, revision=PRETRAINED_MAMBA2_REVISION
    )


def sequential_scan(u, delta, A, B, C, D, h) -> tuple[np.ndarray, np.ndarray]:
    """Step-by-step reference for the selective scan, written straight from the paper."""
    ys = []
    for t in range(u.shape[1]):
        dt = delta[:, t, :, None]
        h = np.exp(dt * A) * h + dt * B[:, t, None, :] * u[:, t, :, None]
        ys.append((h * C[:, t, None, :]).sum(-1) + D * u[:, t])
    return np.stack(ys, axis=1), h


def scan_inputs(batch: int, seq_len: int, hidden: int, state: int, seed: int = 0):
    keys = jax.random.split(jax.random.key(seed), 7)
    return (
        jax.random.normal(keys[0], (batch, seq_len, hidden)),
        jax.nn.softplus(jax.random.normal(keys[1], (batch, seq_len, hidden))),
        -jnp.exp(jax.random.normal(keys[2], (hidden, state))),
        jax.random.normal(keys[3], (batch, seq_len, state)),
        jax.random.normal(keys[4], (batch, seq_len, state)),
        jax.random.normal(keys[5], (hidden,)),
        jax.random.normal(keys[6], (batch, hidden, state)),
    )


# One token, a padded last chunk, whole chunks, and a chunk longer than the sequence.
SCAN_LAYOUTS = pytest.mark.parametrize(
    ("seq_len", "chunk_size"), [(1, 32), (7, 3), (64, 32), (64, 100)]
)


@SCAN_LAYOUTS
def test_selective_scan_matches_sequential_reference(seq_len: int, chunk_size: int):
    inputs = scan_inputs(batch=2, seq_len=seq_len, hidden=8, state=4, seed=seq_len)

    y, h = MambaBlock.selective_scan(*inputs, chunk_size=chunk_size)
    expected_y, expected_h = sequential_scan(*map(np.asarray, inputs))

    np.testing.assert_allclose(y, expected_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(h, expected_h, rtol=1e-5, atol=1e-5)


def test_chunked_scan_gradients_match_single_chunk():
    """The carried state and per-chunk recomputation must be invisible to autodiff."""
    inputs = scan_inputs(batch=2, seq_len=48, hidden=8, state=4)

    def loss(chunk: int):
        return lambda *args: jnp.sum(
            MambaBlock.selective_scan(*args, chunk_size=chunk)[0] ** 2
        )

    argnums = tuple(range(len(inputs)))
    expected = jax.grad(loss(48), argnums=argnums)(*inputs)
    actual = jax.grad(loss(5), argnums=argnums)(*inputs)

    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-5)


def scan_backward_temp_bytes(seq_len: int, batch: int, hidden: int, state: int) -> int:
    inputs = scan_inputs(batch, seq_len, hidden, state)

    def loss(*args):
        return jnp.sum(MambaBlock.selective_scan(*args, chunk_size=32)[0])

    grad = jax.jit(jax.grad(loss, argnums=tuple(range(len(inputs)))))
    memory = grad.lower(*inputs).compile().memory_analysis()
    assert memory is not None
    return memory.temp_size_in_bytes


def test_scan_backward_memory_does_not_scale_with_state_sequence():
    """Regression guard for the chunked scan, from XLA's compiled memory plan.

    A whole-sequence scan keeps ~11 (batch, seq, hidden, state) tensors alive in
    the backward pass (706MB at seq 4096 here) and grows 4x when seq grows 4x.
    Chunked, only (batch, seq, hidden)-sized inputs and gradients grow with seq.
    """
    batch, hidden, state = 4, 64, 16
    one_state_sequence = batch * 4096 * hidden * state * 4

    short = scan_backward_temp_bytes(1024, batch, hidden, state)
    long = scan_backward_temp_bytes(4096, batch, hidden, state)

    assert long < 0.5 * one_state_sequence
    assert long < 3 * short


def test_dt_bias_init_is_log_uniform_between_bounds():
    dt_min, dt_max = 1e-3, 1e-1
    bias = dt_bias_init(dt_min, dt_max)(jax.random.key(0), (100_000,))
    log_dt = np.log(np.asarray(jax.nn.softplus(bias)))

    assert log_dt.min() >= np.log(dt_min) - 1e-4
    assert log_dt.max() <= np.log(dt_max) + 1e-4
    quartiles = np.quantile(log_dt, [0.25, 0.5, 0.75])
    expected = np.log(dt_min) + np.array([0.25, 0.5, 0.75]) * np.log(dt_max / dt_min)
    np.testing.assert_allclose(quartiles, expected, atol=0.05)


def test_dt_bias_init_clamps_to_floor():
    bias = dt_bias_init(dt_min=1e-8, dt_max=1e-6, dt_floor=1e-4)(
        jax.random.key(0), (1_000,)
    )
    np.testing.assert_allclose(jax.nn.softplus(bias), 1e-4, rtol=1e-4)


def test_dt_proj_uses_mamba_init(tiny_model: Mamba):
    mixer = tiny_model.layers[0].mixer
    assert isinstance(mixer, MambaBlock)
    dt_proj = mixer.dt_proj
    assert dt_proj.bias is not None
    dt = jax.nn.softplus(dt_proj.bias[...])

    assert jnp.all((dt >= 1e-3 * (1 - 1e-4)) & (dt <= 1e-1 * (1 + 1e-4)))
    assert jnp.all(jnp.abs(dt_proj.kernel[...]) <= tiny_model.dt_rank**-0.5)


def all_equations(jaxpr: jax.extend.core.Jaxpr):
    """Every equation, including those inside scans, remat and nested jits."""
    for eqn in jaxpr.eqns:
        yield eqn
        for param in eqn.params.values():
            for sub in param if isinstance(param, (tuple, list)) else [param]:
                if isinstance(sub, jax.extend.core.ClosedJaxpr):
                    yield from all_equations(sub.jaxpr)
                elif isinstance(sub, jax.extend.core.Jaxpr):
                    yield from all_equations(sub)


@pytest.fixture(scope="module")
def bf16_model() -> Mamba:
    config = Config(
        vocab_size=64,
        model_dim=16,
        num_layers=2,
        state_dim=4,
        compute_dtype=Dtype.BFLOAT16,
    )
    return Mamba.from_config(config, rngs=nnx.Rngs(0))


def test_bf16_keeps_float32_params_and_logits(bf16_model: Mamba):
    params = jax.tree.leaves(nnx.state(bf16_model, nnx.Param))
    assert {p.dtype for p in params} == {jnp.dtype(jnp.float32)}
    assert bf16_model(jnp.zeros((1, 8), jnp.int32)).dtype == jnp.float32


def test_bf16_runs_matmuls_in_bf16_and_keeps_the_recurrence_in_float32(
    bf16_model: Mamba,
):
    graphdef, state = nnx.split(bf16_model)
    jaxpr = jax.make_jaxpr(lambda s, x: nnx.merge(graphdef, s)(x))(
        state, jnp.zeros((1, 8), jnp.int32)
    )
    equations = list(all_equations(jaxpr.jaxpr))

    def dtypes(primitive: str, out_shape: tuple[int, ...] | None = None) -> set:
        return {
            v.aval.dtype
            for e in equations
            if e.primitive.name == primitive
            and (out_shape is None or e.outvars[0].aval.shape == out_shape)
            for v in (*e.invars, *e.outvars)
            if hasattr(v.aval, "dtype")
        }

    f32, bf16_dtype = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)
    # model_dim=16, hidden_dim=32, batch 1, seq 8.
    assert bf16_dtype in dtypes("dot_general", (1, 8, 64)), "in_proj"
    assert bf16_dtype in dtypes("dot_general", (1, 8, 16)), "out_proj"
    assert dtypes("dot_general", (1, 8, 32)) == {f32}, "dt_proj"
    assert dtypes("scan") == {f32}, "selective scan"
    assert dtypes("add", (1, 8, 16)) == {f32}, "residual stream"


def sequential_ssd(x, dt, A, B, C, h) -> tuple[np.ndarray, np.ndarray]:
    """Step-by-step reference for Mamba-2's per-head scalar-decay recurrence."""
    heads, groups = x.shape[2], B.shape[2]
    B, C = (np.repeat(m, heads // groups, axis=2) for m in (B, C))
    ys = []
    for t in range(x.shape[1]):
        decay = np.exp(dt[:, t] * A)[..., None, None]
        h = decay * h + dt[:, t, :, None, None] * x[:, t, :, :, None] * B[:, t, :, None]
        ys.append(np.einsum("bhpn,bhn->bhp", h, C[:, t]))
    return np.stack(ys, axis=1), h


def ssd_inputs(batch: int, seq_len: int, heads: int, groups: int, seed: int = 0):
    head_dim, state = 3, 5
    keys = jax.random.split(jax.random.key(seed), 6)
    return (
        jax.random.normal(keys[0], (batch, seq_len, heads, head_dim)),
        jax.nn.softplus(jax.random.normal(keys[1], (batch, seq_len, heads))),
        -jnp.exp(jax.random.normal(keys[2], (heads,))),
        jax.random.normal(keys[3], (batch, seq_len, groups, state)),
        jax.random.normal(keys[4], (batch, seq_len, groups, state)),
        jax.random.normal(keys[5], (batch, heads, head_dim, state)),
    )


@SCAN_LAYOUTS
def test_ssd_matches_sequential_reference(seq_len: int, chunk_size: int):
    inputs = ssd_inputs(batch=2, seq_len=seq_len, heads=4, groups=2, seed=seq_len)

    y, h = Mamba2Block.ssd(*inputs, chunk_size=chunk_size)
    expected_y, expected_h = sequential_ssd(*map(np.asarray, inputs))

    np.testing.assert_allclose(y, expected_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(h, expected_h, rtol=1e-5, atol=1e-5)


def test_chunked_ssd_gradients_match_single_chunk():
    inputs = ssd_inputs(batch=2, seq_len=48, heads=4, groups=2)

    def loss(chunk: int):
        return lambda *args: jnp.sum(Mamba2Block.ssd(*args, chunk_size=chunk)[0] ** 2)

    argnums = tuple(range(len(inputs)))
    expected = jax.grad(loss(48), argnums=argnums)(*inputs)
    actual = jax.grad(loss(5), argnums=argnums)(*inputs)

    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-5)


def ssd_backward_temp_bytes(seq_len: int, batch: int, heads: int) -> int:
    inputs = ssd_inputs(batch, seq_len, heads, groups=1)

    def loss(*args):
        return jnp.sum(Mamba2Block.ssd(*args, chunk_size=64)[0])

    grad = jax.jit(jax.grad(loss, argnums=tuple(range(len(inputs)))))
    memory = grad.lower(*inputs).compile().memory_analysis()
    assert memory is not None
    return memory.temp_size_in_bytes


def test_ssd_backward_memory_is_linear_in_sequence_length():
    """Regression guard: one chunk over the whole sequence is quadratic, the
    (batch, heads, seq, seq) decay matrix alone is 537MB at seq 4096 here."""
    batch, heads = 2, 4
    one_decay_matrix = batch * heads * 4096 * 4096 * 4

    short = ssd_backward_temp_bytes(1024, batch, heads)
    long = ssd_backward_temp_bytes(4096, batch, heads)

    assert long < 0.05 * one_decay_matrix
    assert long < 5 * short


def test_mamba2_init(tiny_mamba2: Mamba):
    mixer = tiny_mamba2.layers[0].mixer
    assert isinstance(mixer, Mamba2Block)
    assert mixer.num_heads == 4
    A = np.exp(np.asarray(mixer.A_log[...]))
    assert np.all((A >= 1) & (A <= 16))
    dt = jax.nn.softplus(mixer.dt_bias[...])
    assert jnp.all((dt >= 1e-3 * (1 - 1e-4)) & (dt <= 1e-1 * (1 + 1e-4)))
    np.testing.assert_array_equal(mixer.D[...], 1.0)


@pytest.mark.parametrize(
    ("hidden_multiple", "head_dim", "num_groups", "match"),
    [(1, 24, 1, "multiple of head_dim"), (1, 8, 3, "multiple of num_groups")],
)
def test_mamba2_rejects_uneven_heads(
    hidden_multiple: int, head_dim: int, num_groups: int, match: str
):
    config = Config(
        vocab_size=64,
        model_dim=16,
        num_layers=1,
        block=Block.MAMBA2,
        head_dim=head_dim,
        num_groups=num_groups,
    )
    with pytest.raises(ValueError, match=match):
        Mamba.from_config(config, rngs=nnx.Rngs(0))


def test_mamba2_bf16_keeps_ssd_in_float32_and_stays_close(tiny_mamba2: Mamba):
    config = Config(
        vocab_size=64,
        model_dim=16,
        num_layers=2,
        state_dim=4,
        block=Block.MAMBA2,
        head_dim=8,
        num_groups=2,
        scan_chunk_size=8,
        compute_dtype=Dtype.BFLOAT16,
    )
    bf16 = Mamba.from_config(config, rngs=nnx.Rngs(0))
    tokens = jax.random.randint(jax.random.key(0), (2, 64), 0, 64)

    graphdef, state = nnx.split(bf16)
    jaxpr = jax.make_jaxpr(lambda s, x: nnx.merge(graphdef, s)(x))(state, tokens)
    equations = list(all_equations(jaxpr.jaxpr))
    scan_dtypes = {
        v.aval.dtype for e in equations if e.primitive.name == "scan" for v in e.outvars
    }
    matmul_dtypes = {
        v.aval.dtype
        for e in equations
        if e.primitive.name == "dot_general"
        for v in e.invars
    }
    assert scan_dtypes == {jnp.dtype(jnp.float32)}
    assert jnp.dtype(jnp.bfloat16) in matmul_dtypes
    # bf16 noise, ~1% of the logits on average (Δ comes out of a bf16 in_proj, as in
    # mamba_ssm under autocast); a layout or precision bug is far larger.
    error = np.abs(np.asarray(bf16(tokens)) - np.asarray(tiny_mamba2(tokens)))
    assert error.mean() < 0.02
    assert error.max() < 0.2


@pytest.fixture(params=["tiny_model", "tiny_mamba2"])
def tiny(request: pytest.FixtureRequest) -> Mamba:
    return request.getfixturevalue(request.param)


def random_tokens(batch: int, seq_len: int, seed: int = 0) -> jax.Array:
    return jax.random.randint(jax.random.key(seed), (batch, seq_len), 0, 64)


# Token by token (so no position can depend on a later one), then a piece shorter than
# the conv context (3) and one that ends partway through a Mamba-2 chunk (8).
@pytest.mark.parametrize("pieces", [[1] * 20, [2, 11, 7]])
def test_advance_in_pieces_matches_full_forward(tiny: Mamba, pieces: list[int]):
    tokens = random_tokens(2, sum(pieces))
    expected = tiny(tokens)

    state = tiny.init_state(2)
    end = 0
    for piece in pieces:
        logits, state = tiny.advance(tokens[:, end : end + piece], state)
        end += piece
        np.testing.assert_allclose(logits, expected[:, end - 1], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("block", list(Block))
def test_advance_without_conv_context(block: Block):
    """conv_dim 1 leaves an empty context, which a [-0:] slice would get wrong."""
    config = Config(
        vocab_size=64, model_dim=16, num_layers=1, conv_dim=1, block=block, head_dim=8
    )
    model = Mamba.from_config(config, rngs=nnx.Rngs(0))
    tokens = random_tokens(2, 6)

    _, state = model.advance(tokens[:, :4], model.init_state(2))
    logits, state = model.advance(tokens[:, 4:], state)

    assert state[0].conv.shape[1] == 0
    np.testing.assert_allclose(logits, model(tokens)[:, -1], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("block", list(Block))
def test_bf16_state_keeps_its_dtypes(block: Block):
    config = Config(
        vocab_size=64,
        model_dim=16,
        num_layers=1,
        block=block,
        head_dim=8,
        compute_dtype=Dtype.BFLOAT16,
    )
    model = Mamba.from_config(config, rngs=nnx.Rngs(0))
    before = model.init_state(1)
    _, after = model.advance(random_tokens(1, 5), before)

    assert before[0].conv.dtype == jnp.bfloat16
    assert before[0].ssm.dtype == jnp.float32
    assert jax.tree.map(jnp.dtype, before) == jax.tree.map(jnp.dtype, after)
    assert model.generate(random_tokens(1, 5), max_new_tokens=3, temperature=0).shape == (
        1,
        3,
    )


def test_sampled_generation_matches_full_forward(tiny: Mamba):
    prompt, key = random_tokens(2, 4), jax.random.key(3)

    generated = tiny.generate(
        prompt, max_new_tokens=8, key=key, temperature=0.7, top_k=20
    )

    logits = tiny(jnp.concatenate([prompt, generated], axis=1))
    for i in range(8):
        step_key = jax.random.fold_in(key, i)
        expected = _sample(step_key, logits[:, 3 + i], temperature=0.7, top_k=20)
        np.testing.assert_array_equal(generated[:, i], expected)


@pytest.mark.parametrize(("temperature", "top_k"), [(2.0, None), (0.5, 3)])
def test_sample_frequencies(temperature: float, top_k: int | None):
    logits = jnp.array([1.0, 3.0, 0.0, 2.0, -1.0])
    kept = np.argsort(-np.asarray(logits))[:top_k]
    expected = np.zeros(5)
    expected[kept] = jax.nn.softmax(logits[kept] / temperature)

    draws = _sample(jax.random.key(0), jnp.tile(logits, (50_000, 1)), temperature, top_k)

    frequencies = np.bincount(np.asarray(draws), minlength=5) / draws.size
    np.testing.assert_allclose(frequencies, expected, atol=0.01)
    assert set(np.flatnonzero(frequencies)) <= set(kept)


def test_generation_fills_rows_with_eos_once_they_produce_it(tiny: Mamba):
    prompt = random_tokens(8, 4)
    generate = functools.partial(
        tiny.generate, prompt, max_new_tokens=32, key=jax.random.key(0)
    )
    free = np.asarray(generate())
    eos_id = int(free[0, 5])

    stopped = np.asarray(generate(eos_id=eos_id))

    ended = np.cumsum(free == eos_id, axis=1) > 0
    assert ended[0, -1] and not ended[:, 0].all()
    np.testing.assert_array_equal(stopped, np.where(ended, eos_id, free))


def test_generation_when_every_row_ends_immediately(tiny: Mamba):
    prompt = jnp.tile(random_tokens(1, 4), (2, 1))
    first = int(tiny.generate(prompt, max_new_tokens=1, temperature=0)[0, 0])

    generated = tiny.generate(prompt, max_new_tokens=6, temperature=0, eos_id=first)

    np.testing.assert_array_equal(generated, np.full((2, 6), first))


@pytest.mark.parametrize(
    ("prompt_len", "options", "match"),
    [
        (0, {"max_new_tokens": 4, "temperature": 0}, "prompt is empty"),
        (4, {"max_new_tokens": 0, "temperature": 0}, "max_new_tokens"),
        (4, {"max_new_tokens": 4, "temperature": -1.0}, "temperature"),
        (4, {"max_new_tokens": 4}, "needs a key"),
        (4, {"max_new_tokens": 4, "temperature": 0, "top_k": 0}, "top_k"),
        (4, {"max_new_tokens": 4, "temperature": 0, "top_k": 65}, "top_k"),
    ],
)
def test_generate_rejects_bad_arguments(
    tiny_model: Mamba, prompt_len: int, options: dict[str, Any], match: str
):
    with pytest.raises(ValueError, match=match):
        tiny_model.generate(random_tokens(1, prompt_len), **options)


# "The capital of France is", continued by `transformers`' own greedy generate in
# float32: " in the city of Paris..." and " a city of the French people...".
PROMPT = [510, 5347, 273, 6181, 310]
# fmt: off
MAMBA_CONTINUATION = [
    275, 253, 2846, 273, 7785, 15, 187, 187, 510, 2846, 273, 7785,
    310, 275, 253, 2846, 273, 7785, 15, 187, 187, 510, 5347, 273,
]
MAMBA2_CONTINUATION = [
    247, 2846, 273, 253, 5112, 952, 13, 285, 253, 5347, 273, 253,
    5112, 4687, 15, 733, 310, 253, 5347, 273, 253, 4687, 273, 6181,
]
# fmt: on


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("pretrained_model", MAMBA_CONTINUATION),
        ("pretrained_mamba2", MAMBA2_CONTINUATION),
    ],
)
def test_pretrained_greedy_generation_matches_transformers(
    model: str, expected: list[int], request: pytest.FixtureRequest
):
    pretrained: Mamba = request.getfixturevalue(model)
    generated = pretrained.generate(
        jnp.array([PROMPT]), max_new_tokens=len(expected), temperature=0
    )
    assert generated[0].tolist() == expected
