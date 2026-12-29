## Setup

```bash
uv sync --all-groups
```

## Getting started

Trains a character-level Mamba on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
logging train loss and validation loss. Training streams through the data in order,
each token once, and every evaluation covers the same `val_tokens` prefix of the val split.

```shell
python main.py --workdir=artifacts/
```

Any field in `configs/default.py` can be overridden, e.g. a quick run on 10% of the data

```shell
python main.py --workdir=artifacts/ \
    --config.train_split="train[:10%]" \
    --config.sequence_length=256
```

Train on GPT-2-tokenized FineWeb, the [modded-nanogpt speedrun](https://github.com/KellerJordan/modded-nanogpt)
data. Each train shard is 100M tokens (200MB), downloaded once into the Hugging Face cache.
For speedrun-comparable val losses evaluate on its fixed 10,485,760 val tokens

```shell
python main.py --workdir=artifacts/ \
    --config.dataset=fineweb \
    --config.fineweb_train_shards=8 \
    --config.val_tokens=10485760
```

Train a Mamba-2 model instead: its SSD layer has one decay rate per head, which turns
the scan into matmuls within chunks (fast on tensor cores and TPUs), and it usually runs
with a much larger state

```shell
python main.py --workdir=artifacts/ \
    --config.block=mamba2 \
    --config.state_dim=128 \
    --config.head_dim=64 \
    --config.scan_chunk_size=256
```

Pretrained `transformers`-format checkpoints load strictly with
`Mamba.from_pretrained`, e.g. `state-spaces/mamba-130m-hf` (Mamba-1) or
`AntonV/mamba2-130m-hf` (Mamba-2).

Generate with `Mamba.generate`. It works on token ids, so bring the checkpoint's tokenizer (or `input_pipeline.decode_chars` for a TinyStories model). The state has a fixed size, so each new token costs the same however long the sequence gets

```python
import jax
import jax.numpy as jnp

from model import Mamba

model = Mamba.from_pretrained("state-spaces/mamba-130m-hf")
prompt = jnp.array([[510, 5347, 273, 6181, 310]])  # "The capital of France is"
new_tokens = model.generate(
    prompt, max_new_tokens=50, key=jax.random.key(0), temperature=0.8, top_k=40, eos_id=0
)
```

Training is data parallel over every local device (e.g. the 8 chips of a TPU v5e-8):
params are replicated and each batch is split across devices. On accelerators, run the
matmuls in bfloat16 (params, the residual stream, the scan and the loss stay float32), and
split big batches into microbatches with `grad_accum_steps` to cap activation memory

```shell
python main.py --workdir=artifacts/ \
    --config.dataset=fineweb \
    --config.compute_dtype=bfloat16 \
    --config.batch_size=512 \
    --config.grad_accum_steps=8 \
    --config.sequence_length=1024
```

Runs checkpoint to `<workdir>/checkpoints` every `n_freq_checkpoint` steps and at the end.
Rerunning the same command resumes from the latest checkpoint, picking up the data
stream and the learning rate schedule exactly where it left off, so a run can span
several sessions (e.g. Kaggle's time limits). A workdir only resumes the run it was
started with; changing anything other than logging and checkpoint frequency is refused.
Load the trained model with `train.load_model(workdir)`.

Log training logs to wandb

```shell
python main.py --workdir=artifacts/ \
    --config.use_wandb \
    --config.wandb_project=nanollm \
    --config.wandb_entity=sauravmaheshkar
```

## References

* https://github.com/vvvm23/mamba-jax
* https://github.com/johnma2006/mamba-minimal
* https://github.com/radarFudan/mamba-minimal-jax
* https://github.com/jax-ml/jax/discussions/18907
* https://github.com/srush/annotated-mamba/issues/1
* https://github.com/jenriver/bonsai/blob/main/bonsai/models/gemma3/model.py
