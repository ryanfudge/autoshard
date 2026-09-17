# autoshard

Analytical sharding planner for training world models (video DiTs) in JAX on H100 clusters.

Given a model spec, a GPU count and a global batch, it enumerates supported
`(dp, fsdp, cp, tp, micro-batch, remat)` combination, estimates step time and per-GPU memory
with a roofline + alpha-beta cost model, and ranks the feasible ones. A reference JAX training
step consumes the same config so predictions can be checked against real hardware.

```
uv sync
uv run autoshard plan --model wan-1.3b --gpus 64 --batch 64
uv run autoshard estimate --model wan-1.3b --gpus 8 --batch 8 --config dp=1,fsdp=4,cp=2,axis=space,mb=1,remat=dots
uv run autoshard plan --model cosmos-7b --gpus 256 --batch 256 --emit plan.json
```

Measure on real GPUs (one process, all GPUs visible):

```
uv run python -m autoshard.bench --model wan-1.3b --batch 8 --config dp=1,fsdp=4,cp=2,axis=space,mb=1,remat=dots
```

or on a laptop with simulated devices:

```
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python -m autoshard.bench --model tiny --batch 8 --config fsdp=4,tp=2
```

## Why world models

Video DiTs are activation-bound, not parameter-bound: a 1.3B model on 81 frames at 480p has
~33k tokens per sample and attention FLOPs 2x the matmul FLOPs. The relevant axes are context
parallelism, remat policy and micro-batch size rather than ZeRO stage. Factorized
spatial/temporal attention adds a twist: sharding the sequence along time makes spatial attention
communication-free (and vice versa), so `cp_axis` is part of the search.

## Mesh

Axes `(dp, fsdp, cp, tp)`, tp innermost so tp/cp groups stay inside a node.

| axis | shards | comm per block |
|---|---|---|
| `dp` | nothing (replicas) | one grad all-reduce per step |
| `fsdp` | params, grads, Adam state | 2 param all-gathers + 1 grad reduce-scatter |
| `cp` | sequence, along `time` or `space` | K/V all-gather for each non-local attention |
| `tp` | heads, MLP columns | 2 activation all-reduces per attention/MLP sub-block |

`remat`: `none` uses no checkpointing, `dots` uses JAX's `dots_saveable` policy,
`full` keeps only block inputs.

## Model spec

Presets in `presets.py`; or pass a JSON file with the `ModelSpec` fields:

```json
{"name": "mine", "hidden": 3072, "layers": 32, "heads": 24, "mlp_dim": 12288,
 "latent": [16, 64, 64], "patch": [1, 2, 2], "in_channels": 16,
 "attn": "full", "cross_attn_len": 256, "adaln": true, "gated_mlp": false}
```

`attn` is one of `full` (3D), `spatial`, `temporal`, `factorized` (spatial + temporal per block).

## Calibration

All hardware constants live in `HardwareSpec` (`spec.py`): achievable GEMM / attention
efficiency, NCCL bus bandwidths, latencies, overlap fractions, memory reserve. They are the
knobs to tune when `bench.py` disagrees with `plan`. Validate both the step-time estimates
and configuration rankings against measurements on your hardware.

## Not in the MVP

Pipeline parallelism, ring attention / Ulysses, Megatron sequence parallel, MoE, mixed-shape
batches, data-loader modeling, multi-host launch scripts.

## Layout

```
src/autoshard/spec.py       ModelSpec, HardwareSpec (H100 preset), TrainSpec, ParallelConfig
src/autoshard/config.py     preset/JSON loading and config parsing
src/autoshard/cost.py       step time + memory model
src/autoshard/search.py     enumerate + rank
src/autoshard/jax_plan.py   mesh, PartitionSpecs, remat policy, plan JSON
src/autoshard/model.py      reference DiT parameters and forward pass
src/autoshard/bench.py      training step, gradient accumulation, and timing
src/autoshard/cli.py        autoshard plan / estimate
tests/                      cost/search unit tests; sharded-vs-dp loss equivalence on 8 CPU devices
```

Run the tests with `uv sync --extra dev` and `uv run pytest`. The benchmark tests use
eight simulated CPU devices; these check correctness, not H100 performance.
