import jax
import jax.numpy as jnp
import pytest

from autoshard.bench import run, setup
from autoshard.presets import MODELS
from autoshard.spec import ParallelConfig, TrainSpec

pytestmark = pytest.mark.skipif(jax.device_count() != 8, reason="needs 8 devices")
TINY = MODELS["tiny"]


def losses(cfg, batch=8):
    _, ls, _ = run(TINY, cfg, TrainSpec(gpus=8, global_batch=batch), steps=2, warmup=0, dtype=jnp.float32)
    return ls


@pytest.mark.parametrize(
    "cfg",
    [
        ParallelConfig(fsdp=8),
        ParallelConfig(dp=4, fsdp=2, remat="dots"),
        ParallelConfig(dp=2, fsdp=4, remat="full"),
    ],
)
def test_data_parallel_8(cfg):
    assert losses(cfg) == pytest.approx(losses(ParallelConfig(dp=8)), rel=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [
        ParallelConfig(dp=4, tp=2),
        ParallelConfig(fsdp=4, tp=2, remat="full"),
        ParallelConfig(dp=2, fsdp=2, cp=2, cp_axis="space", remat="dots"),
        ParallelConfig(dp=2, fsdp=2, cp=2, cp_axis="time", remat="full"),
    ],
)
def test_data_parallel_4(cfg):
    ref = losses(ParallelConfig(dp=4, cp=2, cp_axis="time"))
    assert losses(cfg) == pytest.approx(ref, rel=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [
        ParallelConfig(dp=2, cp=2, cp_axis="time", tp=2),
        ParallelConfig(fsdp=2, cp=2, cp_axis="space", tp=2, remat="dots"),
        ParallelConfig(dp=2, cp=4, cp_axis="space", remat="full"),
    ],
)
def test_data_parallel_2(cfg):
    ref = losses(ParallelConfig(dp=2, cp=4, cp_axis="time"))
    assert losses(cfg) == pytest.approx(ref, rel=1e-4)


def test_grad_accumulation_runs():
    ls = losses(ParallelConfig(dp=2, fsdp=2, cp=2, micro_batch=1), batch=16)
    assert len(ls) == 2 and all(jnp.isfinite(l) for l in ls)


@pytest.mark.parametrize("steps,warmup", [(0, 0), (1, -1)])
def test_invalid_timing_arguments(steps, warmup):
    with pytest.raises(ValueError, match="steps must be positive"):
        run(TINY, ParallelConfig(dp=8), TrainSpec(8, 8), steps=steps, warmup=warmup)


def test_invalid_mesh_rejected_before_setup():
    with pytest.raises(ValueError, match="devices"):
        setup(TINY, ParallelConfig(dp=4), TrainSpec(8, 8))
