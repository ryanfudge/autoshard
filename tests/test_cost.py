import pytest

from autoshard.cost import attn_is_local, block_flops_per_token, estimate, validate
from autoshard.presets import MODELS
from autoshard.spec import H100_SXM, ModelSpec, ParallelConfig, TrainSpec

HW = H100_SXM


def test_param_counts_match_published():
    assert abs(MODELS["dit-xl-2"].params / 675e6 - 1) < 0.03
    assert abs(MODELS["wan-1.3b"].params / 1.39e9 - 1) < 0.05
    assert abs(MODELS["wan-14b"].params / 14.3e9 - 1) < 0.05


def test_attention_flops_by_kind():
    base = dict(name="x", hidden=512, layers=2, heads=8, mlp_dim=2048, latent=(8, 16, 16), adaln=False)
    full = block_flops_per_token(ModelSpec(attn="full", **base))
    spatial = block_flops_per_token(ModelSpec(attn="spatial", **base))
    temporal = block_flops_per_token(ModelSpec(attn="temporal", **base))
    m = ModelSpec(attn="full", **base)
    assert full[1] == 4 * 512 * m.tokens
    assert spatial[1] == 4 * 512 * 64 and temporal[1] == 4 * 512 * 8
    assert full[0] == spatial[0] == temporal[0]  # projections + mlp identical
    assert full[0] == 8 * 512**2 + 4 * 512 * 2048


def test_locality():
    assert attn_is_local("spatial", "time") and attn_is_local("temporal", "space")
    assert not attn_is_local("spatial", "space") and not attn_is_local("full", "time")


def test_validate_reasons():
    m, tr = MODELS["wan-1.3b"], TrainSpec(gpus=8, global_batch=8)
    assert validate(m, tr, ParallelConfig(dp=8)) == ""
    assert "devices" in validate(m, tr, ParallelConfig(dp=4))
    assert "tp=" in validate(m, tr, ParallelConfig(dp=1, tp=8))  # 12 heads
    assert "cp=" in validate(m, tr, ParallelConfig(dp=1, cp=8, cp_axis="time"))  # T=21
    assert "global_batch" in validate(m, tr, ParallelConfig(dp=8, micro_batch=2))


def test_memory_scaling():
    m, tr = MODELS["wan-1.3b"], TrainSpec(gpus=8, global_batch=8)
    a = estimate(m, HW, tr, ParallelConfig(dp=8, remat="dots"))
    b = estimate(m, HW, tr, ParallelConfig(dp=4, cp=2, cp_axis="space", remat="dots"))
    c = estimate(m, HW, tr, ParallelConfig(fsdp=4, tp=2, remat="dots"))
    assert b.mem_gb["activations"] == pytest.approx(a.mem_gb["activations"] / 2)
    assert c.mem_gb["params_state"] == pytest.approx(a.mem_gb["params_state"] / 8)
    full = estimate(m, HW, tr, ParallelConfig(dp=8, remat="full"))
    assert full.mem_gb["activations"] < a.mem_gb["activations"] / 5
    assert full.compute_s > a.compute_s  # recompute costs a forward


def test_comm_locality_and_axes():
    m = MODELS["latte-1b"]  # factorized: spatial + temporal
    tr = TrainSpec(gpus=8, global_batch=8)
    t = estimate(m, HW, tr, ParallelConfig(dp=2, cp=4, cp_axis="time"))
    s = estimate(m, HW, tr, ParallelConfig(dp=2, cp=4, cp_axis="space"))
    assert t.comm_s["cp"] > 0 and s.comm_s["cp"] > 0
    only_spatial = ModelSpec(**{**m.__dict__, "attn": "spatial"})
    assert estimate(only_spatial, HW, tr, ParallelConfig(dp=2, cp=4, cp_axis="time")).comm_s["cp"] == 0
    assert estimate(only_spatial, HW, tr, ParallelConfig(dp=2, cp=4, cp_axis="space")).comm_s["cp"] > 0


def test_inter_node_is_slower():
    m = MODELS["wan-1.3b"]
    intra = estimate(m, HW, TrainSpec(gpus=8, global_batch=8), ParallelConfig(fsdp=8))
    inter = estimate(m, HW, TrainSpec(gpus=16, global_batch=16), ParallelConfig(fsdp=16))
    assert inter.comm_s["fsdp"] > 3 * intra.comm_s["fsdp"]


def test_infeasible_reports_memory():
    e = estimate(MODELS["wan-14b"], HW, TrainSpec(gpus=1, global_batch=1), ParallelConfig())
    assert not e.fits and "GB" in e.reason


def test_mfu_sane():
    e = estimate(MODELS["wan-1.3b"], HW, TrainSpec(gpus=8, global_batch=8), ParallelConfig(fsdp=4, cp=2, cp_axis="space", remat="dots"))
    assert 0.2 < e.mfu < 0.7
