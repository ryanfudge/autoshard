import pytest

from autoshard.presets import MODELS
from autoshard.search import candidates, search
from autoshard.spec import H100_SXM, TrainSpec


def test_candidates_are_valid_meshes():
    m, tr = MODELS["wan-1.3b"], TrainSpec(gpus=16, global_batch=32)
    cs = candidates(m, H100_SXM, tr)
    assert cs and all(c.devices == 16 for c in cs)
    assert len(set(cs)) == len(cs)
    assert all(c.tp <= 8 for c in cs)


def test_search_ranks_feasible():
    m, tr = MODELS["wan-1.3b"], TrainSpec(gpus=8, global_batch=8)
    ok, bad = search(m, H100_SXM, tr)
    assert ok and all(e.fits for e in ok) and not any(e.fits for e in bad)
    assert [e.step_s for e in ok] == sorted(e.step_s for e in ok)
    assert ok[0].cfg.cp > 1 or ok[0].cfg.remat != "none"


def test_no_feasible_config_for_huge_model_on_one_gpu():
    ok, bad = search(MODELS["wan-14b"], H100_SXM, TrainSpec(gpus=1, global_batch=1))
    assert not ok and bad


def test_zero_tp_limit_is_rejected():
    with pytest.raises(ValueError, match="max_tp must be positive"):
        candidates(MODELS["tiny"], H100_SXM, TrainSpec(8, 8), max_tp=0)
