import json
from dataclasses import asdict, replace

import pytest

from autoshard.config import load_model, parse_config
from autoshard.presets import MODELS
from autoshard.spec import ParallelConfig, TrainSpec


def test_config_aliases_and_whitespace():
    config = parse_config(" fsdp = 4, cp=2, axis = space, mb=2, remat=dots ")
    assert config == ParallelConfig(fsdp=4, cp=2, cp_axis="space", micro_batch=2, remat="dots")


@pytest.mark.parametrize(
    "value",
    ["", "dp", "=2", "dp=", "unknown=1", "mb=1,micro_batch=2", "tp=0", "remat=other"],
)
def test_invalid_config(value):
    with pytest.raises(ValueError):
        parse_config(value)


def test_load_model_json_and_override(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(asdict(MODELS["tiny"])))
    assert load_model(str(path)) == MODELS["tiny"]
    expected = MODELS["tiny"].with_latent((8, 8, 8))
    assert load_model(str(path), "8,8,8") == expected
    assert load_model("tiny", "8,8,8") == expected


@pytest.mark.parametrize(
    "updates",
    [
        {"heads": 0},
        {"layers": -1},
        {"hidden": 65},
        {"latent": (4, 8)},
        {"patch": (1, 0, 2)},
        {"patch": (1, 3, 2)},
        {"cross_attn_len": -1},
    ],
)
def test_invalid_model_dimensions(updates):
    with pytest.raises(ValueError):
        replace(MODELS["tiny"], **updates)


@pytest.mark.parametrize("gpus,batch", [(0, 8), (8, -1)])
def test_invalid_training_dimensions(gpus, batch):
    with pytest.raises(ValueError):
        TrainSpec(gpus=gpus, global_batch=batch)
