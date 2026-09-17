import json

import pytest

from autoshard.cli import main


@pytest.mark.parametrize(
    "model,config,reason",
    [("tiny", "dp=4", "devices"), ("wan-14b", "dp=1", "GB")],
)
def test_infeasible_estimate_returns_failure(model, config, reason, capsys):
    status = main(["estimate", "--model", model, "--gpus", "1", "--batch", "1", "--config", config])
    assert status == 1
    output = capsys.readouterr().out
    assert "INFEASIBLE" in output and reason in output


def test_invalid_arguments_report_usage(capsys):
    with pytest.raises(SystemExit) as error:
        main(["plan", "--model", "tiny", "--gpus", "0", "--batch", "8"])
    assert error.value.code == 2
    assert "gpus must be positive" in capsys.readouterr().err


def test_plan_export(tmp_path):
    path = tmp_path / "plan.json"
    status = main([
        "plan", "--model", "tiny", "--gpus", "8", "--batch", "8",
        "--top", "1", "--emit", str(path),
    ])
    assert status == 0
    plan = json.loads(path.read_text())
    assert plan["mesh"]["axes"] == ["dp", "fsdp", "cp", "tp"]
    assert plan["predicted"]["step_s"] > 0
    assert plan["predicted"]["mem_gb"]["total"] <= 80
