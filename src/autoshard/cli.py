"""Plan or estimate a sharding configuration."""

from __future__ import annotations

import argparse
import json
import sys

from .cost import Estimate, estimate
from .presets import MODELS
from .search import search
from .spec import HARDWARE, ModelSpec, ParallelConfig, TrainSpec


def load_model(arg: str, latent: str | None) -> ModelSpec:
    if arg in MODELS:
        m = MODELS[arg]
    else:
        with open(arg) as f:
            d = json.load(f)
        for k in ("latent", "patch"):
            if k in d:
                d[k] = tuple(d[k])
        m = ModelSpec(**d)
    if latent:
        m = m.with_latent(tuple(int(x) for x in latent.split(",")))
    return m


def parse_config(s: str) -> ParallelConfig:
    kw = {}
    for kv in s.split(","):
        k, v = kv.split("=")
        k = {"mb": "micro_batch", "axis": "cp_axis"}.get(k, k)
        kw[k] = v if k in ("remat", "cp_axis") else int(v)
    return ParallelConfig(**kw)


def fmt_row(rank: int, e: Estimate) -> str:
    c = e.comm_s
    return (
        f"{rank:>3}  {e.cfg.short():<48} {e.step_s * 1e3:>9.0f} {e.samples_per_s:>8.2f} {e.mfu * 100:>6.1f} "
        f"{e.mem_gb['total']:>7.1f}   {e.compute_s / e.step_s * 100:>5.0f}% "
        f"{c.get('fsdp', 0) * 1e3:>6.0f} {c.get('dp', 0) * 1e3:>6.0f} {c.get('tp', 0) * 1e3:>6.0f} {c.get('cp', 0) * 1e3:>6.0f}"
    )


HEADER = (
    f"{'#':>3}  {'config':<48} {'step ms':>9} {'samp/s':>8} {'MFU%':>6} {'mem GB':>7}   {'compute':>6} "
    f"{'-- raw comm ms: fsdp':>6} {'dp':>6} {'tp':>6} {'cp':>6}"
)


def print_detail(e: Estimate, m: ModelSpec) -> None:
    print(f"model {m.name}: {m.params / 1e9:.2f}B params, grid {m.grid} = {m.tokens} tokens, attn={m.attn}")
    print(f"config: {e.cfg.short()}  mesh(dp,fsdp,cp,tp)={e.cfg.mesh_shape}")
    if not e.fits:
        print(f"INFEASIBLE: {e.reason}")
    print(f"step {e.step_s * 1e3:.1f} ms  ({e.microbatches} microbatch(es))  {e.samples_per_s:.2f} samples/s  MFU {e.mfu * 100:.1f}%")
    print(f"  compute      {e.compute_s * 1e3:9.1f} ms")
    print(f"  exposed comm {e.exposed_comm_s * 1e3:9.1f} ms   raw: " + "  ".join(f"{k} {v * 1e3:.1f}" for k, v in e.comm_s.items()))
    print("memory (GB): " + "  ".join(f"{k} {v:.1f}" for k, v in e.mem_gb.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="autoshard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "estimate"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help=f"preset ({', '.join(MODELS)}) or path to JSON spec")
        p.add_argument("--gpus", type=int, required=True)
        p.add_argument("--batch", type=int, required=True, help="global batch (samples)")
        p.add_argument("--hw", default="h100", choices=list(HARDWARE))
        p.add_argument("--latent", help="override latent grid, e.g. 21,60,104")
        if name == "plan":
            p.add_argument("--top", type=int, default=10)
            p.add_argument("--max-tp", type=int, default=None)
            p.add_argument("--emit", help="write the best plan as JSON")
        else:
            p.add_argument("--config", required=True, help="e.g. dp=1,fsdp=8,cp=1,tp=1,mb=1,remat=dots")
    a = ap.parse_args(argv)

    m, hw, tr = load_model(a.model, a.latent), HARDWARE[a.hw], TrainSpec(gpus=a.gpus, global_batch=a.batch)

    if a.cmd == "estimate":
        print_detail(estimate(m, hw, tr, parse_config(a.config)), m)
        return 0

    ok, bad = search(m, hw, tr, a.max_tp)
    print(f"model {m.name}: {m.params / 1e9:.2f}B params, grid {m.grid} = {m.tokens} tokens/sample, attn={m.attn}")
    print(f"{tr.gpus} x {hw.name}, global batch {tr.global_batch}: {len(ok)} feasible / {len(ok) + len(bad)} configs\n")
    if not ok:
        reasons = sorted({e.reason for e in bad})[:5]
        print("no feasible config; sample reasons: " + "; ".join(reasons))
        return 1
    print(HEADER)
    for i, e in enumerate(ok[: a.top], 1):
        print(fmt_row(i, e))
    print()
    print_detail(ok[0], m)
    if a.emit:
        from .jax_plan import plan_json

        with open(a.emit, "w") as f:
            json.dump(plan_json(ok[0]), f, indent=2)
        print(f"\nwrote {a.emit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
