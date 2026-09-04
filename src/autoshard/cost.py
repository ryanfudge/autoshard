"""Analytical step-time and memory estimate for one ParallelConfig.

Everything is per-GPU. Conventions:
  * FLOPs: matmul fwd = 2*M*N*K; backward = 2x forward. Flash-attention backward = 2.5x
    forward (it recomputes the score matrix). `remat=full` adds one extra forward.
  * Collectives use the ring alpha-beta model with nccl-tests "bus bandwidth":
      all_gather(bytes, g) = lat*(g-1) + bytes*(g-1)/g / BW,   all_reduce = 2 * all_gather
    where `bytes` is the full (unsharded) tensor. A mesh axis is intra-node iff the product of
    its size and all inner axes fits in one node (tp is innermost).
  * Memory: fp32 master + Adam + grads sharded over fsdp*tp; activations sharded over cp (and
    over tp for matmul-internal tensors, but replicated over tp for the residual stream, i.e.
    no Megatron sequence parallel); one microbatch's activations live at a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .spec import HardwareSpec, ModelSpec, ParallelConfig, TrainSpec

AXES = ("dp", "fsdp", "cp", "tp")


@dataclass(frozen=True)
class Estimate:
    cfg: ParallelConfig
    fits: bool
    reason: str
    step_s: float
    compute_s: float
    exposed_comm_s: float
    comm_s: dict[str, float]  # unhidden time per step, by collective class
    mem_gb: dict[str, float]
    mfu: float
    samples_per_s: float
    microbatches: int

    @property
    def peak_gb(self) -> float:
        return self.mem_gb["total"]


def _infeasible(cfg: ParallelConfig, reason: str) -> Estimate:
    return Estimate(cfg, False, reason, math.inf, 0, 0, {}, {}, 0, 0, 0)


def validate(m: ModelSpec, tr: TrainSpec, cfg: ParallelConfig) -> str:
    """Return "" if cfg is structurally valid for (model, train), else the reason."""
    T, H, W = m.grid
    if cfg.devices != tr.gpus:
        return f"mesh {cfg.mesh_shape} has {cfg.devices} devices, want {tr.gpus}"
    if m.heads % cfg.tp or m.mlp_dim % cfg.tp:
        return f"tp={cfg.tp} does not divide heads={m.heads} / mlp_dim={m.mlp_dim}"
    seq_axis = T if cfg.cp_axis == "time" else H * W
    if seq_axis % cfg.cp:
        return f"cp={cfg.cp} does not divide {cfg.cp_axis} extent {seq_axis}"
    if tr.global_batch % (cfg.data_parallel * cfg.micro_batch):
        return f"global_batch={tr.global_batch} not divisible by dp*fsdp*mb={cfg.data_parallel * cfg.micro_batch}"
    return ""


def _axis_link(cfg: ParallelConfig, hw: HardwareSpec, axis: str) -> tuple[float, float]:
    """(bytes/s, latency s) for collectives along `axis`."""
    i = AXES.index(axis)
    inner = math.prod(cfg.mesh_shape[i:])
    if inner <= hw.gpus_per_node and hw.gpus_per_node % inner == 0:
        return hw.intra_node_gbps * 1e9, hw.intra_latency_us * 1e-6
    return hw.inter_node_gbps * 1e9, hw.inter_latency_us * 1e-6


def all_gather_s(cfg: ParallelConfig, hw: HardwareSpec, axis: str, nbytes: float) -> float:
    g = getattr(cfg, axis)
    if g == 1:
        return 0.0
    bw, lat = _axis_link(cfg, hw, axis)
    return lat * (g - 1) + nbytes * (g - 1) / g / bw


reduce_scatter_s = all_gather_s


def all_reduce_s(cfg: ParallelConfig, hw: HardwareSpec, axis: str, nbytes: float) -> float:
    return 2 * all_gather_s(cfg, hw, axis, nbytes)


def self_attn_kinds(m: ModelSpec) -> tuple[str, ...]:
    return ("spatial", "temporal") if m.attn == "factorized" else (m.attn,)


def attn_is_local(kind: str, cp_axis: str) -> bool:
    """True if this attention kind needs no communication when the sequence is sharded on cp_axis."""
    return (kind == "spatial" and cp_axis == "time") or (kind == "temporal" and cp_axis == "space")


def block_flops_per_token(m: ModelSpec) -> tuple[float, float]:
    """(matmul, attention) forward FLOPs per token per block, unsharded."""
    h, f, S = m.hidden, m.mlp_dim, m.tokens
    T, H, W = m.grid
    mm = at = 0.0
    for kind in self_attn_kinds(m):
        mm += 8 * h * h  # qkv + out projections
        L = {"full": S, "spatial": H * W, "temporal": T}[kind]
        at += 4 * h * L  # QK^T and PV
    if m.cross_attn_len:
        mm += 4 * h * h + 4 * h * h * m.cross_attn_len / S
        at += 4 * h * m.cross_attn_len
    mm += (6 if m.gated_mlp else 4) * h * f
    if m.adaln:
        mm += 6 * h * h / S  # per sample, amortized over tokens
    return mm, at


def _saved_bytes_per_token(m: ModelSpec, cfg: ParallelConfig, remat: str, ab: int) -> float:
    """Activation bytes saved for backward, per token per block, on one device (tp-aware)."""
    h, f, tp = m.hidden, m.mlp_dim, cfg.tp
    n_attn = m.n_self_attn + (1 if m.cross_attn_len else 0)
    if remat == "full":
        return ab * h  # block input only
    if remat == "dots":
        # matmul + attention outputs: qkv, attn-out, out-proj (replicated), mlp-up, mlp-down (replicated)
        return ab * (h + n_attn * (6 * h / tp + 2 * h / tp + 2 * h) + f / tp + 2 * h)
    # none: LN in/out, modulated, gate input (replicated) + sharded intermediates
    attn = n_attn * (4 * h + (6 * h + 2 * h) / tp)
    mlp = 4 * h + 2 * f / tp
    return ab * (attn + mlp)


def _elementwise_bytes_per_token(m: ModelSpec, cfg: ParallelConfig, ab: int) -> float:
    """Naive HBM traffic of LN / modulation / gating / activation per token per block, forward."""
    h, f, tp = m.hidden, m.mlp_dim, cfg.tp
    n_sub = m.n_self_attn + (1 if m.cross_attn_len else 0) + 1
    return ab * (n_sub * 14 * h + 2 * f / tp)


def estimate(m: ModelSpec, hw: HardwareSpec, tr: TrainSpec, cfg: ParallelConfig) -> Estimate:
    why = validate(m, tr, cfg)
    if why:
        return _infeasible(cfg, why)

    ab = tr.act_bytes
    S, L, h = m.tokens, m.layers, m.hidden
    tp, cp, fsdp = cfg.tp, cfg.cp, cfg.fsdp
    n_micro = tr.global_batch // (cfg.data_parallel * cfg.micro_batch)
    tokens_dev = cfg.micro_batch * S / cp  # query tokens per device per microbatch
    peak = hw.peak_tflops * 1e12

    mm_tok, at_tok = block_flops_per_token(m)
    mm_fwd = L * tokens_dev * mm_tok / tp
    at_fwd = L * tokens_dev * at_tok / tp
    extra = 1.0 if cfg.remat == "full" else 0.0
    mm_s = mm_fwd * (3 + extra) / (peak * hw.gemm_eff)
    at_s = at_fwd * (3.5 + extra) / (peak * hw.attn_eff)
    ew_fwd = L * tokens_dev * _elementwise_bytes_per_token(m, cfg, ab) * hw.elementwise_fusion
    ew_mult = 3 + (1 if cfg.remat != "none" else 0)
    ew_s = ew_fwd * ew_mult / (hw.hbm_gbps * 1e9)
    compute_mb = mm_s + at_s + ew_s

    comm_mb = {"fsdp": 0.0, "tp": 0.0, "cp": 0.0}
    p_block = m.block_params
    comm_mb["fsdp"] = L * (
        2 * all_gather_s(cfg, hw, "fsdp", ab * p_block / tp)
        + reduce_scatter_s(cfg, hw, "fsdp", tr.grad_bytes * p_block / tp)
    )
    act_bytes_dev = ab * tokens_dev * h
    n_sub = m.n_self_attn + (1 if m.cross_attn_len else 0) + 1
    comm_mb["tp"] = L * n_sub * 2 * all_reduce_s(cfg, hw, "tp", act_bytes_dev)
    kv_bytes = 2 * ab * cfg.micro_batch * S * h / tp  # K and V over the full sequence
    n_nonlocal = sum(not attn_is_local(k, cfg.cp_axis) for k in self_attn_kinds(m))
    comm_mb["cp"] = L * n_nonlocal * 3 * all_gather_s(cfg, hw, "cp", kv_bytes)
    overlap = {"fsdp": hw.fsdp_overlap, "tp": hw.tp_overlap, "cp": hw.cp_overlap}
    exposed_mb = sum(t * (1 - overlap[k]) for k, t in comm_mb.items())

    # dp gradient all-reduce once per step (sharded grads if fsdp>1)
    dp_ar = all_reduce_s(cfg, hw, "dp", tr.grad_bytes * m.params / (fsdp * tp))
    comm_step = {k: v * n_micro for k, v in comm_mb.items()} | {"dp": dp_ar}
    exposed = n_micro * exposed_mb + dp_ar * (1 - hw.dp_overlap)
    compute = n_micro * compute_mb
    step = compute + exposed

    gb = 1 / 1e9
    params_state = m.params * tr.bytes_per_param / (fsdp * tp)
    gathered = 2 * ab * p_block / tp if fsdp > 1 else 0.0  # two blocks' bf16 weights in flight
    acts = L * tokens_dev * _saved_bytes_per_token(m, cfg, cfg.remat, ab)
    one_block = tokens_dev * _saved_bytes_per_token(m, cfg, "none", ab)
    kv_gather = kv_bytes if n_nonlocal and cp > 1 else 0.0
    transient = 2 * one_block + kv_gather + gathered
    reserve = hw.hbm_gb * 1e9 * hw.mem_reserve_frac
    total = params_state + acts + transient + reserve
    mem = {
        "params_state": params_state * gb,
        "activations": acts * gb,
        "transient": transient * gb,
        "reserve": reserve * gb,
        "total": total * gb,
    }
    fits = total <= hw.hbm_gb * 1e9

    model_flops = 3 * tr.global_batch * L * S * (mm_tok + at_tok)
    mfu = model_flops / (step * tr.gpus * peak)
    return Estimate(
        cfg=cfg,
        fits=fits,
        reason="" if fits else f"needs {mem['total']:.1f} GB > {hw.hbm_gb:.0f} GB",
        step_s=step,
        compute_s=compute,
        exposed_comm_s=exposed,
        comm_s=comm_step,
        mem_gb=mem,
        mfu=mfu,
        samples_per_s=tr.global_batch / step,
        microbatches=n_micro,
    )
