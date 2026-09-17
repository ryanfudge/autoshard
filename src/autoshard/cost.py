from __future__ import annotations

import math
from dataclasses import dataclass, field

from .spec import AXES, HardwareSpec, ModelSpec, ParallelConfig, TrainSpec


@dataclass(frozen=True)
class Estimate:
    cfg: ParallelConfig
    fits: bool
    reason: str = ""
    step_s: float = math.inf
    compute_s: float = 0.0
    exposed_comm_s: float = 0.0
    comm_s: dict[str, float] = field(default_factory=dict)
    mem_gb: dict[str, float] = field(default_factory=dict)
    mfu: float = 0.0
    samples_per_s: float = 0.0
    microbatches: int = 0

    @property
    def peak_gb(self) -> float:
        return self.mem_gb.get("total", math.inf)


def validate(m: ModelSpec, tr: TrainSpec, cfg: ParallelConfig) -> str:
    if cfg.devices != tr.gpus:
        return f"mesh {cfg.mesh_shape} has {cfg.devices} devices, want {tr.gpus}"
    if m.heads % cfg.tp or m.mlp_dim % cfg.tp:
        return f"tp={cfg.tp} does not divide heads={m.heads} / mlp_dim={m.mlp_dim}"
    seq_axis = m.context_extent(cfg.cp_axis)
    if seq_axis % cfg.cp:
        return f"cp={cfg.cp} does not divide {cfg.cp_axis} extent {seq_axis}"
    if tr.global_batch % (cfg.data_parallel * cfg.micro_batch):
        return (
            f"global_batch={tr.global_batch} not divisible by "
            f"dp*fsdp*mb={cfg.data_parallel * cfg.micro_batch}"
        )
    return ""


def _axis_link(cfg: ParallelConfig, hw: HardwareSpec, axis: str) -> tuple[float, float]:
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


def attn_is_local(kind: str, cp_axis: str) -> bool:
    return (kind == "spatial" and cp_axis == "time") or (kind == "temporal" and cp_axis == "space")


def block_flops_per_token(m: ModelSpec) -> tuple[float, float]:
    h, f, S = m.hidden, m.mlp_dim, m.tokens
    T, H, W = m.grid
    mm = at = 0.0
    for kind in m.attention_kinds:
        mm += 8 * h * h
        L = {"full": S, "spatial": H * W, "temporal": T}[kind]
        at += 4 * h * L
    if m.cross_attn_len:
        mm += 4 * h * h + 4 * h * h * m.cross_attn_len / S
        at += 4 * h * m.cross_attn_len
    mm += (6 if m.gated_mlp else 4) * h * f
    if m.adaln:
        mm += 6 * h * h / S
    return mm, at


def _saved_bytes_per_token(m: ModelSpec, cfg: ParallelConfig, remat: str, ab: int) -> float:
    h, f, tp = m.hidden, m.mlp_dim, cfg.tp
    n_attn = m.n_attn
    if remat == "full":
        return ab * h
    if remat == "dots":
        return ab * (h + n_attn * (6 * h / tp + 2 * h / tp + 2 * h) + f / tp + 2 * h)

    attn = n_attn * (4 * h + (6 * h + 2 * h) / tp)
    mlp = 4 * h + 2 * f / tp
    return ab * (attn + mlp)


def _elementwise_bytes_per_token(m: ModelSpec, cfg: ParallelConfig, ab: int) -> float:
    h, f, tp = m.hidden, m.mlp_dim, cfg.tp
    n_sub = m.n_attn + 1
    return ab * (n_sub * 14 * h + 2 * f / tp)


def _compute_per_microbatch(m, hw, tr, cfg) -> float:
    tokens = cfg.micro_batch * m.tokens / cfg.cp
    peak_flops = hw.peak_tflops * 1e12
    matmul_flops, attention_flops = block_flops_per_token(m)
    matmul_forward = m.layers * tokens * matmul_flops / cfg.tp
    attention_forward = m.layers * tokens * attention_flops / cfg.tp
    extra_forward = 1.0 if cfg.remat == "full" else 0.0
    matmul_s = matmul_forward * (3 + extra_forward) / (peak_flops * hw.gemm_eff)
    attention_s = attention_forward * (3.5 + extra_forward) / (peak_flops * hw.attn_eff)
    elementwise_bytes = (
        m.layers * tokens * _elementwise_bytes_per_token(m, cfg, tr.act_bytes)
        * hw.elementwise_fusion
    )
    elementwise_passes = 3 + (cfg.remat != "none")
    elementwise_s = elementwise_bytes * elementwise_passes / (hw.hbm_gbps * 1e9)
    return matmul_s + attention_s + elementwise_s


def _communication_per_step(m, hw, tr, cfg, microbatches) -> tuple[dict[str, float], float]:
    tokens = cfg.micro_batch * m.tokens / cfg.cp
    activation_bytes = tr.act_bytes * tokens * m.hidden
    kv_bytes = 2 * tr.act_bytes * cfg.micro_batch * m.tokens * m.hidden / cfg.tp
    nonlocal_attention = sum(not attn_is_local(kind, cfg.cp_axis) for kind in m.attention_kinds)
    per_microbatch = {
        "fsdp": m.layers * (
            2 * all_gather_s(cfg, hw, "fsdp", tr.act_bytes * m.block_params / cfg.tp)
            + reduce_scatter_s(cfg, hw, "fsdp", tr.grad_bytes * m.block_params / cfg.tp)
        ),
        "tp": m.layers * (m.n_attn + 1) * 2 * all_reduce_s(cfg, hw, "tp", activation_bytes),
        "cp": m.layers * nonlocal_attention * 3 * all_gather_s(cfg, hw, "cp", kv_bytes),
    }
    exposed_per_microbatch = sum(
        seconds * (1 - getattr(hw, f"{axis}_overlap"))
        for axis, seconds in per_microbatch.items()
    )
    dp_seconds = all_reduce_s(cfg, hw, "dp", tr.grad_bytes * m.params / (cfg.fsdp * cfg.tp))
    per_step = {axis: seconds * microbatches for axis, seconds in per_microbatch.items()}
    per_step["dp"] = dp_seconds
    exposed = microbatches * exposed_per_microbatch + dp_seconds * (1 - hw.dp_overlap)
    return per_step, exposed


def _memory_gb(m, hw, tr, cfg) -> dict[str, float]:
    tokens = cfg.micro_batch * m.tokens / cfg.cp
    params_state = m.params * tr.bytes_per_param / (cfg.fsdp * cfg.tp)
    gathered_weights = 2 * tr.act_bytes * m.block_params / cfg.tp if cfg.fsdp > 1 else 0.0
    activations = m.layers * tokens * _saved_bytes_per_token(m, cfg, cfg.remat, tr.act_bytes)
    block_activations = tokens * _saved_bytes_per_token(m, cfg, "none", tr.act_bytes)
    kv_gather = 0.0
    if cfg.cp > 1 and any(not attn_is_local(kind, cfg.cp_axis) for kind in m.attention_kinds):
        kv_gather = 2 * tr.act_bytes * cfg.micro_batch * m.tokens * m.hidden / cfg.tp
    transient = 2 * block_activations + kv_gather + gathered_weights
    reserve = hw.hbm_gb * 1e9 * hw.mem_reserve_frac
    total = params_state + activations + transient + reserve
    return {
        "params_state": params_state * 1e-9,
        "activations": activations * 1e-9,
        "transient": transient * 1e-9,
        "reserve": reserve * 1e-9,
        "total": total * 1e-9,
    }


def estimate(m: ModelSpec, hw: HardwareSpec, tr: TrainSpec, cfg: ParallelConfig) -> Estimate:
    reason = validate(m, tr, cfg)
    if reason:
        return Estimate(cfg=cfg, fits=False, reason=reason)

    microbatches = tr.global_batch // (cfg.data_parallel * cfg.micro_batch)
    compute_s = microbatches * _compute_per_microbatch(m, hw, tr, cfg)
    comm_s, exposed_comm_s = _communication_per_step(m, hw, tr, cfg, microbatches)
    step_s = compute_s + exposed_comm_s
    memory = _memory_gb(m, hw, tr, cfg)
    fits = memory["total"] <= hw.hbm_gb
    matmul_flops, attention_flops = block_flops_per_token(m)
    model_flops = 3 * tr.global_batch * m.layers * m.tokens * (matmul_flops + attention_flops)
    return Estimate(
        cfg=cfg,
        fits=fits,
        reason="" if fits else f"needs {memory['total']:.1f} GB > {hw.hbm_gb:.0f} GB",
        step_s=step_s,
        compute_s=compute_s,
        exposed_comm_s=exposed_comm_s,
        comm_s=comm_s,
        mem_gb=memory,
        mfu=model_flops / (step_s * tr.gpus * hw.peak_tflops * 1e12),
        samples_per_s=tr.global_batch / step_s,
        microbatches=microbatches,
    )
