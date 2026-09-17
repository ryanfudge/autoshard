from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from .jax_plan import act_spec, param_spec, remat_policy
from .spec import ModelSpec, ParallelConfig


@dataclass(frozen=True)
class Parameter:
    shape: tuple[int, ...]
    kind: str


def param_defs(m: ModelSpec) -> tuple[dict, dict]:
    hidden, mlp = m.hidden, m.mlp_dim
    patch_channels = math.prod(m.patch) * m.in_channels
    blocks = {
        "mlp_up": Parameter((hidden, mlp), "col"),
        "mlp_down": Parameter((mlp, hidden), "row"),
        "mod": Parameter((hidden, 6, hidden), "col"),
    }
    for i in range(m.n_self_attn):
        blocks[f"attn{i}"] = {
            "qkv": Parameter((hidden, 3, hidden), "col"),
            "out": Parameter((hidden, hidden), "row"),
        }
    if m.cross_attn_len:
        blocks["xattn"] = {
            "q": Parameter((hidden, hidden), "col"),
            "kv": Parameter((hidden, 2, hidden), "col"),
            "out": Parameter((hidden, hidden), "row"),
        }
    top = {
        "embed": Parameter((patch_channels, hidden), "vec"),
        "t_emb": {
            "w1": Parameter((256, hidden), "vec"),
            "w2": Parameter((hidden, hidden), "vec"),
        },
        "final": Parameter((hidden, patch_channels), "vec"),
        "final_mod": Parameter((hidden, 2, hidden), "vec"),
    }
    shapes = jax.tree.map(lambda p: p.shape, top)
    shapes["blocks"] = jax.tree.map(lambda p: (m.layers, *p.shape), blocks)
    specs = jax.tree.map(lambda p: param_spec(len(p.shape), p.kind), top)
    specs["blocks"] = jax.tree.map(
        lambda p: param_spec(len(p.shape), p.kind, stacked=True), blocks
    )
    return shapes, specs


def init_params(key, shapes):
    leaves, treedef = jax.tree.flatten(shapes, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(key, len(leaves))
    params = [
        jax.random.normal(key, shape, jnp.float32) * (0.02 if len(shape) > 1 else 1.0)
        for key, shape in zip(keys, leaves)
    ]
    return treedef.unflatten(params)


def _layer_norm(x):
    x = x - x.mean(-1, keepdims=True)
    return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def _timestep_embedding(t, p):
    half = 128
    freqs = jnp.exp(-math.log(10000) * jnp.arange(half) / half)
    e = jnp.concatenate([jnp.cos(t[:, None] * freqs), jnp.sin(t[:, None] * freqs)], -1)
    return jax.nn.silu(e @ p["w1"]) @ p["w2"]


def _attention(q, k, v, model, impl):
    output_shape = q.shape
    q, k, v = (
        x.reshape(*x.shape[:2], model.heads, model.head_dim) for x in (q, k, v)
    )
    return jax.nn.dot_product_attention(q, k, v, implementation=impl).reshape(output_shape)


def make_forward(m: ModelSpec, cfg: ParallelConfig, mesh, dtype, impl):
    T, H, W = m.grid
    HW = H * W
    xs = NamedSharding(mesh, act_spec(cfg))

    def constrain(x):
        return jax.lax.with_sharding_constraint(x, xs)

    def self_attn(x, p, kind):
        B, h = x.shape[0], m.hidden
        qkv = jnp.einsum("bthd,dke->bthke", x, p["qkv"])
        attention_shape = {
            "full": (B, T * HW, h),
            "spatial": (B * T, HW, h),
            "temporal": (B * HW, T, h),
        }[kind]
        if kind == "temporal":
            qkv = qkv.transpose(0, 2, 1, 3, 4)
        q, k, v = (qkv[:, :, :, i].reshape(attention_shape) for i in range(3))
        o = _attention(q, k, v, m, impl)
        if kind == "temporal":
            o = o.reshape(B, HW, T, h).transpose(0, 2, 1, 3)
        else:
            o = o.reshape(B, T, HW, h)
        return o @ p["out"]

    def block(x, carry_in, p):
        c, ctx = carry_in
        p = jax.tree.map(lambda a: a.astype(dtype), p)
        mod = jnp.einsum("bd,dke->bke", jax.nn.silu(c), p["mod"])[:, :, None, None, :]
        sh1, sc1, g1, sh2, sc2, g2 = (mod[:, i] for i in range(6))
        for i, kind in enumerate(m.attention_kinds):
            y = _layer_norm(x) * (1 + sc1) + sh1
            x = constrain(x + g1 * self_attn(y, p[f"attn{i}"], kind))
        if m.cross_attn_len:
            B = x.shape[0]
            q = (_layer_norm(x) @ p["xattn"]["q"]).reshape(B, T * HW, m.hidden)
            kv = jnp.einsum("bld,dke->blke", ctx, p["xattn"]["kv"])
            o = _attention(q, kv[:, :, 0], kv[:, :, 1], m, impl).reshape(B, T, HW, m.hidden)
            x = constrain(x + o @ p["xattn"]["out"])
        y = _layer_norm(x) * (1 + sc2) + sh2
        y = jax.nn.gelu(y @ p["mlp_up"], approximate=True) @ p["mlp_down"]
        return constrain(x + g2 * y), None

    policy = remat_policy(cfg.remat)
    blk = block if policy is None else jax.checkpoint(block, policy=policy)

    def forward(params, x, t, ctx):
        B = x.shape[0]
        pt, ph, pw = m.patch
        x = (
            x.reshape(B, T, pt, H, ph, W, pw, m.in_channels)
            .transpose(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(B, T, HW, -1)
        )
        x = constrain((x @ params["embed"]).astype(dtype))
        c = _timestep_embedding(t, params["t_emb"]).astype(dtype)
        ctx = ctx.astype(dtype)
        x, _ = jax.lax.scan(lambda x, p: blk(x, (c, ctx), p), x, params["blocks"])
        fm = jnp.einsum("bd,dke->bke", jax.nn.silu(c), params["final_mod"].astype(dtype))
        fm = fm[:, :, None, None, :]
        x = _layer_norm(x) * (1 + fm[:, 1]) + fm[:, 0]
        x = x @ params["final"].astype(dtype)
        return (
            x.reshape(B, T, H, W, pt, ph, pw, m.in_channels)
            .transpose(0, 1, 4, 2, 5, 3, 6, 7)
            .reshape(B, T * pt, H * ph, W * pw, m.in_channels)
        )

    return forward
