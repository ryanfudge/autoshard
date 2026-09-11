"""Reference DiT benchmark using GSPMD parameter shardings and activation constraints."""

from __future__ import annotations

import argparse
import functools
import math
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .cli import load_model, parse_config
from .cost import estimate
from .jax_plan import act_spec, make_mesh, remat_policy
from .spec import HARDWARE, ModelSpec, ParallelConfig, TrainSpec

# Each leaf is (shape, kind). kind: col = [in, ..., out] shard in:fsdp out:tp; row = the reverse;
# vec = shard over fsdp; rep = replicated. Block params get a leading layer axis.


def _spec(rank: int, kind: str, stacked: bool) -> P:
    lead = [None] if stacked else []
    body = [None] * rank
    if kind == "col":
        body[0], body[-1] = "fsdp", "tp"
    elif kind == "row":
        body[0], body[-1] = "tp", "fsdp"
    elif kind == "vec":
        body[-1] = "fsdp"
    return P(*lead, *body)


def param_defs(m: ModelSpec) -> tuple[dict, dict]:
    h, f, L = m.hidden, m.mlp_dim, m.layers
    cin = math.prod(m.patch) * m.in_channels

    def attn():
        return {"qkv": ((h, 3, h), "col"), "out": ((h, h), "row")}

    blk = {"mlp_up": ((h, f), "col"), "mlp_down": ((f, h), "row"), "mod": ((h, 6, h), "col")}
    for i in range(m.n_self_attn):
        blk[f"attn{i}"] = attn()
    if m.cross_attn_len:
        blk["xattn"] = {"q": ((h, h), "col"), "kv": ((h, 2, h), "col"), "out": ((h, h), "row")}
    top = {
        "embed": ((cin, h), "vec"),
        "t_emb": {"w1": ((256, h), "vec"), "w2": ((h, h), "vec")},
        "final": ((h, cin), "vec"),
        "final_mod": ((h, 2, h), "vec"),
    }
    stacked = jax.tree.map(lambda d: ((L, *d[0]), d[1]), blk, is_leaf=lambda x: isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str))
    shapes = jax.tree.map(lambda d: d[0], top | {"blocks": stacked}, is_leaf=_is_def)
    specs = jax.tree.map(lambda d: _spec(len(d[0]), d[1], False), top, is_leaf=_is_def) | {
        "blocks": jax.tree.map(lambda d: _spec(len(d[0]) - 1, d[1], True), stacked, is_leaf=_is_def)
    }
    return shapes, specs


def _is_def(x):
    return isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str)


def init_params(key, shapes):
    leaves, treedef = jax.tree.flatten(shapes, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(key, len(leaves))
    return treedef.unflatten([jax.random.normal(k, s, jnp.float32) * (0.02 if len(s) > 1 else 1.0) for k, s in zip(keys, leaves)])


def _ln(x):
    x = x - x.mean(-1, keepdims=True)
    return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def _t_embed(t, p):
    half = 128
    freqs = jnp.exp(-math.log(10000) * jnp.arange(half) / half)
    e = jnp.concatenate([jnp.cos(t[:, None] * freqs), jnp.sin(t[:, None] * freqs)], -1)
    return jax.nn.silu(e @ p["w1"]) @ p["w2"]


def _attention(q, k, v, heads, impl):
    """q [B, S, h], k/v [B, S', h] -> [B, S, h]."""
    B, S, h = q.shape
    q, k, v = (x.reshape(x.shape[0], x.shape[1], heads, h // heads) for x in (q, k, v))
    return jax.nn.dot_product_attention(q, k, v, implementation=impl).reshape(B, S, h)


def make_forward(m: ModelSpec, cfg: ParallelConfig, mesh, dtype, impl):
    T, H, W = m.grid
    HW = H * W
    xs = NamedSharding(mesh, act_spec(cfg))
    constrain = lambda x: jax.lax.with_sharding_constraint(x, xs)

    def self_attn(x, p, kind):  # x [B, T, HW, h]
        B, h = x.shape[0], m.hidden
        qkv = jnp.einsum("bthd,dke->bthke", x, p["qkv"])
        q, k, v = (qkv[:, :, :, i] for i in range(3))
        if kind == "full":
            f = lambda a: a.reshape(B, T * HW, h)
            o = _attention(f(q), f(k), f(v), m.heads, impl).reshape(B, T, HW, h)
        elif kind == "spatial":
            f = lambda a: a.reshape(B * T, HW, h)
            o = _attention(f(q), f(k), f(v), m.heads, impl).reshape(B, T, HW, h)
        else:  # temporal
            f = lambda a: a.transpose(0, 2, 1, 3).reshape(B * HW, T, h)
            o = _attention(f(q), f(k), f(v), m.heads, impl).reshape(B, HW, T, h).transpose(0, 2, 1, 3)
        return o @ p["out"]

    def block(x, carry_in, p):
        c, ctx = carry_in  # c [B, h] conditioning, ctx [B, Lc, h]
        p = jax.tree.map(lambda a: a.astype(dtype), p)
        mod = jnp.einsum("bd,dke->bke", jax.nn.silu(c), p["mod"])[:, :, None, None, :]  # [B, 6, 1, 1, h]
        sh1, sc1, g1, sh2, sc2, g2 = (mod[:, i] for i in range(6))
        kinds = ("spatial", "temporal") if m.attn == "factorized" else (m.attn,)
        for i, kind in enumerate(kinds):
            y = _ln(x) * (1 + sc1) + sh1
            x = constrain(x + g1 * self_attn(y, p[f"attn{i}"], kind))
        if m.cross_attn_len:
            B = x.shape[0]
            q = (_ln(x) @ p["xattn"]["q"]).reshape(B, T * HW, m.hidden)
            kv = jnp.einsum("bld,dke->blke", ctx, p["xattn"]["kv"])
            o = _attention(q, kv[:, :, 0], kv[:, :, 1], m.heads, impl).reshape(B, T, HW, m.hidden)
            x = constrain(x + o @ p["xattn"]["out"])
        y = _ln(x) * (1 + sc2) + sh2
        y = jax.nn.gelu(y @ p["mlp_up"], approximate=True) @ p["mlp_down"]
        return constrain(x + g2 * y), None

    policy = remat_policy(cfg.remat)
    blk = block if policy is None else jax.checkpoint(block, policy=policy)

    def forward(params, x, t, ctx):  # x [B, T, H, W, C]
        B = x.shape[0]
        pt, ph, pw = m.patch
        x = x.reshape(B, T, pt, H, ph, W, pw, m.in_channels).transpose(0, 1, 3, 5, 2, 4, 6, 7).reshape(B, T, HW, -1)
        x = constrain((x @ params["embed"]).astype(dtype))
        c = _t_embed(t, params["t_emb"]).astype(dtype)
        ctx = ctx.astype(dtype)
        x, _ = jax.lax.scan(lambda x, p: blk(x, (c, ctx), p), x, params["blocks"])
        fm = jnp.einsum("bd,dke->bke", jax.nn.silu(c), params["final_mod"].astype(dtype))[:, :, None, None, :]
        x = _ln(x) * (1 + fm[:, 1]) + fm[:, 0]
        x = x @ params["final"].astype(dtype)
        return x.reshape(B, T, H, W, pt, ph, pw, m.in_channels).transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, T * pt, H * ph, W * pw, m.in_channels)

    return forward


def make_step(m: ModelSpec, cfg: ParallelConfig, tr: TrainSpec, mesh, dtype, impl, lr=1e-4):
    forward = make_forward(m, cfg, mesh, dtype, impl)
    n_micro = tr.global_batch // (cfg.data_parallel * cfg.micro_batch)
    mb_global = cfg.micro_batch * cfg.data_parallel
    x_sharding = NamedSharding(mesh, P(("dp", "fsdp"), "cp" if cfg.cp_axis == "time" else None, "cp" if cfg.cp_axis == "space" else None))

    def loss_fn(params, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        shape = (mb_global, *m.latent, m.in_channels)
        x0 = jax.lax.with_sharding_constraint(jax.random.normal(k1, shape, jnp.float32), x_sharding)
        noise = jax.lax.with_sharding_constraint(jax.random.normal(k2, shape, jnp.float32), x_sharding)
        t = jax.random.uniform(k3, (mb_global,))
        ctx = jax.random.normal(k4, (mb_global, max(m.cross_attn_len, 1), m.hidden), jnp.float32) * 0.02
        tb = t[:, None, None, None, None]
        pred = forward(params, (1 - tb) * x0 + tb * noise, t * 1000, ctx)
        return jnp.mean((pred.astype(jnp.float32) - (noise - x0)) ** 2)

    def step(params, opt, key, i):
        keys = jax.random.split(jax.random.fold_in(key, i), n_micro)
        zeros = jax.tree.map(jnp.zeros_like, params)

        def accum(carry, k):
            g_acc, l_acc = carry
            l, g = jax.value_and_grad(loss_fn)(params, k)
            return (jax.tree.map(jnp.add, g_acc, g), l_acc + l), None

        (g, loss), _ = jax.lax.scan(accum, (zeros, 0.0), keys)
        g = jax.tree.map(lambda a: a / n_micro, g)
        mu, nu = opt
        mu = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, mu, g)
        nu = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, nu, g)
        params = jax.tree.map(lambda p, a, b: p - lr * a / (jnp.sqrt(b) + 1e-8), params, mu, nu)
        return params, (mu, nu), loss / n_micro

    return step


def setup(m: ModelSpec, cfg: ParallelConfig, tr: TrainSpec, dtype=jnp.bfloat16, seed=0):
    mesh = make_mesh(cfg)
    impl = "cudnn" if jax.default_backend() == "gpu" else None
    shapes, specs = param_defs(m)
    shardings = jax.tree.map(lambda s: NamedSharding(mesh, s), specs, is_leaf=lambda x: isinstance(x, P))
    with jax.set_mesh(mesh):
        params = jax.jit(functools.partial(init_params, shapes=shapes), out_shardings=shardings)(jax.random.key(seed))
        opt = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))
        step = jax.jit(
            make_step(m, cfg, tr, mesh, dtype, impl),
            in_shardings=(shardings, (shardings, shardings), None, None),
            out_shardings=(shardings, (shardings, shardings), None),
            donate_argnums=(0, 1),
        )
    return mesh, step, params, opt


def run(m, cfg, tr, steps=5, warmup=2, dtype=jnp.bfloat16, seed=0):
    mesh, step, params, opt = setup(m, cfg, tr, dtype, seed)
    key = jax.random.key(seed + 1)
    losses = []
    with jax.set_mesh(mesh):
        for i in range(warmup):
            params, opt, loss = step(params, opt, key, i)
        jax.block_until_ready(params)
        t0 = time.perf_counter()
        for i in range(warmup, warmup + steps):
            params, opt, loss = step(params, opt, key, i)
            losses.append(loss)
        jax.block_until_ready(losses)
    dt = (time.perf_counter() - t0) / steps
    stats = jax.devices()[0].memory_stats() or {}
    return dt, [float(l) for l in losses], stats.get("peak_bytes_in_use", 0) / 1e9


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--hw", default="h100", choices=list(HARDWARE))
    ap.add_argument("--latent")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    a = ap.parse_args(argv)
    m, cfg = load_model(a.model, a.latent), parse_config(a.config)
    tr = TrainSpec(gpus=jax.device_count(), global_batch=a.batch)
    est = estimate(m, HARDWARE[a.hw], tr, cfg)
    print(f"{m.name} {m.params / 1e9:.2f}B, tokens {m.tokens}, {jax.device_count()} x {jax.devices()[0].device_kind}, {cfg.short()}")
    dt, losses, peak = run(m, cfg, tr, a.steps, a.warmup, jnp.bfloat16 if a.dtype == "bf16" else jnp.float32)
    print(f"measured  step {dt * 1e3:8.1f} ms   peak mem {peak:5.1f} GB   losses {['%.4f' % l for l in losses]}")
    print(f"predicted step {est.step_s * 1e3:8.1f} ms   peak mem {est.mem_gb.get('total', 0):5.1f} GB   ({'fits' if est.fits else est.reason})")
    print(f"ratio measured/predicted: {dt / est.step_s:.2f}")


if __name__ == "__main__":
    main()
