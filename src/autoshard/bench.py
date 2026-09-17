from __future__ import annotations

import argparse
import functools
import sys
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .config import load_model, parse_config
from .cost import estimate, validate
from .jax_plan import make_mesh
from .model import init_params, make_forward, param_defs
from .spec import HARDWARE, ModelSpec, ParallelConfig, TrainSpec


def make_step(m: ModelSpec, cfg: ParallelConfig, tr: TrainSpec, mesh, dtype, impl, lr=1e-4):
    forward = make_forward(m, cfg, mesh, dtype, impl)
    n_micro = tr.global_batch // (cfg.data_parallel * cfg.micro_batch)
    mb_global = cfg.micro_batch * cfg.data_parallel
    input_spec = P(
        ("dp", "fsdp"),
        "cp" if cfg.cp_axis == "time" else None,
        "cp" if cfg.cp_axis == "space" else None,
    )
    x_sharding = NamedSharding(mesh, input_spec)

    def loss_fn(params, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        shape = (mb_global, *m.latent, m.in_channels)
        x0 = jax.lax.with_sharding_constraint(jax.random.normal(k1, shape, jnp.float32), x_sharding)
        noise = jax.lax.with_sharding_constraint(jax.random.normal(k2, shape, jnp.float32), x_sharding)
        t = jax.random.uniform(k3, (mb_global,))
        context_shape = (mb_global, max(m.cross_attn_len, 1), m.hidden)
        ctx = jax.random.normal(k4, context_shape, jnp.float32) * 0.02
        tb = t[:, None, None, None, None]
        pred = forward(params, (1 - tb) * x0 + tb * noise, t * 1000, ctx)
        return jnp.mean((pred.astype(jnp.float32) - (noise - x0)) ** 2)

    def step(params, opt, key, i):
        keys = jax.random.split(jax.random.fold_in(key, i), n_micro)
        zeros = jax.tree.map(jnp.zeros_like, params)

        def accumulate(carry, microbatch_key):
            gradients, total_loss = carry
            loss, grads = jax.value_and_grad(loss_fn)(params, microbatch_key)
            return (jax.tree.map(jnp.add, gradients, grads), total_loss + loss), None

        (g, loss), _ = jax.lax.scan(accumulate, (zeros, 0.0), keys)
        g = jax.tree.map(lambda a: a / n_micro, g)
        mu, nu = opt
        mu = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, mu, g)
        nu = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, nu, g)
        params = jax.tree.map(lambda p, a, b: p - lr * a / (jnp.sqrt(b) + 1e-8), params, mu, nu)
        return params, (mu, nu), loss / n_micro

    return step


def setup(m: ModelSpec, cfg: ParallelConfig, tr: TrainSpec, dtype=jnp.bfloat16, seed=0):
    reason = validate(m, tr, cfg)
    if reason:
        raise ValueError(reason)
    mesh = make_mesh(cfg)
    impl = "cudnn" if jax.default_backend() == "gpu" else None
    shapes, specs = param_defs(m)
    shardings = jax.tree.map(
        lambda spec: NamedSharding(mesh, spec), specs, is_leaf=lambda x: isinstance(x, P)
    )
    with jax.set_mesh(mesh):
        initialize = jax.jit(functools.partial(init_params, shapes=shapes), out_shardings=shardings)
        params = initialize(jax.random.key(seed))
        opt = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))
        step = jax.jit(
            make_step(m, cfg, tr, mesh, dtype, impl),
            in_shardings=(shardings, (shardings, shardings), None, None),
            out_shardings=(shardings, (shardings, shardings), None),
            donate_argnums=(0, 1),
        )
    return mesh, step, params, opt


def run(m, cfg, tr, steps=5, warmup=2, dtype=jnp.bfloat16, seed=0):
    if steps <= 0 or warmup < 0:
        raise ValueError("steps must be positive and warmup must be nonnegative")
    mesh, step, params, opt = setup(m, cfg, tr, dtype, seed)
    key = jax.random.key(seed + 1)
    losses = []
    with jax.set_mesh(mesh):
        for i in range(warmup):
            params, opt, _ = step(params, opt, key, i)
        jax.block_until_ready((params, opt))
        t0 = time.perf_counter()
        for i in range(warmup, warmup + steps):
            params, opt, loss = step(params, opt, key, i)
            losses.append(loss)
        jax.block_until_ready((params, opt, losses))
    dt = (time.perf_counter() - t0) / steps
    peak_bytes = max(
        (device.memory_stats() or {}).get("peak_bytes_in_use", 0)
        for device in jax.devices()
    )
    return dt, [float(loss) for loss in losses], peak_bytes / 1e9


def main(argv=None) -> int:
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
    try:
        m, cfg = load_model(a.model, a.latent), parse_config(a.config)
        tr = TrainSpec(gpus=jax.device_count(), global_batch=a.batch)
        if a.steps <= 0 or a.warmup < 0:
            raise ValueError("steps must be positive and warmup must be nonnegative")
        est = estimate(m, HARDWARE[a.hw], tr, cfg)
        if not est.mem_gb:
            raise ValueError(est.reason)
    except (OSError, TypeError, ValueError) as error:
        ap.error(str(error))
    print(
        f"{m.name} {m.params / 1e9:.2f}B, tokens {m.tokens}, "
        f"{jax.device_count()} x {jax.devices()[0].device_kind}, {cfg.short()}"
    )
    dtype = jnp.bfloat16 if a.dtype == "bf16" else jnp.float32
    dt, losses, peak = run(m, cfg, tr, a.steps, a.warmup, dtype)
    print(
        f"measured  step {dt * 1e3:8.1f} ms   peak mem {peak:5.1f} GB   "
        f"losses {[f'{loss:.4f}' for loss in losses]}"
    )
    print(
        f"predicted step {est.step_s * 1e3:8.1f} ms   peak mem {est.peak_gb:5.1f} GB   "
        f"({'fits' if est.fits else est.reason})"
    )
    print(f"ratio measured/predicted: {dt / est.step_s:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
