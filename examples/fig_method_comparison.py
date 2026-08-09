"""Paper figure: why differentiable -- gradient vs TPE vs random vs grid.

Joint 5-parameter design {L1, L2, dk1, dk2, tau} of the ps-regime pulsed
cascade (1 ps pump, QMIX dispersion).  Gradient ascent uses autodiff through
the physics; the baselines see the same objective as a black box.

Accounting: one reverse-mode value+gradient costs ~2-3 forward evaluations
(measured and printed); the plot uses wall-clock time, the honest common
currency.  Writes examples/figures/method_comparison.png and a JSON record.
"""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optuna  # requires the "examples" extra: pip install -e ".[examples]"

from diffthg.cascade import cascade_pulse, thg_efficiency_pulse
from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.optimize.gradient import adam_maximize, bounded, bounded_inv
from diffthg.solvers.pw_cw import kappas
from diffthg.solvers.pw_pulse import gaussian_pulse, time_grid

OM1 = TWO_PI * C_LIGHT / 1064e-9
NS_SHG = jnp.array([1.605, 1.605, 1.605])
NS_SFG = jnp.array([1.565, 1.613, 1.597])
KAP_SHG = kappas(jnp.array([OM1, OM1, 2 * OM1]), NS_SHG, 0.831e-12)
KAP_SFG = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), NS_SFG, 0.536e-12)
DB1_SHG = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])
B2_SHG = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])
DB1_SFG = jnp.array([0.0, (1.647 - 1.581) / C_LIGHT, (1.666 - 1.581) / C_LIGHT])
B2_SFG = jnp.array([17.8e-27, 88.5e-27, 141.6e-27])
N1, N3 = float(NS_SHG[0]), float(NS_SFG[2])
t, DT = time_grid(256, 30e-12)
A0 = gaussian_pulse(t, 1e-12, 1.25e7)
L_MAX, DK_SCALE, TAU_SCALE = 0.030, 200.0, 2e-12


@jax.jit
def eta_fwd(L1, L2, dk1, dk2, tau):
    _, y2 = cascade_pulse(A0, L1, L2, dk1, dk2, KAP_SHG, KAP_SFG, NS_SHG, NS_SFG,
                          DB1_SHG, B2_SHG, DB1_SFG, B2_SFG, DT, tau=tau,
                          nz1=100, nz2=100)
    return thg_efficiency_pulse(A0, y2, N1, N3)


def eta_np(x):
    """Black-box view for the baselines: x = (L1_mm, L2_mm, dk1, dk2, tau_ps)."""
    return float(eta_fwd(x[0] * 1e-3, x[1] * 1e-3, x[2], x[3], x[4] * 1e-12))


BOUNDS = [(0.5, 30.0), (0.5, 30.0), (-200.0, 200.0), (-200.0, 200.0), (-4.0, 4.0)]
record = {}


def run_traced(name, sampler_fn, n_evals):
    """Run a black-box method, tracing (wall_clock, best_so_far)."""
    best, trace = 0.0, []
    t0 = time.time()
    for i in range(n_evals):
        x = sampler_fn(i)
        v = eta_np(x)
        best = max(best, v)
        trace.append((time.time() - t0, best))
    record[name] = {"best": best, "n_evals": n_evals, "wall_s": trace[-1][0]}
    print(f"{name:>8}: best eta = {best:.4f} in {n_evals} evals, {trace[-1][0]:.1f}s")
    return trace


# --- timings ----------------------------------------------------------------
eta_np([13.65, 20, 0, 0, 0])                       # compile forward
t0 = time.time(); [eta_np([13.65, 20, 0, 0, 0]) for _ in range(20)]
fwd_ms = (time.time() - t0) / 20 * 1e3

# --- gradient ---------------------------------------------------------------
def unpack(u):
    return (bounded(u[0], L_MAX), bounded(u[1], L_MAX),
            DK_SCALE * u[2], DK_SCALE * u[3], TAU_SCALE * u[4])


f = lambda u: eta_fwd(*unpack(u))
u0 = jnp.array([float(bounded_inv(jnp.asarray(0.010), L_MAX)),
                float(bounded_inv(jnp.asarray(0.010), L_MAX)), 0.1, 0.1, -0.2])
f(u0)                                              # warm the forward jit
u_b, eta_grad, hist, tstamps = adam_maximize(f, u0, lr=0.08, steps=250,
                                             return_times=True)
grad_wall = tstamps[-1]
# Real per-step timestamps (includes the first-step compile -- honest axis).
grad_trace = [(tstamps[i], max(hist[:i + 1])) for i in range(len(hist))]
L1s, L2s, dk1s, dk2s, taus = (float(x) for x in unpack(u_b))
record["gradient"] = {
    "best": eta_grad, "n_evals": len(hist), "wall_s": grad_wall,
    "solution": {"L1_mm": L1s * 1e3, "L2_mm": L2s * 1e3, "dk1": dk1s,
                 "dk2": dk2s, "tau_ps": taus * 1e12},
}
print(f"gradient: best eta = {eta_grad:.4f} in {len(hist)} val+grad, {grad_wall:.1f}s"
      f"  (fwd eval {fwd_ms:.0f} ms; val+grad {grad_wall/len(hist)*1e3:.0f} ms)")

# --- baselines --------------------------------------------------------------
rng = np.random.default_rng(0)
rand_trace = run_traced(
    "random", lambda i: [rng.uniform(lo, hi) for lo, hi in BOUNDS], 400)

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=0))
tpe_trace, t0 = [], time.time()


def objective(trial):
    x = [trial.suggest_float(f"x{j}", lo, hi) for j, (lo, hi) in enumerate(BOUNDS)]
    v = eta_np(x)
    tpe_trace.append((time.time() - t0,
                      max(v, tpe_trace[-1][1] if tpe_trace else v)))
    return v


study.optimize(objective, n_trials=400)
record["tpe"] = {"best": study.best_value, "n_evals": 400,
                 "wall_s": tpe_trace[-1][0]}
print(f"     tpe: best eta = {study.best_value:.4f} in 400 trials, "
      f"{tpe_trace[-1][0]:.1f}s")

grid_axes = [np.linspace(lo, hi, 4) for lo, hi in BOUNDS]
grid_pts = [(a, b, c, d, e) for a in grid_axes[0] for b in grid_axes[1]
            for c in grid_axes[2] for d in grid_axes[3] for e in grid_axes[4]]
grid_trace = run_traced("grid", lambda i: list(grid_pts[i]), len(grid_pts))

# --- figure -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4), constrained_layout=True)
for trace, label, color in ((grad_trace, "gradient (autodiff)", "C0"),
                            (tpe_trace, "Bayesian (TPE), 400 evals", "C1"),
                            (rand_trace, "random, 400 evals", "C2"),
                            (grid_trace, "grid 4^5 = 1024 evals", "C3")):
    ax.plot([p[0] for p in trace], [p[1] for p in trace], color=color, label=label)
ax.set_xlabel("wall-clock time [s]")
ax.set_ylabel(r"best $\eta_{355}$ so far")
ax.set_xscale("log")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("joint 5-parameter design of the ps cascade", fontsize=10)
out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "method_comparison.png", dpi=200)
(out / "method_comparison.json").write_text(json.dumps(record, indent=2))
print(f"saved {out / 'method_comparison.png'} and .json")
