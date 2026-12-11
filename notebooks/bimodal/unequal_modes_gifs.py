"""Regular vs annealed IPLA on the two-mode model with unequal modes.

With ``sigma1=2`` the mode at theta = y is higher than the one at theta = -y,
so for large N the target puts essentially all its mass on theta = y. Every
run starts at theta = 0. Regular IPLA at N=25 falls into the wrong mode and
stays there; annealing from N=1 lets runs cross between the modes while the
target is still broad.

Records three GIFs into ``figures/`` and prints the fraction of runs that end
at the correct mode:

    python notebooks/bimodal/unequal_modes_gifs.py
"""

import sys
from pathlib import Path

code_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(code_dir / "src"))

import jax
import jax.numpy as jnp

from thesis.algorithms.annealed_ipla import annealed_ipla_parallel
from thesis.algorithms.ipla import ipla_parallel
from thesis.data_generation.two_modes_data import generate_data
from thesis.models.two_modes import TwoModes

y = generate_data(seed=108)
model = TwoModes(y, sigma1=2.0)
figures = code_dir / "figures"
figures.mkdir(exist_ok=True)

n_runs = 5000
n_final = 25
common = dict(
    gamma=0.007,
    theta0=jnp.array(0.0),
    key=jax.random.key(108),
    n_runs=n_runs,
    theta_plot_limits=(-10.0, 10.0),
)

theta, _, _ = ipla_parallel(
    model,
    N=n_final,
    n_iter=5000,
    X0=jnp.full((n_final,), y),
    record_every=5000,
    plot_every=10,
    plot_title="IPLA, sigma1=2",
    animation_path=figures / "unequal_modes_ipla.gif",
    **common,
)
print(
    f"Regular IPLA, N={n_final}: fraction of runs ending at theta > 0 =",
    float((theta > 0).mean()),
    flush=True,
)

for increase_every in (1000, 10000):
    n_iter = n_final * increase_every
    theta, _, _, _ = annealed_ipla_parallel(
        model,
        n_iter=n_iter,
        X0=jnp.full((1,), y),
        increase_every=increase_every,
        increase_by=1,
        record_every=n_iter,
        plot_every=increase_every // 20,
        plot_title="Annealed IPLA, sigma1=2",
        animation_path=figures
        / f"unequal_modes_annealed_{increase_every}_per_stage.gif",
        **common,
    )
    print(
        f"Annealed IPLA, N=1 to {n_final}, {increase_every} iterations per stage: "
        "fraction of runs ending at theta > 0 =",
        float((theta > 0).mean()),
        flush=True,
    )
