from functools import partial

import jax
import jax.numpy as jnp


def _ipla_step(grad_theta, grad_X, gamma, theta, X, key):
    """One IPLA update of a single (theta, particle cloud) pair."""
    N = X.shape[0]
    key, key_theta, key_particles = jax.random.split(key, 3)
    xi_theta = jax.random.normal(key_theta, shape=theta.shape)
    xi_x = jax.random.normal(key_particles, shape=X.shape)

    theta_new = (
        theta
        - gamma / N * grad_theta(theta, X)
        + jnp.sqrt(2 * gamma / N) * xi_theta
    )
    X_new = X - gamma * grad_X(theta, X) + jnp.sqrt(2 * gamma) * xi_x
    return theta_new, X_new, key


def _grow(X, increase_by):
    """Append ``increase_by`` clones of the last particles of one cloud."""
    N = X.shape[0]
    n_sources = min(increase_by, N)
    sources = X[-n_sources:]
    repeats = (increase_by + n_sources - 1) // n_sources
    clones = jnp.tile(sources, (repeats,) + (1,) * (X.ndim - 1))[:increase_by]
    return jnp.concatenate((X, clones), axis=0)


def annealed_ipla(
    model,
    gamma,
    n_iter,
    theta0,
    X0,
    key,
    increase_every=10,
    increase_by=5,
    plots=False,
    plot_every=1,
    theta_plot_limits=(-20.0, 20.0),
):
    """Run IPLA while periodically cloning the last particles to grow the population.


    The particle history is a list because its arrays have different population
    sizes. Growth happens after each completed ``increase_every`` steps. When
    enabled, live plots show the current theta target and particle trajectories.
    """
    if increase_every <= 0:
        raise ValueError("increase_every must be positive")
    if increase_by <= 0:
        raise ValueError("increase_by must be positive")
    if plot_every <= 0:
        raise ValueError("plot_every must be positive")

    theta = theta0
    X = X0
    if X.ndim == 0 or X.shape[0] == 0:
        raise ValueError("X0 must contain at least one particle")

    theta_history = [theta]
    x_history = [X]

    Ugrad_th = model.grad_theta
    Ugrad_X = model.grad_X

    plotter = None
    if plots:
        from thesis.utils.ipla_plot import LiveIPLAPlot

        n_growth_steps = max(n_iter, 0) // increase_every
        population_sizes = [
            X.shape[0] + step * increase_by
            for step in range(n_growth_steps + 1)
        ]
        plotter = LiveIPLAPlot(
            model,
            population_sizes=population_sizes,
            theta_limits=theta_plot_limits,
            theta_title="Theta target and recent iterates",
        )
        plotter.update(0, theta, X, X.shape[0], record_theta=False)

    for step in range(1, n_iter + 1):
        theta, X, key = _ipla_step(Ugrad_th, Ugrad_X, gamma, theta, X, key)

        grew = False
        if step % increase_every == 0:
            X = _grow(X, increase_by)
            grew = True

        theta_history.append(theta)
        x_history.append(X)

        if plotter is not None:
            should_draw = step % plot_every == 0 or grew or step == n_iter
            plotter.update(
                step,
                theta,
                X,
                X.shape[0],
                record_theta=not grew,
                draw=should_draw,
            )

    if plotter is not None:
        plotter.finish()

    return theta, jnp.stack(theta_history), x_history


def annealed_ipla_parallel(
    model,
    gamma,
    n_iter,
    theta0,
    X0,
    key,
    n_runs=1000,
    increase_every=10,
    increase_by=5,
    record_every=1,
    plots=False,
    plot_every=50,
    theta_plot_limits=(-20.0, 20.0),
    animation_path=None,
    plot_title="Annealed IPLA",
):
    """Run ``n_runs`` independent annealed IPLA chains in parallel.

    Every run starts from the same ``theta0`` and ``X0`` but has its own random
    stream (``key`` is split into one key per run), and follows exactly the
    update and growth schedule of ``annealed_ipla``. The runs are vectorised
    with ``jax.vmap``; the steps between two growth events share a population
    size, so they run as jitted ``lax.scan`` chunks.

    With ``plots=True`` a live figure shows, every ``plot_every`` iterations,
    the histogram of the current theta across the runs against the current
    target. ``animation_path`` additionally records those frames as a GIF (and
    enables the plot). ``record_every`` thins the stored theta history.
    ``increase_every=None`` keeps the population fixed, which is plain IPLA.

    Returns
    -------
    theta : array, shape ``(n_runs, *theta0.shape)``
        Last theta iterate of every run.
    theta_history : array, shape ``(1 + n_iter // record_every, n_runs, ...)``
        Theta iterates at iterations ``0, record_every, 2 * record_every, ...``.
    X : array, shape ``(n_runs, N_final, *X0.shape[1:])``
        Final particle cloud of every run.
    population_sizes : list of int
        ``population_sizes[k]`` is the N used in the update that produced
        ``theta_history[k + 1]``.
    """
    if increase_every is not None and increase_every <= 0:
        raise ValueError("increase_every must be positive")
    if increase_by <= 0:
        raise ValueError("increase_by must be positive")
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")
    if record_every <= 0:
        raise ValueError("record_every must be positive")
    if plot_every <= 0:
        raise ValueError("plot_every must be positive")

    theta0 = jnp.asarray(theta0)
    X0 = jnp.asarray(X0)
    if X0.ndim == 0 or X0.shape[0] == 0:
        raise ValueError("X0 must contain at least one particle")

    theta = jnp.broadcast_to(theta0, (n_runs,) + theta0.shape)
    X = jnp.broadcast_to(X0, (n_runs,) + X0.shape)
    keys = jax.random.split(key, n_runs)

    step_all_runs = jax.vmap(
        partial(_ipla_step, model.grad_theta, model.grad_X, gamma)
    )
    grow_all_runs = jax.vmap(partial(_grow, increase_by=increase_by))

    @partial(jax.jit, static_argnames="n_steps")
    def run_chunk(theta, X, keys, n_steps):
        def body(carry, _):
            theta, X, keys = step_all_runs(*carry)
            return (theta, X, keys), theta

        return jax.lax.scan(body, (theta, X, keys), None, length=n_steps)

    plotter = None
    if plots or animation_path is not None:
        from thesis.utils.ipla_plot import LiveParallelIPLAPlot

        if increase_every is None:
            n_growth_steps = 0
            schedule_note = f"N fixed at {X0.shape[0]}"
        else:
            n_growth_steps = max(n_iter - 1, 0) // increase_every
            schedule_note = (
                f"N grows by {increase_by} every {increase_every} iterations"
            )
        plotter = LiveParallelIPLAPlot(
            model,
            population_sizes=[
                X0.shape[0] + stage * increase_by
                for stage in range(n_growth_steps + 1)
            ],
            n_runs=n_runs,
            n_iter=n_iter,
            theta_limits=theta_plot_limits,
            schedule_note=schedule_note,
            title=plot_title,
            animation_path=animation_path,
        )
        plotter.update(0, theta, X.shape[1])

    theta_history = [theta[None]]
    population_sizes = []
    steps_done = 0
    while steps_done < n_iter:
        # Run up to the next growth event (or the next plot frame, if sooner).
        n_steps = n_iter - steps_done
        if increase_every is not None:
            n_steps = min(n_steps, increase_every - steps_done % increase_every)
        if plotter is not None:
            n_steps = min(n_steps, plot_every - steps_done % plot_every)
        N = X.shape[1]
        (theta, X, keys), chunk_thetas = run_chunk(theta, X, keys, n_steps=n_steps)

        first_kept = (-(steps_done + 1)) % record_every
        kept = chunk_thetas[first_kept::record_every]
        theta_history.append(kept)
        population_sizes.extend([N] * kept.shape[0])
        steps_done += n_steps

        if plotter is not None:
            plotter.update(steps_done, theta, N)
        if increase_every is not None and steps_done % increase_every == 0:
            X = grow_all_runs(X)

    if plotter is not None:
        plotter.finish()

    return theta, jnp.concatenate(theta_history), X, population_sizes


if __name__ == "__main__":
    import argparse
    import sys
    import time
    from pathlib import Path

    source_dir = Path(__file__).resolve().parents[2]
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np

    from thesis.data_generation.two_modes_data import generate_data
    from thesis.models.two_modes import TwoModes
    from thesis.utils.ipla_plot import plot_last_iterates, target_density

    parser = argparse.ArgumentParser(
        description="Annealed IPLA from N=1: live theta distribution over parallel runs."
    )
    parser.add_argument(
        "--gif", type=Path, default=None, help="also record the live plot as a GIF"
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="skip the live plot"
    )
    args = parser.parse_args()

    y = generate_data(seed=108)
    model = TwoModes(y)
    n_runs = 5000
    n_initial = 1
    increase_by = 1
    increase_every = 1000
    n_final = 25
    n_iter = increase_every * (n_final - n_initial + 1)
    plot_every = 50
    theta_plot_limits = (-8.0, 8.0)
    theta0 = jnp.array(0.0)
    X0 = jnp.full((n_initial,), y)
    key = jax.random.key(108)

    start = time.perf_counter()
    theta, theta_history, X, population_sizes = annealed_ipla_parallel(
        model,
        gamma=0.007,
        n_iter=n_iter,
        theta0=theta0,
        X0=X0,
        key=key,
        n_runs=n_runs,
        increase_every=increase_every,
        increase_by=increase_by,
        record_every=plot_every,
        plots=not args.no_plots,
        plot_every=plot_every,
        theta_plot_limits=theta_plot_limits,
        animation_path=args.gif,
    )
    theta.block_until_ready()
    elapsed = time.perf_counter() - start

    last_N = population_sizes[-1]
    print("Observation:", y)
    print(f"{n_runs} parallel runs of {n_iter} iterations in {elapsed:.2f}s")
    print("Final particle count:", X.shape[1])
    print("Fraction of runs with theta > 0:", (theta > 0).mean())

    # How close is the theta distribution to the target at the end of each stage?
    grid = np.linspace(*theta_plot_limits, 4001)
    print("\nEnd of each stage, |theta| across runs vs the target:")
    print("   N   mean (runs / target)   std (runs / target)")
    for stage, N in enumerate(range(n_initial, n_final + 1, increase_by)):
        if N not in (1, 2, 3, 5, 10, 15, 20, 25):
            continue
        values = np.abs(
            np.asarray(theta_history[(stage + 1) * increase_every // plot_every])
        )
        density = target_density(model, N, grid)
        target_mean = np.trapezoid(np.abs(grid) * density, grid)
        target_std = np.sqrt(
            np.trapezoid((np.abs(grid) - target_mean) ** 2 * density, grid)
        )
        print(
            f"{N:4d}   {values.mean():6.3f} / {target_mean:6.3f}"
            f"        {values.std():6.3f} / {target_std:6.3f}"
        )

    figure = plot_last_iterates(model, theta, last_N, n_iter=n_iter)
    output_dir = Path(__file__).resolve().parents[3] / "figures"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "annealed_ipla_last_iterates.png"
    figure.savefig(output_path, dpi=200)
    print("\nHistogram saved to", output_path)
    if args.gif is not None:
        print("Animation saved to", args.gif)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
