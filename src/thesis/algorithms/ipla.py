import jax
import jax.numpy as jnp


def ipla(
    model,
    N,
    gamma,
    n_iter,
    theta0,
    X0,
    key,
    plots=False,
    plot_every=1,
    warmup=100,
    theta_plot_limits=(-20.0, 20.0),
):
    if plot_every <= 0:
        raise ValueError("plot_every must be positive")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    theta = theta0
    X = X0
    theta_history = [theta]
    x_history = [X]

    Ugrad_th = model.grad_theta
    Ugrad_X = model.grad_X

    plotter = None
    if plots:
        from thesis.utils.ipla_plot import LiveIPLAPlot

        plotter = LiveIPLAPlot(
            model,
            population_sizes=[N],
            theta_limits=theta_plot_limits,
            theta_window=max(n_iter - warmup + 1, 1),
            histogram_bins=100,
            current_theta_linestyle="--",
            theta_histogram_label=f"Theta iterates after {warmup}-iteration warmup",
            theta_title="Theta target and post-warmup iterates",
            particle_title="Latent particle positions",
        )
        plotter.update(0, theta, X, N, record_theta=False)

    for step in range(1, n_iter + 1):
        key, key_theta, key_particles = jax.random.split(key, 3)
        xi_theta = jax.random.normal(key_theta, shape=theta.shape)
        xi_x = jax.random.normal(key_particles, shape=X.shape)

        theta_new = theta - gamma / N * Ugrad_th(theta, X) + jnp.sqrt(2 * gamma / N) * xi_theta
        X_new = X - gamma * Ugrad_X(theta, X) + jnp.sqrt(2 * gamma) * xi_x

        theta = theta_new
        X = X_new

        theta_history.append(theta)
        x_history.append(X)

        if plotter is not None:
            should_draw = step % plot_every == 0 or step == n_iter
            plotter.update(
                step,
                theta,
                X,
                N,
                record_theta=step >= warmup,
                draw=should_draw,
            )

    if plotter is not None:
        plotter.finish()

    return theta, jnp.stack(theta_history), jnp.stack(x_history)


def ipla_parallel(
    model,
    N,
    gamma,
    n_iter,
    theta0,
    X0,
    key,
    n_runs=1000,
    record_every=1,
    plots=False,
    plot_every=50,
    theta_plot_limits=(-20.0, 20.0),
    animation_path=None,
    plot_title="IPLA",
):
    """Run ``n_runs`` independent IPLA chains with a fixed population in parallel.

    Every run starts from the same ``theta0`` and ``X0`` with its own random
    stream and performs exactly the update of ``ipla``. This is the parallel
    annealed runner with the population growth switched off; see
    ``annealed_ipla_parallel`` for the plotting and recording options.

    Returns the last theta of every run ``(n_runs, ...)``, the theta history
    ``(1 + n_iter // record_every, n_runs, ...)`` and the final particle
    clouds ``(n_runs, N, ...)``.
    """
    from thesis.algorithms.annealed_ipla import annealed_ipla_parallel

    if jnp.shape(X0)[0] != N:
        raise ValueError("X0 must contain N particles")

    theta, theta_history, X, _ = annealed_ipla_parallel(
        model,
        gamma=gamma,
        n_iter=n_iter,
        theta0=theta0,
        X0=X0,
        key=key,
        n_runs=n_runs,
        increase_every=None,
        record_every=record_every,
        plots=plots,
        plot_every=plot_every,
        theta_plot_limits=theta_plot_limits,
        animation_path=animation_path,
        plot_title=plot_title,
    )
    return theta, theta_history, X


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
    from thesis.utils.ipla_plot import target_density

    parser = argparse.ArgumentParser(
        description="IPLA with fixed N: live theta distribution over parallel runs."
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
    N = 25
    n_iter = 5000
    plot_every = 10
    theta_plot_limits = (-8.0, 8.0)
    theta0 = jnp.array(0.0)
    X0 = jnp.full((N,), y)
    key = jax.random.key(108)

    start = time.perf_counter()
    theta, theta_history, X = ipla_parallel(
        model,
        N=N,
        gamma=0.007,
        n_iter=n_iter,
        theta0=theta0,
        X0=X0,
        key=key,
        n_runs=n_runs,
        record_every=plot_every,
        plots=not args.no_plots,
        plot_every=plot_every,
        theta_plot_limits=theta_plot_limits,
        animation_path=args.gif,
    )
    theta.block_until_ready()
    elapsed = time.perf_counter() - start

    print("Observation:", y)
    print(f"{n_runs} parallel runs of {n_iter} iterations in {elapsed:.2f}s")
    print("Particle count:", X.shape[1])
    print("Fraction of runs with theta > 0:", (theta > 0).mean())

    # How close is the theta distribution to the target along the run?
    grid = np.linspace(*theta_plot_limits, 4001)
    density = target_density(model, N, grid)
    target_mean = np.trapezoid(np.abs(grid) * density, grid)
    target_std = np.sqrt(
        np.trapezoid((np.abs(grid) - target_mean) ** 2 * density, grid)
    )
    print(f"\n|theta| across runs vs the N={N} target:")
    print("  iteration   mean (runs / target)   std (runs / target)")
    for iteration in (100, 250, 500, 1000, 2000, n_iter):
        values = np.abs(np.asarray(theta_history[iteration // plot_every]))
        print(
            f"{iteration:11d}   {values.mean():6.3f} / {target_mean:6.3f}"
            f"        {values.std():6.3f} / {target_std:6.3f}"
        )

    if args.gif is not None:
        print("\nAnimation saved to", args.gif)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
