import jax
import jax.numpy as jnp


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
        N = X.shape[0]
        key, key_theta, key_particles = jax.random.split(key, 3)
        xi_theta = jax.random.normal(key_theta, shape=theta.shape)
        xi_x = jax.random.normal(key_particles, shape=X.shape)

        theta_new = (
            theta
            - gamma / N * Ugrad_th(theta, X)
            + jnp.sqrt(2 * gamma / N) * xi_theta
        )
        X_new = X - gamma * Ugrad_X(theta, X) + jnp.sqrt(2 * gamma) * xi_x
        theta = theta_new
        X = X_new

        grew = False
        if step % increase_every == 0:
            n_sources = min(increase_by, N)
            sources = X[-n_sources:]
            repeats = (increase_by + n_sources - 1) // n_sources
            clones = jnp.tile(
                sources, (repeats,) + (1,) * (X.ndim - 1)
            )[:increase_by]
            X = jnp.concatenate((X, clones), axis=0)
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


if __name__ == "__main__":
    import sys
    from pathlib import Path

    source_dir = Path(__file__).resolve().parents[2]
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

    from thesis.data_generation.two_modes_data import generate_data
    from thesis.models.two_modes import TwoModes

    y = generate_data(seed=108)
    model = TwoModes(y)
    n_initial = 5
    theta0 = jnp.array(0.0)
    X0 = jnp.full((n_initial,), y)
    key = jax.random.key(108)

    theta, theta_history, particle_history = annealed_ipla(
        model,
        gamma=0.007,
        n_iter=500,
        theta0=theta0,
        X0=X0,
        key=key,
        increase_every=50,
        increase_by=5,
        plots=True,
        plot_every=1,
    )
    print("Observation:", y)
    print("Final theta:", theta)
    print("Final particle count:", particle_history[-1].shape[0])