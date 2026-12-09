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
    N = 5
    theta0 = jnp.array(0.0)
    X0 = jnp.full((N,), y)
    key = jax.random.key(108)

    theta, theta_history, x_history = ipla(
        model,
        N=N,
        gamma=0.007,
        n_iter=500,
        theta0=theta0,
        X0=X0,
        key=key,
        plots=True,
        plot_every=1,
        warmup=100,
    )
    print("Observation:", y)
    print("Final theta:", theta)
    print("Particle count:", x_history[-1].shape[0])