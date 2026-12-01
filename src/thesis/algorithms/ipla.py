import jax
import jax.numpy as jnp


def ipla(model, N, gamma, n_iter, theta0, X0, key):
    theta = theta0
    X = X0
    theta_history = [theta]
    x_history = [X]

    Ugrad_th = model.grad_theta
    Ugrad_X = model.grad_X

    for _ in range(n_iter):

        key, key_theta, key_particles = jax.random.split(key, 3)
        xi_theta = jax.random.normal(key_theta, shape=theta.shape)
        xi_x = jax.random.normal(key_particles, shape=X.shape)

        theta_new = theta - gamma / N * Ugrad_th(theta, X) + jnp.sqrt(2 * gamma / N) * xi_theta
        X_new = X - gamma * Ugrad_X(theta, X) + jnp.sqrt(2 * gamma) * xi_x

        theta = theta_new
        X = X_new

        theta_history.append(theta)
        x_history.append(X)

    return theta, jnp.stack(theta_history), jnp.stack(x_history)