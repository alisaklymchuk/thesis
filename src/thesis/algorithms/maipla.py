import jax
import jax.numpy as jnp

def log_gaussian(x, mean, var):
    return -0.5 * (
        x.size * jnp.log(2 * jnp.pi * var)
        + jnp.sum((x - mean)**2) / var
    )


def log_proposal(model, theta_prop, X_prop, theta, X, gamma, N):
    mean_theta = theta - gamma / N * model.grad_theta(theta, X)
    mean_X = X - gamma * model.grad_x(theta, X)

    var_theta = 2 * gamma / N
    var_X = 2 * gamma

    return (
        log_gaussian(theta_prop, mean_theta, var_theta)
        + log_gaussian(X_prop, mean_X, var_X)
    )

def log_acc(model, X_prop, theta_prop, X, theta, gamma, N):
    log_target = -model.energy(theta, X)
    log_target_prop = -model.energy(theta_prop, X_prop)

    log_q_fwd = log_proposal(
        model, theta_prop, X_prop, theta, X, gamma, N
    )

    log_q_rvs = log_proposal(
        model, theta, X, theta_prop, X_prop, gamma, N
    )

    return (
        log_target_prop - log_target
        + log_q_rvs - log_q_fwd
    )


def maipla(model, N, gamma, n_iter, theta0, X0, key):
    theta = theta0
    X = X0
    theta_history = [theta]
    x_history = [X]
    n_accept = 0
    Ugrad_th = model.grad_theta
    Ugrad_X = model.grad_X


    for _ in range(n_iter):
        
        key, key_theta, key_particles, key_unif = jax.random.split(key, 4)
        xi_theta = jax.random.normal(key_theta, shape=theta.shape)
        xi_x = jax.random.normal(key_particles, shape=X.shape)

        theta_prop = theta - gamma / N * Ugrad_th(theta, X) + jnp.sqrt(2 * gamma / N) * xi_theta
        X_prop = X - gamma * Ugrad_X(theta, X) + jnp.sqrt(2 * gamma) * xi_x

        u = jax.random.uniform(key_unif)
        log_acceptance = log_acc(model, X_prop, theta_prop, X, theta, gamma, N)
        if jnp.log(u) < log_acceptance:
            theta = theta_prop
            X = X_prop
            n_accept += 1

        theta_history.append(theta)
        x_history.append(X)
        acc_ratio = n_accept / n_iter

    return theta, jnp.stack(theta_history), jnp.stack(x_history), acc_ratio