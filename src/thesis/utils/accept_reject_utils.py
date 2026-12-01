import jax
import jax.numpy as jnp

def log_gaussian(x, mean, var):
    return -0.5 * (
        x.size * jnp.log(2 * jnp.pi * var)
        + jnp.sum((x - mean)**2) / var
    )


def log_proposal(model, theta_prop, X_prop, theta, X, gamma, N):
    mean_theta = theta - gamma / N * model.grad_theta(theta, X)
    mean_X = X - gamma * model.grad_X(theta, X)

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
