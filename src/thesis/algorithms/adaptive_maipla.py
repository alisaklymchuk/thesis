import jax
import jax.numpy as jnp
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT / "src"))

from thesis.utils.accept_reject_utils import log_acc

def adaptive_maipla(model, N, n_iter, theta0, X0, key, gamma0=0.005, target_accept=0.574):

    theta = theta0
    X = X0
    theta_history = [theta]
    x_history = [X]
    gamma_history=[gamma0]
    acc_history = []
    n_accept = 0
    gamma = gamma0
    log_gamma = jnp.log(gamma0)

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
        alpha = jnp.exp(jnp.minimum(0.0, log_acceptance))
        acc_history.append(alpha)

        #update gamma
        eta = 1.0
        log_gamma = log_gamma + eta * (alpha - target_accept)
        gamma = jnp.exp(log_gamma)
        gamma_history.append(gamma)

    return theta, jnp.stack(theta_history), jnp.stack(x_history), jnp.stack(gamma_history), jnp.stack(acc_history)