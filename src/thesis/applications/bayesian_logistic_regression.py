
import jax
import jax.numpy as jnp


class BayesianLogisticRegression:

    def __init__(self, v, y, sigma=0.05):
        self.v = v
        self.y = y
        self.sigma = sigma

        self.grad_theta = jax.grad(self.energy, argnums=0)
        self.grad_X = jax.grad(self.energy, argnums=1)

    def energy(self, theta, X):
        logits = X @ self.v.T

        log_lik = jnp.sum(
            self.y * jax.nn.log_sigmoid(logits)
            + (1 - self.y) * jax.nn.log_sigmoid(-logits)
        )

        N, d_x = X.shape

        log_prior = (
            -0.5 * N * d_x * jnp.log(2 * jnp.pi * self.sigma**2)
            -0.5 * jnp.sum((X - theta)**2) / self.sigma**2
        )

        return -(log_lik + log_prior)

