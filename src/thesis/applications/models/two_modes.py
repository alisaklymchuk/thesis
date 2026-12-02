
import jax
import jax.numpy as jnp


class TwoModes:

    def __init__(
        self,
        y,
        sigma1=1,
        sigma2=1,
        sigma_y=0.5,
        scale=1,
    ):
        self.y = jnp.asarray(y).squeeze()
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.sigma_y = sigma_y
        self.scale = scale

        self.grad_theta = jax.grad(self.energy, argnums=0)
        self.grad_X = jax.grad(self.energy, argnums=1)

    def normal_logpdf(self, x, mean, sigma):
        return (
            -0.5 * jnp.log(2 * jnp.pi * sigma**2)
            -0.5 * ((x - mean) / sigma)**2
        )

    def energy(self, theta, X):
        log_p_x1 = (
            jnp.log(0.5)
            + self.normal_logpdf(
                X, -self.scale * theta, self.sigma1
            )
        )

        log_p_x2 = (
            jnp.log(0.5)
            + self.normal_logpdf(
                X, theta, self.sigma2
            )
        )

        log_p_x = jnp.logaddexp(log_p_x1, log_p_x2)

        log_p_y_given_x = self.normal_logpdf(
            self.y, X, self.sigma_y
        )

        return -jnp.sum(log_p_x + log_p_y_given_x)

    def log_marginal(self, theta):
        var1 = self.sigma1**2 + self.sigma_y**2
        var2 = self.sigma2**2 + self.sigma_y**2

        log_p1 = (
            jnp.log(0.5)
            + self.normal_logpdf(
                self.y, -self.scale * theta, jnp.sqrt(var1)
            )
        )

        log_p2 = (
            jnp.log(0.5)
            + self.normal_logpdf(
                self.y, theta, jnp.sqrt(var2)
            )
        )

        return jnp.sum(jnp.logaddexp(log_p1, log_p2))

    def marginal(self, theta):
        return jnp.exp(self.log_marginal(theta))

    def log_target(self, theta, N):
        return N * self.log_marginal(theta)