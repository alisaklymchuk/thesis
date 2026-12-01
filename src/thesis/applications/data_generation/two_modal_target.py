
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def generate_data(
    seed=108,
    n_observations=100,
    mu1=-15.0,
    mu2=10.0,
    sigma1=0.01,
    sigma2=0.05,
    sigma_y=0.5,
):
    key = jax.random.key(seed)
    key_component, key_x, key_y = jax.random.split(key, 3)

    component1 = jax.random.bernoulli(key_component, p=0.5, shape=(n_observations,))

    means = jnp.where(component1, mu1, mu2)
    sigmas = jnp.where(component1, sigma1, sigma2)

    x = means + sigmas * jax.random.normal(
        key_x, shape=(n_observations,)
    )

    y = x + sigma_y * jax.random.normal(
        key_y, shape=(n_observations,)
    )

    return y


if __name__ == "__main__":
    y = generate_data()

    project_root = Path(__file__).resolve().parents[4]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    np.save(data_dir / "two_modal_target.npy", np.asarray(y))

    print("Dataset generated successfully.")
    print("Observations shape:", y.shape)
    print("Observation mean:", jnp.mean(y))
    print("Observation standard deviation:", jnp.std(y))