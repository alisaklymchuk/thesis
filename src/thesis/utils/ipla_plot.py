from collections import deque

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np


class LiveIPLAPlot:
    def __init__(
        self,
        model,
        population_sizes,
        theta_limits=(-20.0, 20.0),
        grid_size=1000,
        theta_window=200,
        particle_window=200,
        histogram_bins=30,
        current_theta_linestyle=":",
        theta_histogram_label="Recent theta iterates",
        theta_title="Theta target and recent iterates",
        particle_title="Latent particle positions (colour indicates birth batch)",
    ):
        self.model = model
        self.theta_limits = theta_limits
        self.theta_grid = jnp.linspace(
            theta_limits[0], theta_limits[1], grid_size
        )
        self.theta_values = deque(maxlen=theta_window)
        self.particle_frames = deque(maxlen=particle_window)
        self.current_N = None
        self.birth_batches = []
        self.current_batch = 0
        self.histogram_bins = histogram_bins
        self.current_theta_linestyle = current_theta_linestyle
        self.theta_histogram_label = theta_histogram_label
        self.theta_title = theta_title
        self.particle_title = particle_title
        self.target_densities = {
            N: self._compute_target_density(N) for N in population_sizes
        }
        max_target_density = max(
            float(np.max(density)) for density in self.target_densities.values()
        )
        histogram_density_bound = self.histogram_bins / (
            theta_limits[1] - theta_limits[0]
        )
        self.theta_y_max = 1.05 * max(
            max_target_density, histogram_density_bound
        )

        plt.ion()
        self.figure, (self.theta_axis, self.particle_axis) = plt.subplots(
            2, 1, figsize=(10, 8)
        )
        self.figure.show()

    def _compute_target_density(self, N):
        grid = np.asarray(self.theta_grid)
        log_density = np.asarray(
            jax.vmap(lambda value: self.model.log_target(value, N))(
                self.theta_grid
            )
        )
        density = np.exp(log_density - np.max(log_density))
        normalizer = np.trapezoid(density, grid)
        if not np.isfinite(normalizer) or normalizer <= 0:
            raise ValueError("Could not normalize the target density for plotting")
        return density / normalizer

    def update(self, step, theta, X, N, record_theta=True, draw=True):
        if self.current_N is None:
            self.current_N = N
            self.birth_batches = [0] * N
        elif N != self.current_N:
            if N < self.current_N:
                raise ValueError(
                    "The live plot does not support shrinking populations"
                )
            self.current_batch += 1
            self.birth_batches.extend([self.current_batch] * (N - self.current_N))
            self.current_N = N
            self.theta_values.clear()

        theta_value = float(np.asarray(theta).reshape(-1)[0])
        if record_theta:
            self.theta_values.append(theta_value)

        if not draw:
            return

        particle_values = np.asarray(X)
        if particle_values.ndim > 1:
            particle_values = particle_values.reshape(N, -1)[:, 0]
        else:
            particle_values = particle_values.reshape(-1)
        if particle_values.size != N:
            raise ValueError("The first dimension of X must match N")
        self.particle_frames.append((step, particle_values.copy()))

        grid = np.asarray(self.theta_grid)
        if N not in self.target_densities:
            raise ValueError(f"No target density was prepared for N={N}")
        density = self.target_densities[N]

        self.theta_axis.clear()
        self.theta_axis.plot(grid, density, label="Current target")
        if self.theta_values:
            values = np.asarray(self.theta_values)
            in_range = values[
                (values >= self.theta_limits[0])
                & (values <= self.theta_limits[1])
            ]
            if in_range.size:
                self.theta_axis.hist(
                    in_range,
                    bins=self.histogram_bins,
                    range=self.theta_limits,
                    density=True,
                    alpha=0.35,
                    label=self.theta_histogram_label,
                )
        self.theta_axis.axvline(
            theta_value,
            color="black",
            linestyle=self.current_theta_linestyle,
            label="Current theta",
        )
        self.theta_axis.set(
            title=f"{self.theta_title} (N={N}, step={step})",
            xlabel="theta",
            ylabel="Density",
        )
        self.theta_axis.set_xlim(*self.theta_limits)
        self.theta_axis.set_ylim(0.0, self.theta_y_max)
        self.theta_axis.legend(loc="upper right")

        self.particle_axis.clear()
        for frame_step, values in self.particle_frames:
            self.particle_axis.scatter(
                np.full(values.size, frame_step),
                values,
                c=np.asarray(self.birth_batches[: values.size]),
                cmap="viridis",
                vmin=0,
                vmax=max(self.current_batch, 1),
                s=10,
                alpha=0.7,
            )
        self.particle_axis.set(
            title=self.particle_title,
            xlabel="Iteration",
            ylabel="X (first coordinate)",
        )
        first_step = self.particle_frames[0][0]
        self.particle_axis.set_xlim(first_step, max(step, first_step + 1))
        self.figure.tight_layout()
        self.figure.canvas.draw_idle()
        plt.pause(0.001)

    def finish(self):
        plt.ioff()
        plt.show()
