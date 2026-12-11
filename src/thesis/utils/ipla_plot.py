import shutil
import tempfile
from collections import deque
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def target_density(model, N, theta_grid):
    """Normalised theta target ``exp(model.log_target(theta, N))`` on a grid."""
    grid = np.asarray(theta_grid)
    log_density = np.asarray(
        jax.vmap(lambda value: model.log_target(value, N))(jnp.asarray(theta_grid))
    )
    density = np.exp(log_density - np.max(log_density))
    normalizer = np.trapezoid(density, grid)
    if not np.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("Could not normalize the target density for plotting")
    return density / normalizer


def plot_last_iterates(
    model,
    thetas,
    N,
    n_iter=None,
    theta_limits=None,
    bins=60,
    grid_size=2000,
):
    """Histogram of the last theta iterates of parallel runs against the target.

    ``thetas`` holds one scalar last iterate per run and ``N`` is the population
    size of the target they are compared with. Returns the matplotlib figure.
    """
    values = np.asarray(thetas).reshape(-1)
    if theta_limits is None:
        half_width = 1.15 * float(np.max(np.abs(values)))
        theta_limits = (-half_width, half_width)
    grid = np.linspace(theta_limits[0], theta_limits[1], grid_size)
    density = target_density(model, N, grid)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.hist(
        values,
        bins=bins,
        range=theta_limits,
        density=True,
        color="#257de0",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.6,
        label=f"Last iterates of {values.size} runs",
    )
    axis.plot(
        grid, density, color="#f47230", linewidth=2, label=f"Target (N={N})"
    )
    title = f"Annealed IPLA: last theta iterate of {values.size} parallel runs"
    if n_iter is not None:
        title += f" ({n_iter} iterations)"
    axis.set_title(title, color="#191919")
    axis.set_xlabel("theta", color="#666666")
    axis.set_ylabel("Density", color="#666666")
    axis.set_xlim(*theta_limits)
    axis.set_ylim(bottom=0.0)
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors="#666666")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c2c2c2")
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


class LiveParallelIPLAPlot:
    """Live histogram of theta across parallel runs against the current target.

    The top panel shows the distribution of the current theta over all runs,
    the target for the current population size N, and the first target as a
    fixed reference; its axes are fixed so the concentration of the target as
    N grows is visible. The bottom panel shows the theta paths of a few runs.
    """

    def __init__(
        self,
        model,
        population_sizes,
        n_runs,
        n_iter,
        theta_limits=(-8.0, 8.0),
        bins=100,
        grid_size=2000,
        n_traces=40,
        schedule_note="",
        title="Annealed IPLA",
        animation_path=None,
        animation_fps=15,
        animation_dpi=80,
    ):
        self.n_runs = n_runs
        self.title = title
        self.single_target = len(population_sizes) == 1
        self.theta_limits = theta_limits
        self.bins = bins
        self.bin_width = (theta_limits[1] - theta_limits[0]) / bins
        self.n_traces = min(n_traces, n_runs)
        self.trace_steps = []
        self.trace_values = []

        grid = np.linspace(theta_limits[0], theta_limits[1], grid_size)
        self.target_densities = {
            N: target_density(model, N, grid) for N in population_sizes
        }
        first_N = population_sizes[0]
        y_max = 1.2 * max(
            float(np.max(density)) for density in self.target_densities.values()
        )

        self.interactive = matplotlib.get_backend().lower() != "agg"
        if self.interactive:
            plt.ion()
        self.figure, (self.theta_axis, self.trace_axis) = plt.subplots(
            2, 1, figsize=(10, 8), height_ratios=(3, 2)
        )

        edges = np.linspace(theta_limits[0], theta_limits[1], bins + 1)
        self.bars = self.theta_axis.bar(
            edges[:-1],
            np.zeros(bins),
            width=self.bin_width,
            align="edge",
            color="#257de0",
            alpha=0.75,
            edgecolor="white",
            linewidth=0.4,
            label=f"Current theta of {n_runs} runs",
        )
        if not self.single_target:
            self.theta_axis.plot(
                grid,
                self.target_densities[first_N],
                color="#666666",
                linewidth=1.2,
                linestyle="--",
                label=f"First target (N={first_N})",
            )
        (self.target_line,) = self.theta_axis.plot(
            grid,
            self.target_densities[first_N],
            color="#f47230",
            linewidth=2,
            label="Target",
        )
        # Placeholder so tight_layout reserves room for the per-frame title.
        self.theta_axis.set(title=title, xlabel="theta", ylabel="Density")
        self.theta_axis.set_xlim(*theta_limits)
        self.theta_axis.set_ylim(0.0, y_max)
        self.theta_axis.legend(loc="upper center", frameon=False)

        self.trace_lines = self.trace_axis.plot(
            np.empty((0, self.n_traces)),
            np.empty((0, self.n_traces)),
            color="#257de0",
            alpha=0.35,
            linewidth=0.8,
        )
        trace_title = f"Theta paths of {self.n_traces} of the runs"
        if schedule_note:
            trace_title += f" ({schedule_note})"
        self.trace_axis.set(
            title=trace_title, xlabel="Iteration", ylabel="theta"
        )
        self.trace_axis.set_xlim(0, max(n_iter, 1))
        self.trace_axis.set_ylim(*theta_limits)

        for axis in (self.theta_axis, self.trace_axis):
            axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
            axis.set_axisbelow(True)
            axis.tick_params(colors="#666666")
            axis.xaxis.label.set_color("#666666")
            axis.yaxis.label.set_color("#666666")
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                axis.spines[side].set_color("#c2c2c2")
        self.figure.tight_layout()

        # The GIF is written to a local temp file and moved into place at the
        # end: writing it straight into a cloud-synced folder can time out.
        self.writer = None
        self.animation_path = None
        if animation_path is not None:
            from matplotlib.animation import PillowWriter

            self.animation_path = Path(animation_path)
            self._temp_dir = tempfile.TemporaryDirectory()
            self._temp_path = Path(self._temp_dir.name) / self.animation_path.name
            self.writer = PillowWriter(fps=animation_fps)
            self.writer.setup(self.figure, str(self._temp_path), dpi=animation_dpi)
        if self.interactive:
            self.figure.show()

    def update(self, step, thetas, N):
        values = np.asarray(thetas).reshape(self.n_runs, -1)[:, 0]
        counts, _ = np.histogram(values, bins=self.bins, range=self.theta_limits)
        for bar, height in zip(self.bars, counts / (values.size * self.bin_width)):
            bar.set_height(height)
        self.target_line.set_ydata(self.target_densities[N])
        target_label = "Target" if self.single_target else "Current target"
        self.target_line.set_label(f"{target_label} (N={N})")
        self.theta_axis.legend(loc="upper center", frameon=False)
        self.theta_axis.set_title(
            f"{self.title}: theta across {self.n_runs} parallel runs, "
            f"N = {N}, iteration {step}"
        )

        self.trace_steps.append(step)
        self.trace_values.append(values[: self.n_traces].copy())
        paths = np.asarray(self.trace_values)
        for index, line in enumerate(self.trace_lines):
            line.set_data(self.trace_steps, paths[:, index])

        if self.writer is not None:
            self.writer.grab_frame()
        if self.interactive:
            self.figure.canvas.draw_idle()
            plt.pause(0.001)

    def finish(self):
        if self.writer is not None:
            self.writer.finish()
            self.animation_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self._temp_path, self.animation_path)
            self._temp_dir.cleanup()
            self.writer = None
        if self.interactive:
            plt.ioff()
            plt.show()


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
        return target_density(self.model, N, self.theta_grid)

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
