"""Plots and animation for comparing controllers.
results = {name: (time, states, forces, info)}, each value as returned by simulate()."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


def plot_results(results, params):
    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    labels = ["x (m)", "x_dot (m/s)", "theta (rad)", "theta_dot (rad/s)", "force (N)"]

    for name, (time, states, forces, info) in results.items():
        for i in range(4):
            axes[i].plot(time, states[:, i], label=name)
        axes[4].step(time[:-1], forces, where="post", label=name)

    for ax, label in zip(axes, labels):
        ax.set_ylabel(label)
        ax.grid(True)
    for ax, lim in ((axes[0], params["x_max"]), (axes[4], params["F_max"])):
        ax.axhline(lim, color="k", ls="--", lw=1)
        ax.axhline(-lim, color="k", ls="--", lw=1)

    axes[0].legend()
    axes[4].set_xlabel("time (s)")
    fig.tight_layout()
    return fig


def animate_cartpole(results, params, fps=30):
    """One row per controller, fixed camera, real-time playback.
    Keep a reference to the returned object, or the animation stops."""
    L = 2 * params["l"]          # uniform rod: full length is twice pivot-to-COM
    x_max = params["x_max"]
    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(9, 3.2 * n), squeeze=False)

    artists = []
    for ax, (name, (time, states, _, _)) in zip(axes[:, 0], results.items()):
        ax.set_xlim(-x_max - L, x_max + L)
        ax.set_ylim(-L - 0.1, L + 0.1)      # room for the pole to fall
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.axhline(0, color="gray", lw=1)
        for s in (-x_max, x_max):
            ax.axvline(s, color="k", ls="--", lw=1)
        cart = ax.add_patch(Rectangle((0, -0.05), 0.2, 0.1, color="tab:blue"))
        pole, = ax.plot([], [], "o-", color="tab:red", lw=4, markevery=[0])
        clock = ax.text(0.02, 0.88, "", transform=ax.transAxes)
        artists.append((time, states, cart, pole, clock))

    t_end = max(r[0][-1] for r in results.values())

    def update(frame):
        t = frame / fps
        for time, states, cart, pole, clock in artists:
            i = min(np.searchsorted(time, t), len(time) - 1)
            x, theta = states[i, 0], states[i, 2]
            cart.set_x(x - 0.1)          # x = cart centre (rail limit applies to it)
            pole.set_data([x, x + L * np.sin(theta)], [0, L * np.cos(theta)])
            clock.set_text(f"t = {time[i]:.2f} s")

    fig.tight_layout()
    return FuncAnimation(fig, update, frames=int(t_end * fps) + 1,
                         interval=1000 / fps, repeat=True)