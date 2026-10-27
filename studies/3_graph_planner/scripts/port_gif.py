"""The way round the station, flown by the graph pilot and by its students (Steps 28-30).

The graph pilot, which uses no neural network, and the four networks distilled
from it, flown as one, side by side from the same held-out start behind the
station, in the game view of Part 1 with the keep-out sphere, the approach
cone and the graph's nodes drawn in. Both views share one scale and one clock.
The students are read from a run of `distill.py`.

Usage:
    python studies/3_graph_planner/scripts/port_gif.py                  # in a window
    python studies/3_graph_planner/scripts/port_gif.py \
        --gif studies/3_graph_planner/assets/port.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Polygon

from orbital_rendezvous import RendezvousEnv
from orbital_rendezvous.core.evaluation import HELD_OUT_SEED, rollout
from orbital_rendezvous.core.utils import build_configs, load_config
from orbital_rendezvous.planning.distill import StudentEnsemble, load_student
from orbital_rendezvous.planning.graph import CWGraph, GraphPilot
from orbital_rendezvous.viz.game_view import (
    BACKGROUND,
    GREEN,
    GRID,
    MUTED,
    RED,
    GameView,
    add_legend,
    scene_extent,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="studies/2_oriented_port/configs/ppo_corridor.yaml")
    parser.add_argument("--run", default="runs/distill/ensemble512",
                        help="the run of distill.py holding the students")
    parser.add_argument("--start", type=int, default=144,
                        help="held-out start: 144 is 110 m out, straight behind the station")
    parser.add_argument("--frames", type=int, default=140)
    parser.add_argument("--gif", default=None, help="Save a GIF here instead of opening a window.")
    return parser.parse_args()


def draw_corridor(ax, graph: CWGraph) -> None:
    """The keep-out sphere, the approach cone and the graph's nodes, under the flight.

    On screen the along-track axis is horizontal and the radial one vertical, as
    in `GameView`; the cone opens along +y, to the right.
    """
    ec = graph.env.config
    ax.add_patch(Circle((0.0, 0.0), ec.keep_out_radius, color=RED, alpha=0.16, zorder=1))
    ax.add_patch(Circle((0.0, 0.0), ec.keep_out_radius, fill=False, color=RED, lw=1.2,
                        alpha=0.7, zorder=1))
    half = np.radians(ec.approach_cone_deg)
    reach = 1.6 * ec.keep_out_radius
    ax.add_patch(Polygon([(0.0, 0.0), (reach * np.cos(half), reach * np.sin(half)),
                          (reach * np.cos(half), -reach * np.sin(half))],
                         color=GREEN, alpha=0.35, zorder=1))
    ax.annotate("keep-out sphere", (0.0, -ec.keep_out_radius), xytext=(0, -10),
                textcoords="offset points", ha="center", va="top", color="#fca5a5",
                fontsize=8, zorder=14)
    ax.annotate("cone", (reach * np.cos(half), 0.0), xytext=(4, 0), textcoords="offset points",
                ha="left", va="center", color=GREEN, fontsize=8, zorder=14)
    nodes = graph.points[1:]
    ax.scatter(nodes[:, 1], nodes[:, 0], s=4, color=GRID, alpha=0.9, zorder=1, linewidths=0)


def main() -> None:
    args = parse_args()
    if args.gif:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    env_config, reward_config = build_configs(load_config(args.config))
    env = RendezvousEnv(env_config, reward_config)
    graph = CWGraph(RendezvousEnv(env_config, reward_config))
    seed = HELD_OUT_SEED + args.start
    students = sorted(Path(args.run).glob("student_s*.pt"))
    if not students:
        raise SystemExit(f"no students in {args.run}: run distill.py first")
    pilots = (
        ("GRAPH PILOT  ·  no neural network", GraphPilot(env, graph, seed=seed)),
        (f"{len(students)} NETWORKS FLOWN AS ONE  ·  learned from the pilot",
         StudentEnsemble([load_student(p) for p in students])),
    )
    with np.errstate(all="ignore"):   # spurious matmul warnings of Accelerate on macOS
        runs = [rollout(env, pilot, seed) for _, pilot in pilots]
    for (name, _), run in zip(pilots, runs, strict=True):
        print(f"{name}: {run.outcome.value} in {run.time:.0f} s, {run.delta_v:.2f} m/s")

    fig = plt.figure(figsize=(15.0, 8.4), facecolor=BACKGROUND)
    fig.canvas.manager.set_window_title("Orbital Rendezvous: round the station")
    grid = fig.add_gridspec(2, 2, height_ratios=[10.0, 1.2], wspace=0.08, hspace=0.12,
                            left=0.02, right=0.98, top=0.89, bottom=0.02)
    views = [GameView.from_env(fig, grid[0, i], env) for i in range(2)]
    add_legend(fig.add_subplot(grid[1, :]), ncol=6)
    extent = scene_extent(*(run.positions for run in runs))
    for view, run, (name, _) in zip(views, runs, pilots, strict=True):
        draw_corridor(view.ax_plane, graph)
        view.load(run.positions, run.velocities, run.thrusts, run.outcome, name, extent=extent)
    fig.text(0.5, 0.975, f"Start {args.start + 1} of the 200 unseen, "
             f"{np.hypot(*runs[0].positions[0]):.0f} m behind the station. The only way in is "
             "the green cone; the red sphere is forbidden; grey dots, the graph's nodes",
             ha="center", va="top", color=MUTED, fontsize=11)

    last = max(run.positions.shape[0] for run in runs) - 1
    schedule = [int(k) for k in np.unique(np.linspace(0, last, args.frames).astype(int))]
    schedule += [last] * (args.frames // 4)

    def update(frame):
        for view in views:
            view.draw(schedule[frame])
        return []

    animation = FuncAnimation(fig, update, frames=len(schedule), interval=40, blit=False,
                              repeat=False)
    if args.gif:
        Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        animation.save(args.gif, writer=PillowWriter(fps=20), dpi=72,
                       savefig_kwargs={"facecolor": BACKGROUND})
        print(f"GIF saved to {args.gif}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
