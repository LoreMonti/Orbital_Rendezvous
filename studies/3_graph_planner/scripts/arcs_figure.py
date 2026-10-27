"""Flying at each node against tracking the graph's arcs, from one start (Step 28).

The same graph, the same way in, the same MPC: on the left the pilot whose MPC
flies towards the next node, on the right the one whose MPC tracks the exact
arc of the leg in time. The first fights the Coriolis drift all the way; the
second coasts, and fires mostly where a leg begins or ends. Left: the two
paths, which nearly coincide; middle: the thrust against time; right: the fuel
spent.

Usage:
    python studies/3_graph_planner/scripts/arcs_figure.py
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from orbital_rendezvous import RendezvousEnv
from orbital_rendezvous.core.evaluation import HELD_OUT_SEED, rollout
from orbital_rendezvous.core.utils import build_configs, load_config
from orbital_rendezvous.planning.graph import CWGraph, GraphPilot

NODES, ARCS = "#eb6834", "#2a78d6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="studies/2_oriented_port/configs/ppo_corridor.yaml")
    parser.add_argument("--start", type=int, default=144,
                        help="held-out start: 144 is 110 m out, straight behind the station")
    parser.add_argument("--plot", default="studies/3_graph_planner/assets/arcs_vs_nodes.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env_config, reward_config = build_configs(load_config(args.config))
    env = RendezvousEnv(env_config, reward_config)
    graph = CWGraph(RendezvousEnv(env_config, reward_config))
    seed = HELD_OUT_SEED + args.start
    env.reset(seed=seed)
    planner = GraphPilot(env, graph, seed=seed)
    planner.plan(env.state.copy(), 0)
    way = graph.points[planner.way]

    flights = {}
    with np.errstate(all="ignore"):   # spurious matmul warnings of Accelerate on macOS
        for track in (False, True):
            flights[track] = rollout(env, GraphPilot(env, graph, seed=seed, track=track), seed)
    labels = {False: "flying at each node", True: "tracking the arcs"}
    colors = {False: NODES, True: ARCS}

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(16, 5.6),
                                              gridspec_kw={"width_ratios": [0.9, 1.0, 1.0]})
    cone = np.radians(env_config.approach_cone_deg)
    left.add_patch(plt.Circle((0, 0), env_config.keep_out_radius, color="0.85", zorder=0))
    left.fill([0, -60 * np.sin(cone), 60 * np.sin(cone)], [0, 60 * np.cos(cone),
              60 * np.cos(cone)], color="#dff0d8", zorder=0)
    left.text(0, -27, "keep-out sphere", ha="center", fontsize=8, color="0.35")
    left.text(0, 50, "cone", ha="center", fontsize=9, color="#3c763d")
    left.plot(way[:, 0], way[:, 1], "o", color="0.45", ms=6, zorder=2)
    for track, run in flights.items():
        path = np.vstack([run.start[None, :2], run.positions])
        left.plot(path[:, 0], path[:, 1], "-", color=colors[track], lw=2.2, zorder=3)
    left.plot(*flights[True].start[:2], "o", color="black", ms=7, zorder=4)
    left.annotate("start, 110 m behind", flights[True].start[:2], xytext=(8, 4),
                  textcoords="offset points", fontsize=9)
    # The two paths nearly coincide: their names go in the empty corner, in their colours.
    for i, track in enumerate((False, True)):
        left.text(0.03, 0.97 - 0.06 * i, labels[track], transform=left.transAxes, va="top",
                  fontsize=10, color=colors[track], weight="bold")
    left.text(0.03, 0.85, "grey dots: the graph's way in", transform=left.transAxes,
              va="top", fontsize=9, color="0.35")
    left.set_aspect("equal")
    left.set_xlim(-75, 45)
    left.set_xlabel("x, radial (m)")
    left.set_ylabel("y, along track (m)")
    left.set_title("The same path round the station...", fontsize=12, loc="left")
    left.grid(alpha=0.2)

    dt = env_config.time_step
    for track, run in flights.items():
        t = dt * np.arange(1, len(run.thrusts) + 1)
        # Over 30 s, three steps, so that the bursts and the coasts read apart.
        share = np.linalg.norm(run.thrusts, axis=1) / (np.sqrt(2.0) * env_config.max_thrust)
        share = np.convolve(share, np.ones(3) / 3.0, mode="same")
        middle.plot(t, share, "-", color=colors[track], lw=1.8, alpha=0.9)
        spent = np.cumsum(np.linalg.norm(run.thrusts, axis=1)) * dt / env_config.mass
        right.plot(t, spent, "-", color=colors[track], lw=2.2)
        right.annotate(f"{labels[track]}\n{spent[-1]:.2f} m/s in {t[-1]:.0f} s",
                       (t[-1], spent[-1]), xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=10, color=colors[track], weight="bold")
    middle.set_xlabel("time (s)")
    middle.set_ylabel("thrust, share of the largest, over 30 s")
    middle.set_title("...one fires all the way, the other in bursts", fontsize=12,
                     loc="left")
    right.set_xlabel("time (s)")
    right.set_ylabel(r"fuel spent, $\Delta v$ (m/s)")
    right.set_title("Coasting between burns costs 40 % less", fontsize=12, loc="left")
    right.set_xlim(0, 1.5 * max(r.time for r in flights.values()))
    for ax in (middle, right):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=120)
    for track, run in flights.items():
        print(f"{labels[track]}: {run.outcome.value}, {run.delta_v:.2f} m/s, {run.time:.0f} s")
    print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
