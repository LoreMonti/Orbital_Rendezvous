"""The graph pilot and the V-bar procedure flying on a navigation estimate (Step 29).

Each controller flies the 200 held-out starts on a Kalman estimate of its state
(`core.navigation`), from position measurements off by a share ``kappa`` of
the range, for every ``kappa`` given, with and without thrust errors of 10 % and
3 degrees. Prints, for each run, the dockings, the outcomes, the median cost
of the dockings and the median error of the estimate, adds them to a JSON file
(runs already there are skipped, so the study resumes), and draws the figure.

Usage:
    python studies/3_graph_planner/scripts/navigation_eval.py
    python studies/3_graph_planner/scripts/navigation_eval.py --kappas 0 0.01 --no-thrust-error
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from orbital_rendezvous import RendezvousEnv  # noqa: E402
from orbital_rendezvous.core.baselines import VbarApproach  # noqa: E402
from orbital_rendezvous.core.evaluation import HELD_OUT_SEED, rollout  # noqa: E402
from orbital_rendezvous.core.navigation import (  # noqa: E402
    Navigated,
    NavigationConfig,
    ThrustError,
)
from orbital_rendezvous.core.rewards import Outcome  # noqa: E402
from orbital_rendezvous.core.utils import build_configs, load_config  # noqa: E402
from orbital_rendezvous.planning.graph import CWGraph, GraphPilot  # noqa: E402

CONTROLLERS = {"graph pilot": "#2a78d6", "V-bar procedure": "#eb6834"}
THRUST_ERROR, ANGLE_ERROR = 0.1, 3.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="studies/2_oriented_port/configs/ppo_corridor.yaml")
    parser.add_argument("--kappas", type=float, nargs="+",
                        default=[0.0, 0.005, 0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--no-thrust-error", action="store_true",
                        help="skip the runs with thrust errors")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--results", default="studies/3_graph_planner/assets/navigation.json")
    parser.add_argument("--figure", default="studies/3_graph_planner/assets/navigation.png")
    return parser.parse_args()


def fly(job):
    config_path, who, seed, kappa, thrust = job
    env_config, reward_config = build_configs(load_config(config_path))
    env = RendezvousEnv(env_config, reward_config)
    if who == "graph pilot":
        controller = GraphPilot(env, CWGraph(RendezvousEnv(env_config, reward_config)),
                                seed=seed)
    else:
        controller = VbarApproach(env, approach_time=200.0)
    navigation = NavigationConfig(range_share=kappa,
                                  thrust_share=THRUST_ERROR if thrust else 0.0)
    navigated = Navigated(controller, env, navigation, seed + 1)
    flown = ThrustError(navigated, THRUST_ERROR, ANGLE_ERROR, seed) if thrust else navigated
    with np.errstate(all="ignore"):   # spurious matmul warnings of Accelerate on macOS
        run = rollout(env, flown, seed)
    # Where each estimate was made: the start, then the state after each step.
    where = np.hypot(*np.vstack([run.start[None, :2], run.positions[:-1]]).T)
    errors = np.array(navigated.errors)
    return run, float(np.median(errors)), float(np.median(errors[where < 20.0])) \
        if (where < 20.0).any() else float("nan")


def key(who: str, kappa: float, thrust: bool) -> str:
    return f"{who}, kappa {kappa:g}" + (", thrust error" if thrust else "")


def figure(table: dict, path: Path) -> None:
    """Dockings and fuel against the navigation error, one panel each."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    labels: list[list[tuple[float, float, str]]] = [[], []]
    for thrust, style in ((False, "-"), (True, "--")):
        for who, color in CONTROLLERS.items():
            rows = sorted((r["kappa"], r) for r in table.values()
                          if r["controller"] == who and r["thrust_error"] == thrust)
            if not rows:
                continue
            x = [100 * k for k, _ in rows]
            for i, field in enumerate(("docked", "delta_v_median")):
                y = [r[field] for _, r in rows]
                axes[i].plot(x, y, style, color=color, lw=2, marker="o", ms=6)
                labels[i].append((x[-1], y[-1], who + (", thrust errors" if thrust else "")))
    for ax, marks in zip(axes, labels, strict=True):
        # Labels at the ends of the lines, pushed apart where the ends meet.
        low, high = ax.get_ylim()
        gap, placed = 0.06 * (high - low), []
        for x, y, text in sorted(marks, key=lambda m: -m[1]):
            at = min(y, placed[-1] - gap) if placed else y
            placed.append(at)
            ax.annotate(text, (x, y), xytext=(x + 0.15, at), va="center", fontsize=9,
                        color="0.25")
    axes[0].set_title("With errors of 3-5 % the graph pilot docks more often",
                      fontsize=11, loc="left")
    axes[0].set_ylabel("docked, of 200")
    axes[1].set_title("It pays for the errors in fuel; the procedure does not",
                      fontsize=11, loc="left")
    axes[1].set_ylabel(r"median $\Delta v$ of the dockings, m/s")
    for ax in axes:
        ax.set_xlabel("position error of the sensor, % of the range")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.2, 100 * max(r["kappa"] for r in table.values()) * 1.55)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Figure saved to {path}")


def main() -> None:
    args = parse_args()
    path = Path(args.results)
    data = json.loads(path.read_text()) if path.exists() else {"results": {}}
    data["description"] = ("The graph pilot and the V-bar procedure on the 200 held-out starts, "
                           "flying on a Kalman estimate from position measurements off by "
                           "kappa of the range; thrust errors 10 % and 3 deg where marked.")
    table = data["results"]
    seeds = range(HELD_OUT_SEED, HELD_OUT_SEED + args.episodes)
    for thrust in (False,) if args.no_thrust_error else (False, True):
        for kappa in args.kappas:
            for who in CONTROLLERS:
                name = key(who, kappa, thrust)
                if name in table:
                    continue
                jobs = [(args.config, who, s, kappa, thrust) for s in seeds]
                with ProcessPoolExecutor(args.workers) as pool:
                    results = list(pool.map(fly, jobs))
                runs = [r for r, _, _ in results]
                docked = [r for r in runs if r.outcome is Outcome.DOCKED]
                outcomes = {o.value: sum(r.outcome is o for r in runs)
                            for o in {r.outcome for r in runs}}
                row = {
                    "controller": who, "kappa": kappa, "thrust_error": thrust,
                    "docked": len(docked), "episodes": len(runs), "outcomes": outcomes,
                    "delta_v_median": float(np.median([r.delta_v for r in docked])),
                    "time_median": float(np.median([r.time for r in docked])),
                    "estimate_error_median": float(np.median([e for _, e, _ in results])),
                    "estimate_error_inside_sphere": float(np.nanmedian(
                        [e for _, _, e in results])),
                }
                table[name] = row
                print(f"{name}: {row['docked']}/{row['episodes']} {outcomes}, "
                      f"{row['delta_v_median']:.2f} m/s, {row['time_median']:.0f} s, "
                      f"estimate off by {row['estimate_error_median']:.2f} m "
                      f"({row['estimate_error_inside_sphere']:.3f} m inside the sphere)",
                      flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data, indent=1))
    figure(table, Path(args.figure))


if __name__ == "__main__":
    main()
