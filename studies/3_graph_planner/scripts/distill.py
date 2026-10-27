"""Distil the graph pilot into one network, and an ensemble of four (Step 28, block 5).

Three phases, each skipped if its output exists:

1. **collect**: the graph pilot flies ``--flights`` training starts, in
   parallel, with DART noise on the thrust applied; the student's observations,
   the teacher's commands and the mode of its way are saved to
   ``<run>/flights.npz``.
2. **train**: one two-headed student per seed in ``--seeds``, in parallel, each
   fitted to the same flights with a moving average of its weights, evaluated
   on 300 validation starts every 5 epochs and at each of the last 15, the
   best kept and saved to ``<run>/student_s<seed>.pt``.
3. **evaluate**: every student, and the ensemble of all of them, flies the 200
   held-out starts of Parts 2 and 3, without errors, with thrust errors, and on
   a Kalman estimate from a sensor off by 1 % and 5 % of the range (Step 29),
   the last with thrust errors too; a row each is added to
   ``studies/3_graph_planner/assets/student.json``.

Training, validation and held-out starts use disjoint seeds. Flights already
collected for another run can be copied into the new run's directory.

Usage:
    caffeinate -ims python studies/3_graph_planner/scripts/distill.py --run runs/distill/ensemble512
    python studies/3_graph_planner/scripts/distill.py --run runs/distill/s256 --hidden 256
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orbital_rendezvous import RendezvousEnv
from orbital_rendezvous.core.evaluation import HELD_OUT_SEED, docked_by_sector, rollout
from orbital_rendezvous.core.navigation import Navigated, NavigationConfig, ThrustError
from orbital_rendezvous.core.rewards import Outcome
from orbital_rendezvous.core.utils import build_configs, load_config
from orbital_rendezvous.planning.distill import (
    Student,
    StudentEnsemble,
    StudentPilot,
    load_student,
    save_student,
    teacher_flight,
    train_student,
)
from orbital_rendezvous.planning.graph import CWGraph, GraphPilot

TRAIN_SEED, VALIDATION_SEED = 200_000, 300_000
SECTORS = (0.0, 45.0, 90.0, 135.0, 180.0)
EDGES = list(zip(SECTORS[:-1], SECTORS[1:], strict=True))
# (thrust error, angle error in degrees, navigation error as a share of the range)
CONDITIONS = ((0.0, 0.0, None), (0.1, 3.0, None), (0.0, 0.0, 0.01), (0.0, 0.0, 0.05),
              (0.1, 3.0, 0.05))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="studies/2_oriented_port/configs/ppo_corridor.yaml")
    parser.add_argument("--run", default="runs/distill/ensemble512")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3],
                        help="one student per training seed, all on the same flights")
    parser.add_argument("--flights", type=int, default=12_000)
    parser.add_argument("--noise", type=float, default=0.1, help="beyond 40 m")
    parser.add_argument("--noise-near", type=float, default=0.02, help="within 40 m")
    parser.add_argument("--hidden", type=int, default=512, help="units per layer")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--ema", type=float, default=0.999, help="0 for the raw weights")
    parser.add_argument("--validation", type=int, default=300, help="validation starts")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--results", default="studies/3_graph_planner/assets/student.json")
    return parser.parse_args()


def make_env(config_path: str) -> RendezvousEnv:
    return RendezvousEnv(*build_configs(load_config(config_path)))


def collect_one(job):
    config_path, seed, noise, noise_near = job
    env = make_env(config_path)
    pilot = GraphPilot(env, CWGraph(make_env(config_path)), seed=seed)
    with np.errstate(all="ignore"):   # spurious matmul warnings of Accelerate on macOS
        return teacher_flight(env, pilot, seed, noise, np.random.default_rng(seed),
                              noise_near=noise_near)


def load_flights(path: Path) -> list[dict]:
    with np.load(path) as data:   # read every array once
        observations, actions = data["observations"], data["actions"]
        lengths, modes = data["lengths"], data["modes"]
    ends = np.cumsum(lengths)
    return [{"observations": observations[e - n:e], "actions": actions[e - n:e], "mode": m}
            for e, n, m in zip(ends, lengths, modes, strict=True)]


def train_one(job):
    """One student, in its own process and on one thread, so that seeds train side by side."""
    import torch

    args, seed = job
    torch.set_num_threads(1)
    run = Path(args.run)
    flights = load_flights(run / "flights.npz")
    validation = [VALIDATION_SEED + i for i in range(args.validation)]

    def evaluate(student: Student) -> tuple[float, float]:
        pilot, env = StudentPilot(student), make_env(args.config)
        runs = [rollout(env, pilot, s) for s in validation]
        docked = [r for r in runs if r.outcome is Outcome.DOCKED]
        cost = float(np.median([r.delta_v for r in docked])) if docked else float("inf")
        print(f"  seed {seed}: {len(docked)} of {len(runs)} validation starts docked",
              flush=True)
        return len(docked) / len(runs), cost

    student = Student(hidden=args.hidden)
    with np.errstate(all="ignore"):
        history = train_student(student, flights, epochs=args.epochs, evaluate=evaluate,
                                evaluate_last=15, ema_decay=args.ema, seed=seed)
    save_student(student, run / f"student_s{seed}.pt")
    (run / f"history_s{seed}.json").write_text(json.dumps(history, indent=1))
    return seed


def fly_student(job):
    import torch

    config_path, student_paths, seed, magnitude, angle, kappa = job
    torch.set_num_threads(1)
    env = make_env(config_path)
    students = [load_student(p) for p in student_paths]
    controller = StudentPilot(students[0]) if len(students) == 1 else StudentEnsemble(students)
    if kappa is not None:
        navigation = NavigationConfig(range_share=kappa, thrust_share=magnitude)
        controller = Navigated(controller, env, navigation, seed + 1)
    if magnitude or angle:
        controller = ThrustError(controller, magnitude, angle, seed)
    with np.errstate(all="ignore"):
        return rollout(env, controller, seed)


def main() -> None:
    args = parse_args()
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    flights_path = run / "flights.npz"
    if not flights_path.exists():
        began = time.time()
        jobs = [(args.config, TRAIN_SEED + i, args.noise, args.noise_near)
                for i in range(args.flights)]
        with ProcessPoolExecutor(args.workers) as pool:
            flights = list(pool.map(collect_one, jobs, chunksize=16))
        lengths = np.array([len(f["actions"]) for f in flights])
        np.savez(flights_path,
                 observations=np.concatenate([f["observations"] for f in flights]),
                 actions=np.concatenate([f["actions"] for f in flights]),
                 lengths=lengths, modes=np.array([f["mode"] for f in flights]),
                 docked=np.array([f["docked"] for f in flights]))
        print(f"collected {len(flights)} flights, {sum(f['docked'] for f in flights)} docked "
              f"under noise, {lengths.sum()} steps, {(time.time() - began) / 60:.1f} min")

    todo = [s for s in args.seeds if not (run / f"student_s{s}.pt").exists()]
    if todo:
        began = time.time()
        with ProcessPoolExecutor(len(todo)) as pool:
            for seed in pool.map(train_one, [(args, s) for s in todo]):
                print(f"student of seed {seed} trained", flush=True)
        print(f"trained {len(todo)} students in {(time.time() - began) / 60:.1f} min")

    table_path = Path(args.results)
    table = json.loads(table_path.read_text()) if table_path.exists() else {"results": {}}
    paths = [str(run / f"student_s{s}.pt") for s in args.seeds]
    pilots = [(f"student {run.name} s{s}", [p]) for s, p in zip(args.seeds, paths, strict=True)]
    if len(paths) > 1:
        pilots.append((f"ensemble {run.name}", paths))
    for label, student_paths in pilots:
        for magnitude, angle, kappa in CONDITIONS:
            jobs = [(args.config, student_paths, HELD_OUT_SEED + i, magnitude, angle, kappa)
                    for i in range(200)]
            with ProcessPoolExecutor(args.workers) as pool:
                runs = list(pool.map(fly_student, jobs))
            docked = [r for r in runs if r.outcome is Outcome.DOCKED]
            outcomes = {o.value: sum(r.outcome is o for r in runs)
                        for o in {r.outcome for r in runs}}
            sectors = docked_by_sector(runs, SECTORS)
            dv = float(np.median([r.delta_v for r in docked])) if docked else float("nan")
            t = float(np.median([r.time for r in docked])) if docked else float("nan")
            name = label + (f", thrust error {magnitude:.2f}, {angle:.0f} deg"
                            if magnitude or angle else "") + (
                f", navigation error {100 * kappa:g} % of range" if kappa is not None else "")
            print(f"{name}: {len(docked)}/200 docked, {outcomes}, {dv:.2f} m/s, {t:.0f} s, "
                  f"by sector {sectors}", flush=True)
            table["results"][name] = {
                "docked": len(docked), "episodes": 200, "outcomes": outcomes,
                "delta_v_median": dv, "time_median": t, "students": len(student_paths),
                "hidden": args.hidden, "flights": args.flights,
                "by_sector": [{"from_deg": a, "to_deg": b, "docked": d, "starts": n}
                              for (a, b), (d, n) in zip(EDGES, sectors, strict=True)],
            }
            table["description"] = ("The graph pilot distilled into networks with DART "
                                     "(scripts/distill.py), on the 200 held-out starts; "
                                     "an ensemble flies its students as one.")
            table_path.parent.mkdir(parents=True, exist_ok=True)
            table_path.write_text(json.dumps(table, indent=1))
    print(f"Results saved to {table_path}")


if __name__ == "__main__":
    main()
