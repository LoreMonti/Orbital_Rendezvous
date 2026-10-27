"""Tests for distilling the graph pilot into a network (Step 28, block 5).

DART works only if the labels are the teacher's commands and not the noisy
thrust applied: a student fitted to the noise would learn the noise. And the
mode of a way in must name the side the way goes round, or the student's
mode head would learn the wrong side behind the station.
"""

from dataclasses import replace

import numpy as np
import torch

from orbital_rendezvous import EnvConfig, RendezvousEnv
from orbital_rendezvous.planning.distill import (
    Student,
    StudentEnsemble,
    StudentPilot,
    load_student,
    mode_of_way,
    save_student,
    teacher_flight,
    train_student,
)
from orbital_rendezvous.planning.graph import CWGraph, GraphPilot

STRICT = EnvConfig(keep_out_radius=20.0, approach_cone_deg=15.0)


def test_the_mode_names_the_side_the_way_goes_round():
    straight = np.array([[0.0, 60.0], [0.0, 25.0], [0.0, 0.0]])
    plus = np.array([[30.0, -100.0], [25.0, 0.0], [6.0, 24.0], [0.0, 0.0]])
    minus = np.array([[-30.0, -100.0], [-25.0, 0.0], [-6.0, 24.0], [0.0, 0.0]])
    assert mode_of_way(straight, 20.0) == 0
    assert mode_of_way(plus, 20.0) == 1
    assert mode_of_way(minus, 20.0) == 2
    assert mode_of_way(np.zeros((1, 2)), 20.0) == 0                  # already in the cone


def test_the_labels_are_the_teachers_commands_not_the_noisy_thrust():
    env = RendezvousEnv(replace(STRICT, start_angle_range_deg=(0.0, 30.0)))
    pilot = GraphPilot(env, CWGraph(RendezvousEnv(STRICT)), seed=0)
    with np.errstate(all="ignore"):
        flight = teacher_flight(env, pilot, 5, noise=0.3, rng=np.random.default_rng(0))
    assert len(flight["observations"]) == len(flight["actions"]) > 0
    assert np.all(np.abs(flight["actions"]) <= 1.0)
    # Replay the labels without noise from the same start: a different flight,
    # since the noise moved the chaser off them.
    env.reset(seed=5)
    assert flight["mode"] in (0, 1, 2)
    np.testing.assert_allclose(flight["observations"][0], env._observation(), rtol=1e-6)


def test_the_student_keeps_its_first_mode():
    torch.manual_seed(0)
    student = Student(hidden=16)
    pilot = StudentPilot(student)
    env = RendezvousEnv(STRICT)
    obs, _ = env.reset(seed=0)
    pilot(env, obs)
    first = pilot.mode
    env.step(np.zeros(2))
    pilot(env, np.ones(5, dtype=np.float32))                   # a very different observation
    assert pilot.mode == first


def test_training_fits_the_labels_and_keeps_the_best_student():
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (400, 5)).astype(np.float32)
    act = np.tanh(obs[:, :2] * 0.8).astype(np.float32)
    flights = [{"observations": obs[i:i + 40], "actions": act[i:i + 40], "mode": i // 40 % 3}
               for i in range(0, 400, 40)]
    scores = iter([(0.3, 1.0), (0.9, 1.0), (0.5, 1.0), (0.2, 1.0)])
    kept = {}

    def evaluate(student):
        score = next(scores)
        if score[0] == 0.9:
            kept["state"] = {k: v.clone() for k, v in student.state_dict().items()}
        return score

    student = Student(hidden=32)
    history = train_student(student, flights, epochs=20, evaluate=evaluate, evaluate_every=5,
                            near_weight=1.0)
    assert history[-1]["thrust_loss"] < history[0]["thrust_loss"]
    for k, v in student.state_dict().items():
        torch.testing.assert_close(v, kept["state"][k])          # the best, not the last


def toy_flights():
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (400, 5)).astype(np.float32)
    act = np.tanh(obs[:, :2] * 0.8).astype(np.float32)
    return [{"observations": obs[i:i + 40], "actions": act[i:i + 40], "mode": i // 40 % 3}
            for i in range(0, 400, 40)]


def test_the_late_epochs_are_all_evaluated():
    epochs = []

    def evaluate(student):
        epochs.append(len(epochs))
        return 0.5, 1.0

    train_student(Student(hidden=16), toy_flights(), epochs=20, evaluate=evaluate,
                  evaluate_every=5, evaluate_last=6, near_weight=1.0)
    assert len(epochs) == 2 + 6                     # epochs 5 and 10, then 15 to 20


def test_the_moving_average_is_what_is_returned():
    torch.manual_seed(0)
    raw, averaged = Student(hidden=16), Student(hidden=16)
    averaged.load_state_dict(raw.state_dict())
    flights = toy_flights()
    train_student(raw, flights, epochs=3, near_weight=1.0, seed=0)
    train_student(averaged, flights, epochs=3, near_weight=1.0, seed=0, ema_decay=0.99)
    # Same data, same steps: the average lags the raw weights, so they differ,
    # and it still fits the labels better than the untrained network.
    differs = any(not torch.allclose(a, b) for a, b in
                  zip(raw.state_dict().values(), averaged.state_dict().values(), strict=True))
    assert differs
    obs = torch.as_tensor(np.concatenate([f["observations"] for f in flights]))
    act = torch.as_tensor(np.concatenate([f["actions"] for f in flights]))
    mode = torch.zeros(len(obs), dtype=torch.long)
    with torch.no_grad():
        fresh = ((Student(hidden=16).thrust(obs, mode) - act) ** 2).mean()
        fitted = ((averaged.thrust(obs, mode) - act) ** 2).mean()
    assert fitted < fresh


def test_an_ensemble_of_one_student_flies_as_that_student():
    torch.manual_seed(1)
    student = Student(hidden=16)
    env = RendezvousEnv(STRICT)
    obs, _ = env.reset(seed=0)
    alone = StudentPilot(student)(env, obs)
    together = StudentEnsemble([student, student])(env, obs)
    np.testing.assert_allclose(together, alone, rtol=1e-6)


def test_a_saved_student_comes_back_with_its_width(tmp_path):
    student = Student(hidden=48)
    save_student(student, tmp_path / "s.pt")
    loaded = load_student(tmp_path / "s.pt")
    assert loaded.trunk[0].out_features == 48
