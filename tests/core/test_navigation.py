"""Tests for navigation: the Kalman estimate a controller flies on (Step 29).

A filter with a wrong transition or a sign error in its gain still produces an
estimate, and a controller still flies on it, so the result would look like a
controller that is merely less robust. So the filter is checked where its
answer is known: without noise it is the truth; with noise it beats the raw
measurement; and the rule of the corridor judges the true state, never the
estimate the controller sees.
"""

import numpy as np

from orbital_rendezvous import EnvConfig, RendezvousEnv
from orbital_rendezvous.core.navigation import (
    EstimateView,
    KalmanFilter,
    Navigated,
    NavigationConfig,
)

STRICT = EnvConfig(keep_out_radius=20.0, approach_cone_deg=15.0)


def test_the_sensor_error_grows_with_the_range_above_a_floor():
    config = NavigationConfig(range_share=0.01, floor=0.02)
    assert config.sigma(np.array([0.0, 200.0])) == 2.0
    assert config.sigma(np.array([0.0, 1.0])) == 0.02


def test_without_noise_the_filter_follows_the_true_state():
    env = RendezvousEnv(STRICT)
    env.reset(seed=0)
    kf = KalmanFilter(env, NavigationConfig(range_share=0.0, floor=1e-9, thrust_floor=0.0))
    kf.start(env.state[:2])
    rng = np.random.default_rng(0)
    for _ in range(60):
        action = rng.uniform(-1, 1, size=2)
        env.step(action)
        kf.predict(env.config.max_thrust * action)
        kf.update(env.state[:2])
    np.testing.assert_allclose(kf.state, env.state, atol=1e-6)   # the velocity too


def test_the_estimate_beats_the_raw_measurement():
    env = RendezvousEnv(STRICT)
    env.reset(seed=1)
    config = NavigationConfig(range_share=0.02)
    kf = KalmanFilter(env, config)
    rng = np.random.default_rng(1)
    raw, filtered = [], []
    kf.start(env.state[:2] + config.sigma(env.state[:2]) * rng.normal(size=2))
    for _ in range(100):
        env.step(np.zeros(2))
        z = env.state[:2] + config.sigma(env.state[:2]) * rng.normal(size=2)
        kf.predict(np.zeros(2))
        kf.update(z)
        raw.append(np.linalg.norm(z - env.state[:2]))
        filtered.append(np.linalg.norm(kf.state[:2] - env.state[:2]))
    assert np.mean(filtered[20:]) < 0.5 * np.mean(raw[20:])


def test_the_controller_sees_the_estimate_and_the_rule_judges_the_truth():
    env = RendezvousEnv(STRICT)
    env.reset(seed=2)
    seen = []

    def controller(view, obs):
        seen.append((view.state.copy(), obs.copy()))
        return np.zeros(2)

    nav = Navigated(controller, env, NavigationConfig(range_share=0.05), seed=0)
    nav(env, None)
    state, obs = seen[0]
    assert not np.allclose(state, env.state)                    # an estimate, not the truth
    np.testing.assert_allclose(obs, EstimateView(env, state).observation())
    # The environment itself still holds, and steps, the true state.
    truth = env.state.copy()
    env.step(np.zeros(2))
    np.testing.assert_allclose(env.state, env.phi @ truth, atol=1e-12)
