"""Navigation: the controller sees an estimate of the state, not the state itself.

Every controller so far read the true state of the chaser. A real one measures
its position relative to the target, with a lidar or a camera, and estimates
its velocity. Here a sensor measures the position each step with an error that
grows with the range, as those sensors' do,

    z_k = r_k + e_k,    e_k ~ N(0, sigma_k^2 I),    sigma_k = max(sigma_0, kappa |r_k|),

and a Kalman filter on the exact Clohessy-Wiltshire step, with the commanded
thrust known, turns the measurements into an estimate of the full state:

    predict:  s^- = Phi s + Gamma u,              P^- = Phi P Phi^T + Q,
    update:   K = P^- H^T (H P^- H^T + sigma^2 I)^-1,
              s = s^- + K (z - H s^-),           P = (I - K H) P^-,    H = [I 0].

``Q`` is the uncertainty of the thrust applied: a share ``thrust_share`` of the
thrust commanded, as with errors in magnitude and direction, and a floor
``thrust_floor`` of the largest thrust. The filter starts from the first
measurement, its velocity unknown to ``velocity_std``.

`Navigated` wraps a controller: it runs the filter and hands the controller an
`EstimateView` of the environment, whose ``state`` is the estimate. The
physics, the rule of the corridor and the judgement of a docking stay on the
true state, in the environment itself. `ThrustError`, the other error of a
real flight, applies the commanded thrust off in magnitude and direction; the
filter knows only the command.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orbital_rendezvous.core.env import RendezvousEnv

H = np.hstack([np.eye(2), np.zeros((2, 2))])


@dataclass(frozen=True)
class NavigationConfig:
    """The sensor and the filter. See the module docstring."""

    range_share: float = 0.01        # kappa: position error as a share of the range
    floor: float = 0.02              # m, sigma_0: the error close in
    velocity_std: float = 0.05       # m/s, the filter's first velocity uncertainty
    thrust_share: float = 0.0        # share of the commanded thrust that may be off
    thrust_floor: float = 0.005      # share of the largest thrust always uncertain

    def sigma(self, position: np.ndarray) -> float:
        """The standard deviation of one position measurement, per axis."""
        return max(self.floor, self.range_share * float(np.linalg.norm(position)))


class KalmanFilter:
    """The filter on the exact CW step, for one flight."""

    def __init__(self, env: RendezvousEnv, config: NavigationConfig):
        self.env, self.config = env, config
        self.state = np.zeros(4)
        self.cov = np.eye(4)

    def start(self, z: np.ndarray) -> None:
        """From the first measurement: the position measured, the velocity unknown."""
        s = self.config.sigma(z)
        self.state = np.append(z, [0.0, 0.0])
        self.cov = np.diag([s * s, s * s, self.config.velocity_std ** 2,
                            self.config.velocity_std ** 2])

    def predict(self, thrust: np.ndarray) -> None:
        """One step of the dynamics with the thrust commanded, in newtons."""
        cfg, env = self.config, self.env
        self.state = env.phi @ self.state + env.gamma @ thrust
        spread = cfg.thrust_share * np.abs(thrust) + cfg.thrust_floor * env.config.max_thrust
        q = env.gamma @ np.diag(spread ** 2) @ env.gamma.T
        self.cov = env.phi @ self.cov @ env.phi.T + q

    def update(self, z: np.ndarray) -> None:
        """Fold in one position measurement."""
        s = self.config.sigma(z)
        innovation = H @ self.cov @ H.T + s * s * np.eye(2)
        gain = self.cov @ H.T @ np.linalg.inv(innovation)
        self.state = self.state + gain @ (z - H @ self.state)
        self.cov = (np.eye(4) - gain @ H) @ self.cov


class EstimateView:
    """The environment as the controller sees it: everything true but the state."""

    def __init__(self, env: RendezvousEnv, state: np.ndarray):
        self._env = env
        self.state = state

    def __getattr__(self, name):
        return getattr(self._env, name)

    def observation(self) -> np.ndarray:
        """The observation the environment would give in the estimated state."""
        return RendezvousEnv._observation(self)


class Navigated:
    """A controller flying on a Kalman estimate from noisy position measurements."""

    def __init__(self, controller, env: RendezvousEnv, config: NavigationConfig, seed: int):
        if env.config.side_choice or env.config.engine_switch:
            raise ValueError("navigation supports a plain two-axis thrust only")
        self.controller, self.config = controller, config
        self.filter = KalmanFilter(env, config)
        self.rng = np.random.default_rng(seed)
        self.command = np.zeros(2)
        self.errors: list[float] = []   # |estimate - truth| of the position, each step

    def measure(self, env: RendezvousEnv) -> np.ndarray:
        position = env.state[:2]
        return position + self.config.sigma(position) * self.rng.normal(size=2)

    def thrust(self, env: RendezvousEnv, action: np.ndarray) -> np.ndarray:
        """The thrust the environment applies for ``action``, as `RendezvousEnv.step` does."""
        command = np.clip(np.asarray(action, dtype=float), -1.0, 1.0).copy()
        command[0] *= env.mirror
        command[np.abs(command) < env.config.thrust_deadzone] = 0.0
        return env.config.max_thrust * command

    def __call__(self, env: RendezvousEnv, obs: np.ndarray) -> np.ndarray:
        z = self.measure(env)
        if env.steps == 0:
            self.filter.start(z)
        else:
            self.filter.predict(self.thrust(env, self.command))
            self.filter.update(z)
        self.errors.append(float(np.linalg.norm(self.filter.state[:2] - env.state[:2])))
        view = EstimateView(env, self.filter.state.copy())
        self.command = np.asarray(self.controller(view, view.observation()), dtype=float)
        return self.command


class ThrustError:
    """A controller whose commanded thrust is applied with a random error."""

    def __init__(self, controller, magnitude: float, angle_deg: float, seed: int):
        self.controller, self.magnitude = controller, magnitude
        self.angle = np.radians(angle_deg)
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs):
        action = np.asarray(self.controller(env, obs), dtype=float)
        scale = 1.0 + self.magnitude * self.rng.normal()
        turn = self.angle * self.rng.normal()
        c, s = np.cos(turn), np.sin(turn)
        return np.clip(scale * np.array([c * action[0] - s * action[1],
                                         s * action[0] + c * action[1]]), -1.0, 1.0)
