from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.integrate import solve_ivp


DEFAULT_PARAMS: dict[str, float] = {
    "alpha": 2.33,
    "beta0": 10.0,
    "zeta": 0.05,
    "gamma": 0.113,
    "d0": 0.06,
    "omega": 7.0,
}


def quarter_car_rhs(
    t: float,
    state: np.ndarray,
    u: float,
    params: dict[str, float] | None = None,
) -> np.ndarray:
    p = DEFAULT_PARAMS if params is None else params
    z1, z2, v1, v2 = state
    alpha = p["alpha"]
    beta = p["beta0"] if z2 < 0.0 else 0.0
    zeta = p["zeta"]
    gamma = p["gamma"]
    d0 = p["d0"]
    omega = p["omega"]

    dz1 = v1
    dz2 = v2
    dv1 = (
        -(1.0 + alpha) * z1
        - 2.0 * zeta * (1.0 + alpha) * v1
        + alpha * beta * z2
        + (1.0 + alpha) * u
    )
    dv2 = (
        alpha * z1
        + 2.0 * zeta * alpha * v1
        - alpha * beta * z2
        - gamma
        + d0 * (omega**2) * np.sin(omega * t)
        - alpha * u
    )
    return np.array([dz1, dz2, dv1, dv2], dtype=float)


def static_equilibrium(params: dict[str, float] | None = None) -> np.ndarray:
    p = DEFAULT_PARAMS if params is None else params
    z1_star = -p["gamma"]
    z2_star = -(p["gamma"] * (1.0 + p["alpha"])) / (p["alpha"] * p["beta0"])
    return np.array([z1_star, z2_star, 0.0, 0.0], dtype=np.float32)


class QuarterCarChaosEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        params: dict[str, float] | None = None,
        dt: float = 0.01,
        max_episode_steps: int = 2000,
        k0: float = 0.0,
        k1: float = 1.0,
        k2: float = 0.01,
        k_tire: float = 1.0,
    ) -> None:
        super().__init__()
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.dt = float(dt)
        self.max_episode_steps = int(max_episode_steps)
        self.k0 = float(k0)
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.k_tire = float(k_tire)
        eq = static_equilibrium(self.params)
        self._z1_star = float(eq[0])
        self._z2_star = float(eq[1])

        self.observation_space = spaces.Box(
            low=np.full(4, -1e6, dtype=np.float32),
            high=np.full(4, 1e6, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.state = static_equilibrium(self.params).astype(np.float32)
        self._step_count = 0
        self._t = 0.0

    def _integrate(self, u: float) -> np.ndarray:
        y0 = np.asarray(self.state, dtype=float)
        t0 = self._t
        sol = solve_ivp(
            fun=lambda t, y: quarter_car_rhs(t, y, u=u, params=self.params),
            t_span=(t0, t0 + self.dt),
            y0=y0,
            method="RK45",
            t_eval=[t0 + self.dt],
            rtol=1e-8,
            atol=1e-8,
            max_step=self.dt,
        )
        if not sol.success or sol.y.size == 0:
            raise RuntimeError(f"solve_ivp failed: {sol.message}")
        return sol.y[:, -1].astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        state = options.get("state")
        if state is None:
            state = static_equilibrium(self.params)
        self.state = np.asarray(state, dtype=np.float32)
        self._step_count = 0
        self._t = 0.0
        return self.state.copy(), {}

    def step(self, action: np.ndarray | float):
        u = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        u = float(np.clip(u, -1.0, 1.0))

        next_state = self._integrate(u)
        self.state = next_state
        self._step_count += 1
        self._t += self.dt

        reward = -(
            self.k0 * float((next_state[0] - self._z1_star) ** 2)
            + self.k_tire * float((next_state[1] - self._z2_star) ** 2)
            + self.k1 * float(next_state[2] ** 2)
            + self.k2 * float(u**2)
        )
        terminated = bool(not np.all(np.isfinite(next_state)))
        truncated = self._step_count >= self.max_episode_steps
        info = {"u": u, "step_count": self._step_count}
        return next_state.copy(), reward, terminated, truncated, info

