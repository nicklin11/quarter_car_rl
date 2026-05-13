from __future__ import annotations

import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np

from quarter_car_rl.env import QuarterCarChaosEnv


def rollout(
    env: QuarterCarChaosEnv,
    model=None,
    steps: int = 1000,
    deterministic: bool = True,
    initial_state=None,
):
    reset_kwargs = {}
    if initial_state is not None:
        reset_kwargs["options"] = {"state": initial_state}
    obs, _ = env.reset(**reset_kwargs)
    states = [obs.copy()]
    actions = []

    for _ in range(steps):
        if model is None:
            action = np.array([0.0], dtype=np.float32)
        else:
            action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, _ = env.step(action)
        states.append(obs.copy())
        actions.append(float(np.asarray(action).reshape(-1)[0]))
        if terminated or truncated:
            break

    return np.asarray(states), np.asarray(actions)


def plot_phase_portraits(
    model,
    env: QuarterCarChaosEnv,
    steps: int = 2000,
    save_path: str | Path | None = None,
    show: bool = False,
    initial_state=None,
) -> Path | None:
    ctrl_env = QuarterCarChaosEnv(
        params=env.params,
        dt=env.dt,
        max_episode_steps=env.max_episode_steps,
        k1=env.k1,
        k2=env.k2,
    )
    if initial_state is None:
        initial_state = env.reset()[0]

    uncontrolled_states, _ = rollout(env, model=None, steps=steps, initial_state=initial_state)
    controlled_states = None
    if model is not None:
        controlled_states, _ = rollout(ctrl_env, model=model, steps=steps, initial_state=initial_state)

    if controlled_states is None:
        fig, axes = plt.subplots(1, 1, figsize=(7, 6))
        axes.plot(uncontrolled_states[:, 0], uncontrolled_states[:, 2], lw=0.8)
        axes.set_title("Uncontrolled")
        axes.set_xlabel("Z1")
        axes.set_ylabel("dZ1")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].plot(uncontrolled_states[:, 0], uncontrolled_states[:, 2], lw=0.8)
        axes[0].set_title("Uncontrolled")
        axes[0].set_xlabel("Z1")
        axes[0].set_ylabel("dZ1")

        axes[1].plot(controlled_states[:, 0], controlled_states[:, 2], lw=0.8)
        axes[1].set_title("Controlled")
        axes[1].set_xlabel("Z1")
        axes[1].set_ylabel("dZ1")

    fig.tight_layout()

    output_path = None
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)
    return output_path


def plot_comparison_phase_portraits(
    baseline_states: np.ndarray,
    controlled_states: np.ndarray,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Path | None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].plot(baseline_states[:, 0], baseline_states[:, 2], lw=0.8, color="tab:blue")
    axes[0].set_title("Baseline")
    axes[0].set_xlabel("Z1")
    axes[0].set_ylabel("dZ1")
    axes[1].plot(controlled_states[:, 0], controlled_states[:, 2], lw=0.8, color="tab:green")
    axes[1].set_title("Controlled")
    axes[1].set_xlabel("Z1")
    axes[1].set_ylabel("dZ1")
    fig.tight_layout()
    output_path = None
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path
