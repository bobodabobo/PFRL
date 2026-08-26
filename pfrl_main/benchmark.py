from __future__ import annotations

from typing import Any

import numpy as np

from .envs import StoreTask, make_training_env
from .evaluation import evaluate_policy


def cbs_action(env, level: float, cap: float) -> int:
    quantity = min(float(cap), max(0.0, float(level) - env.inventory_position))
    return env.quantity_to_action_ceil(quantity)


def tune_cbs(config: dict[str, Any], task: StoreTask) -> dict[str, float]:
    benchmark = config["benchmark"]
    levels = np.linspace(
        float(benchmark["level_min"]),
        float(benchmark["level_max"]),
        int(benchmark["level_count"]),
    )
    caps = [float(value) for value in benchmark["caps"]]
    episodes = int(benchmark["search_episodes"])
    best = (float("inf"), 0.0, 0.0)
    for level in levels:
        for cap in caps:
            env = make_training_env(config, task)
            total_cost = 0.0
            total_periods = 0
            for _ in range(episodes):
                _, _ = env.reset()
                done = False
                while not done:
                    _, _, done, info = env.step(cbs_action(env, float(level), cap))
                    total_cost += float(info["cost_total"])
                    total_periods += 1
            normalized = total_cost / (total_periods * task.scale_lambda)
            candidate = (normalized, float(level), cap)
            if candidate < best:
                best = candidate
    return {"search_normalized_cost": best[0], "base_stock_level": best[1], "order_cap": best[2]}


def evaluate_cbs(config: dict[str, Any], task: StoreTask, policy: dict[str, float], phase: str) -> dict[str, float]:
    return evaluate_policy(
        config,
        task,
        phase=phase,
        policy=lambda _state, env: cbs_action(env, policy["base_stock_level"], policy["order_cap"]),
    )

