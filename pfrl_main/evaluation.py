from __future__ import annotations

from typing import Any, Callable

from .envs import StoreTask, make_evaluation_env


def evaluate_policy(
    config: dict[str, Any],
    task: StoreTask,
    *,
    phase: str,
    policy: Callable[[Any, Any], int],
) -> dict[str, float]:
    totals = {
        "cost_total": 0.0,
        "cost_order": 0.0,
        "cost_holding": 0.0,
        "cost_lost_sales": 0.0,
        "cost_waste": 0.0,
        "demand": 0.0,
        "sales": 0.0,
        "lost_sales": 0.0,
    }
    episodes = int(config["evaluation"]["episodes"])
    length = int(config["evaluation"]["episode_length"])
    for episode in range(episodes):
        env = make_evaluation_env(config, task, phase=phase, episode=episode)
        state, _ = env.reset()
        done = False
        while not done:
            action = int(policy(state, env))
            state, _, done, info = env.step(action)
            for key in totals:
                totals[key] += float(info[key])
    periods = episodes * length
    result = {key: value / periods for key, value in totals.items()}
    result["normalized_cost"] = totals["cost_total"] / (periods * task.scale_lambda)
    result["service_level"] = totals["sales"] / max(totals["demand"], 1e-12)
    return result


def metric_row(
    task: StoreTask,
    summary: dict[str, float],
    *,
    phase: str,
    algorithm: str,
    method: str,
    step: int,
    lead_time: int | None = None,
    shelf_life: int | None = None,
    horizon: int | None = None,
) -> dict[str, Any]:
    return {
        "meta_seed": task.meta_seed,
        "environment": task.environment,
        "algorithm": algorithm,
        "method": method,
        "phase": phase,
        "step": int(step),
        "store_id": task.store_id,
        "scale_group": task.scale_group,
        "scale_lambda": task.scale_lambda,
        "lead_time": "" if lead_time is None else int(lead_time),
        "shelf_life": "" if shelf_life is None else int(shelf_life),
        "horizon": "" if horizon is None else int(horizon),
        **summary,
    }


METRIC_FIELDS = [
    "meta_seed",
    "environment",
    "algorithm",
    "method",
    "phase",
    "step",
    "store_id",
    "scale_group",
    "scale_lambda",
    "lead_time",
    "shelf_life",
    "horizon",
    "normalized_cost",
    "service_level",
    "cost_total",
    "cost_order",
    "cost_holding",
    "cost_lost_sales",
    "cost_waste",
    "demand",
    "sales",
    "lost_sales",
]

