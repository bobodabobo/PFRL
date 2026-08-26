from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from .seeds import derive_seed


@dataclass(frozen=True)
class StoreTask:
    meta_seed: int
    environment: str
    store_id: int
    scale_group: str
    scale_lambda: float
    ordering_cost: float
    holding_cost: float
    lost_sales_cost: float
    waste_cost: float
    task_seed: int
    training_demand_seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_cost_coefficients(
    environment_config: dict[str, Any], rng: np.random.Generator
) -> tuple[float, float, float, float]:
    return (
        float(rng.uniform(*environment_config["ordering_cost"])),
        float(rng.uniform(*environment_config["holding_cost"])),
        float(rng.uniform(*environment_config["lost_sales_cost"])),
        float(rng.uniform(*environment_config["waste_cost"])),
    )


def build_store_tasks(config: dict[str, Any], environment: str, meta_seed: int) -> list[StoreTask]:
    env_cfg = config["environment"]
    matched = bool(config.get("matched_non_scale_factors", False))
    group_by_store: list[tuple[str, float]] = []
    for group in config["store_groups"]:
        group_by_store.extend([(str(group["name"]), float(group["lambda"]))] * int(group["count"]))
    tasks: list[StoreTask] = []
    shared_costs = None
    if matched:
        rng = np.random.default_rng(derive_seed("task", meta_seed, environment, 0))
        shared_costs = _sample_cost_coefficients(env_cfg, rng)
    for store_id, (group_name, scale_lambda) in enumerate(group_by_store):
        seed_store_id = 0 if matched else store_id
        if matched:
            cost_coefficients = shared_costs
        else:
            rng = np.random.default_rng(derive_seed("task", meta_seed, environment, store_id))
            cost_coefficients = _sample_cost_coefficients(env_cfg, rng)
        tasks.append(
            StoreTask(
                meta_seed=int(meta_seed),
                environment=str(environment),
                store_id=store_id,
                scale_group=group_name,
                scale_lambda=scale_lambda,
                ordering_cost=cost_coefficients[0],
                holding_cost=cost_coefficients[1],
                lost_sales_cost=cost_coefficients[2],
                waste_cost=cost_coefficients[3],
                task_seed=derive_seed("task-runtime", meta_seed, environment, seed_store_id),
                training_demand_seed=derive_seed(
                    "demand", "train", meta_seed, environment, seed_store_id
                ),
            )
        )
    return tasks


def sinusoidal_poisson_demand(
    *,
    history_length: int,
    episode_length: int,
    minimum: float,
    maximum: float,
    period: float,
    seed: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    times = np.arange(-int(history_length), int(episode_length), dtype=np.float64)
    means = minimum + (maximum - minimum) * (
        1.0 + np.sin(2.0 * np.pi * times / float(period) + phase)
    ) / 2.0
    demands = rng.poisson(means).astype(np.float32)
    return demands, phase, means


class InventoryEnv:
    def __init__(
        self,
        task: StoreTask,
        environment_config: dict[str, Any],
        *,
        episode_length: int,
        demand_seed: int,
        fixed_demand: bool,
    ) -> None:
        self.task = task
        self.config = deepcopy(environment_config)
        self.environment = task.environment
        self.lead_time = int(environment_config["lead_time"])
        self.shelf_life = int(environment_config["shelf_life"])
        self.history_length = int(environment_config["history_length"])
        self.grid_level = int(environment_config["grid_level"])
        self.max_order = float(environment_config["max_order"])
        self.inventory_cap = (
            5.0 * self.max_order if self.environment == "lost_sales" else None
        )
        self.action_dim = self.grid_level + 1
        self.order_step = self.max_order / self.grid_level
        self.episode_length = int(episode_length)
        self.demand_seed = int(demand_seed)
        self.fixed_demand = bool(fixed_demand)
        self._fixed_sequence = self._make_demand(self.demand_seed) if fixed_demand else None
        self._reset_index = 0
        self._demands = np.empty(0, dtype=np.float32)
        self._pipeline: deque[float]
        self._inventory: float | np.ndarray
        self._step = 0
        if self.environment not in {"lost_sales", "perishable"}:
            raise ValueError(f"Unsupported environment: {self.environment}")

    @property
    def observation_dim(self) -> int:
        inventory_dim = 1 if self.environment == "lost_sales" else self.shelf_life - 1
        return self.history_length + inventory_dim + max(0, self.lead_time - 1)

    @property
    def inventory_position(self) -> float:
        on_hand = float(self._inventory if np.isscalar(self._inventory) else np.sum(self._inventory))
        return on_hand + float(sum(self._pipeline))

    def _make_demand(self, seed: int) -> np.ndarray:
        values, _, _ = sinusoidal_poisson_demand(
            history_length=self.history_length,
            episode_length=self.episode_length,
            minimum=float(self.config["demand_min"]),
            maximum=float(self.config["demand_max"]),
            period=float(self.config["demand_period"]),
            seed=seed,
        )
        return values

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        if self.fixed_demand:
            self._demands = self._fixed_sequence.copy()
        else:
            sequence_seed = derive_seed(self.demand_seed, "reset", self._reset_index)
            self._demands = self._make_demand(sequence_seed)
            self._reset_index += 1
        self._pipeline = deque([0.0] * max(0, self.lead_time - 1))
        if self.environment == "lost_sales":
            self._inventory = 0.0
        else:
            self._inventory = np.zeros(self.shelf_life - 1, dtype=np.float64)
        self._step = 0
        return self._observation(), {"inventory_position": self.inventory_position}

    def action_to_quantity(self, action: int) -> float:
        action = int(action)
        if not 0 <= action < self.action_dim:
            raise ValueError(f"action must be between 0 and {self.action_dim - 1}.")
        return float(action) * self.order_step

    def quantity_to_action_ceil(self, quantity: float) -> int:
        action = int(np.ceil(max(0.0, float(quantity)) / self.order_step - 1e-12))
        return min(max(action, 0), self.action_dim - 1)

    def _observation(self) -> np.ndarray:
        obs = np.zeros(self.observation_dim, dtype=np.float32)
        obs[: self.history_length] = self._demands[self._step : self._step + self.history_length]
        cursor = self.history_length
        if self.environment == "lost_sales":
            obs[cursor] = float(self._inventory)
            cursor += 1
        else:
            inventory = np.asarray(self._inventory, dtype=np.float32)
            obs[cursor : cursor + inventory.size] = inventory
            cursor += inventory.size
        if self.lead_time > 1:
            obs[cursor:] = np.asarray(self._pipeline, dtype=np.float32)
        return obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self._step >= self.episode_length:
            raise RuntimeError("Episode has ended; call reset().")
        order = self.action_to_quantity(action)
        demand = float(self._demands[self.history_length + self._step])
        if self.environment == "lost_sales":
            sales, lost_sales, holding, perished = self._lost_sales_transition(demand)
        else:
            sales, lost_sales, holding, perished = self._perishable_transition(demand)

        lam = self.task.scale_lambda
        cost_order = lam * self.task.ordering_cost * order
        cost_holding = lam * self.task.holding_cost * holding
        cost_lost = lam * self.task.lost_sales_cost * lost_sales
        cost_waste = lam * self.task.waste_cost * perished if self.environment == "perishable" else 0.0
        total_cost = cost_order + cost_holding + cost_lost + cost_waste

        arrival_next = self._advance_pipeline(order)
        if self.environment == "lost_sales":
            self._inventory = float(self._inventory) + arrival_next
        elif arrival_next:
            self._inventory[-1] += arrival_next

        self._step += 1
        done = self._step >= self.episode_length
        info = {
            "demand": demand,
            "order": order,
            "arrival_next": arrival_next,
            "sales": sales,
            "lost_sales": lost_sales,
            "holding": holding,
            "perished": perished,
            "pipeline": float(sum(self._pipeline)),
            "inventory_position": self.inventory_position,
            "cost_order": cost_order,
            "cost_holding": cost_holding,
            "cost_lost_sales": cost_lost,
            "cost_waste": cost_waste,
            "cost_total": total_cost,
            "scale_lambda": lam,
        }
        return self._observation(), -float(total_cost), done, info

    def _advance_pipeline(self, order: float) -> float:
        if self.lead_time <= 1:
            return float(order)
        arrival = float(self._pipeline.popleft())
        self._pipeline.append(float(order))
        return arrival

    def _lost_sales_transition(self, demand: float) -> tuple[float, float, float, float]:
        available = float(self._inventory)
        sales = min(available, demand)
        lost = max(0.0, demand - available)
        holding = max(0.0, available - demand)
        holding = min(holding, float(self.inventory_cap))
        self._inventory = holding
        return sales, lost, holding, 0.0

    def _perishable_transition(self, demand: float) -> tuple[float, float, float, float]:
        inventory = np.asarray(self._inventory, dtype=np.float64)
        remaining = float(demand)
        sales = 0.0
        for index in range(inventory.size - 1, -1, -1):
            sold = min(float(inventory[index]), remaining)
            inventory[index] -= sold
            remaining -= sold
            sales += sold
            if remaining <= 0.0:
                break
        perished = float(inventory[0])
        aged = np.zeros_like(inventory)
        aged[:-1] = inventory[1:]
        self._inventory = aged
        holding = float(np.sum(aged))
        return sales, max(0.0, remaining), holding, perished


def make_training_env(config: dict[str, Any], task: StoreTask) -> InventoryEnv:
    resample = str(config.get("training_demand_mode", "")) == "resample_each_episode"
    return InventoryEnv(
        task,
        config["environment"],
        episode_length=int(config["training"]["episode_length"]),
        demand_seed=task.training_demand_seed,
        fixed_demand=not resample,
    )


def make_evaluation_env(
    config: dict[str, Any], task: StoreTask, *, phase: str, episode: int
) -> InventoryEnv:
    seed_store_id = 0 if bool(config.get("matched_non_scale_factors", False)) else task.store_id
    demand_seed = derive_seed(
        "demand", phase, task.meta_seed, task.environment, seed_store_id, episode
    )
    return InventoryEnv(
        task,
        config["environment"],
        episode_length=int(config["evaluation"]["episode_length"]),
        demand_seed=demand_seed,
        fixed_demand=True,
    )
