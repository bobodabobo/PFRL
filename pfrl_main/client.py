from __future__ import annotations

from typing import Any

from .agents import make_agent
from .envs import StoreTask, make_training_env
from .evaluation import evaluate_policy
from .seeds import derive_seed


class Client:
    def __init__(self, config: dict[str, Any], task: StoreTask, algorithm: str, method: dict[str, Any]) -> None:
        self.config = config
        self.task = task
        self.algorithm = algorithm
        self.method = method
        self.env = make_training_env(config, task)
        self.state, _ = self.env.reset()
        seed_store_id = 0 if bool(config.get("matched_non_scale_factors", False)) else task.store_id
        shared_seed = derive_seed("network", "shared", task.meta_seed, task.environment, algorithm)
        private_seed = derive_seed(
            "network", "private", task.meta_seed, task.environment, algorithm, seed_store_id
        )
        random_seed = derive_seed("learner", task.meta_seed, task.environment, algorithm, seed_store_id)
        self.agent = make_agent(
            algorithm,
            self.env.observation_dim,
            self.env.action_dim,
            config["training"],
            method,
            shared_seed=shared_seed,
            private_seed=private_seed,
            random_seed=random_seed,
        )
        self.interactions = 0

    def interact(self) -> dict[str, float] | None:
        self.agent.update_state_statistics(self.state)
        action = self.agent.act(self.state, evaluate=False)
        next_state, reward, done, _ = self.env.step(action)
        self.agent.observe(self.state, action, reward, next_state, done)
        self.interactions += 1
        if done:
            self.state, _ = self.env.reset()
        else:
            self.state = next_state
        if self.interactions % int(self.config["training"]["update_interval"]) == 0:
            return self.agent.train_one_step()
        return None

    def evaluate(self, phase: str) -> dict[str, float]:
        return evaluate_policy(
            self.config,
            self.task,
            phase=phase,
            policy=lambda state, _env: self.agent.act(state, evaluate=True),
        )

