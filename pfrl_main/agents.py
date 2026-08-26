from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .aggregation import mix_state_dicts
from .buffers import FiniteHorizonAccumulator, FiniteHorizonBuffer, ReplayBuffer, RunningStateNormalizer
from .networks import ActorNetwork, ExactMomentPopArt, PopArt, QNetwork, clone_network, initialized_network


def _tensor(values, device: torch.device, *, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(values, dtype=dtype, device=device)


def _z_batch_stats(prediction: torch.Tensor) -> dict[str, float]:
    return {
        "z_batch_mean": float(prediction.mean().item()),
        "z_batch_std": float(prediction.std(unbiased=False).item()),
    }


def _make_popart(method: dict[str, Any], training: dict[str, Any]):
    if not bool(method["popart"]):
        return None
    if method["target"] == "td":
        return PopArt(float(training["popart_beta"]))
    return ExactMomentPopArt()


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
            target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        training: dict[str, Any],
        method: dict[str, Any],
        *,
        shared_seed: int,
        private_seed: int,
        random_seed: int,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.training = training
        self.method = method
        self.device = torch.device(str(training["device"]))
        self.gamma = float(training["discount_factor"])
        self.batch_size = int(training["batch_size"])
        self.gradient_clip = float(training["gradient_clip"])
        self.tau = float(training["target_tau"])
        self.rng = np.random.default_rng(int(random_seed))
        self.normalizer = RunningStateNormalizer(state_dim)
        self.online = initialized_network(
            QNetwork,
            state_dim,
            action_dim,
            training["hidden_dims"],
            shared_seed=shared_seed,
            private_seed=private_seed,
        ).to(self.device)
        self.target = clone_network(self.online).to(self.device) if method["target"] == "td" else None
        self.optimizer = optim.Adam(self.online.parameters(), lr=float(training["dqn_learning_rate"]))
        self.loss = nn.SmoothL1Loss()
        self.popart = _make_popart(method, training)
        buffer_seed = int(random_seed) + 17
        if method["target"] == "td":
            self.buffer = ReplayBuffer(int(training["buffer_capacity"]), state_dim, buffer_seed)
            self.accumulator = None
        else:
            self.buffer = FiniteHorizonBuffer(int(training["buffer_capacity"]), state_dim, buffer_seed)
            self.accumulator = FiniteHorizonAccumulator(
                int(training["finite_horizon"]), float(training["discount_factor"])
            )
        self.epsilon_start = float(training["epsilon_start"])
        self.epsilon_end = float(training["epsilon_end"])
        total_updates = int(training["interactions"]) // int(training["update_interval"])
        self.decay_updates = max(1, int(total_updates * float(training["epsilon_decay_fraction"])))
        self.update_count = 0
        self.last_metrics: dict[str, float] = {}

    @property
    def epsilon(self) -> float:
        fraction = min(1.0, self.update_count / self.decay_updates)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def act(self, state: np.ndarray, *, evaluate: bool) -> int:
        if not evaluate and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_dim))
        normalized = self.normalizer.normalize(state)
        with torch.no_grad():
            values = self.online(_tensor(normalized[None, :], self.device))[0]
        return int(values.argmax().item())

    def observe(self, state, action, reward, next_state, done) -> None:
        if self.method["target"] == "td":
            self.buffer.push(state, action, reward, next_state, done)
            return
        written = self.buffer.push(self.accumulator.push(state, action, reward, done))
        if written is None or self.popart is None:
            return
        g_in, g_out = written
        self.popart.update_on_write(g_in, [self.online], g_out=g_out, capacity=self.buffer.capacity)

    def update_state_statistics(self, state: np.ndarray) -> None:
        self.normalizer.update(state)

    def train_one_step(self) -> dict[str, float] | None:
        if len(self.buffer) < self.batch_size:
            return None
        metrics = self._train_td() if self.method["target"] == "td" else self._train_fh()
        self.update_count += 1
        metrics["epsilon"] = self.epsilon
        self.last_metrics = metrics
        return metrics

    def _train_td(self) -> dict[str, float]:
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states_t = _tensor(self.normalizer.normalize(states), self.device)
        next_states_t = _tensor(self.normalizer.normalize(next_states), self.device)
        actions_t = _tensor(actions, self.device, dtype=torch.long)
        rewards_t = _tensor(rewards, self.device)
        dones_t = _tensor(dones, self.device)
        with torch.no_grad():
            next_values = self.target(next_states_t).max(dim=1).values
            if self.popart is not None:
                next_values = self.popart.denormalize(next_values)
            raw_target = rewards_t + self.gamma * (1.0 - dones_t) * next_values
            target = raw_target
            if self.popart is not None:
                self.popart.update(raw_target, [self.online, self.target])
                target = self.popart.normalize(raw_target)
        prediction = self.online(states_t).gather(1, actions_t[:, None]).squeeze(1)
        loss = self.loss(prediction, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip)
        self.optimizer.step()
        _soft_update(self.target, self.online, self.tau)
        return self._metrics(loss, raw_target, target, prediction)

    def _train_fh(self) -> dict[str, float]:
        states, actions, returns = self.buffer.sample(self.batch_size)
        states_t = _tensor(self.normalizer.normalize(states), self.device)
        actions_t = _tensor(actions, self.device, dtype=torch.long)
        raw_target = _tensor(returns, self.device)
        target = raw_target if self.popart is None else self.popart.normalize(raw_target)
        prediction = self.online(states_t).gather(1, actions_t[:, None]).squeeze(1)
        loss = self.loss(prediction, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip)
        self.optimizer.step()
        return self._metrics(loss, raw_target, target, prediction)

    def _metrics(
        self,
        loss: torch.Tensor,
        raw: torch.Tensor,
        normalized: torch.Tensor,
        prediction: torch.Tensor,
    ) -> dict[str, float]:
        return {
            "loss": float(loss.item()),
            "target_mean": float(raw.mean().item()),
            "target_std": float(raw.std(unbiased=False).item()),
            "normalized_target_std": float(normalized.std(unbiased=False).item()),
            **_z_batch_stats(prediction),
        }

    def shared_state(self) -> dict[str, dict[str, torch.Tensor]]:
        return {"critic": deepcopy(self.online.backbone.state_dict())}

    def load_shared_state(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        mixed = mix_state_dicts(state, self.shared_state())
        self.online.backbone.load_state_dict(mixed["critic"])
        self.optimizer = optim.Adam(self.online.parameters(), lr=float(self.training["dqn_learning_rate"]))

    def private_snapshot(self) -> dict[str, Any]:
        return {"head": deepcopy(self.online.head.state_dict())}


class SACAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        training: dict[str, Any],
        method: dict[str, Any],
        *,
        shared_seed: int,
        private_seed: int,
        random_seed: int,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.training = training
        self.method = method
        self.device = torch.device(str(training["device"]))
        self.gamma = float(training["discount_factor"])
        self.batch_size = int(training["batch_size"])
        self.gradient_clip = float(training["gradient_clip"])
        self.tau = float(training["target_tau"])
        self.rng = np.random.default_rng(int(random_seed))
        self.normalizer = RunningStateNormalizer(state_dim)
        hidden = training["hidden_dims"]
        self.actor = initialized_network(
            ActorNetwork,
            state_dim,
            action_dim,
            hidden,
            shared_seed=shared_seed + 1,
            private_seed=private_seed + 1,
        ).to(self.device)
        self.critic_1 = initialized_network(
            QNetwork,
            state_dim,
            action_dim,
            hidden,
            shared_seed=shared_seed + 2,
            private_seed=private_seed + 2,
        ).to(self.device)
        self.critic_2 = initialized_network(
            QNetwork,
            state_dim,
            action_dim,
            hidden,
            shared_seed=shared_seed + 3,
            private_seed=private_seed + 3,
        ).to(self.device)
        self.target_1 = None
        self.target_2 = None
        if method["target"] == "td":
            self.target_1 = clone_network(self.critic_1).to(self.device)
            self.target_2 = clone_network(self.critic_2).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=float(training["sac_actor_learning_rate"]))
        self.critic_optimizer_1 = optim.Adam(
            self.critic_1.parameters(), lr=float(training["sac_critic_learning_rate"])
        )
        self.critic_optimizer_2 = optim.Adam(
            self.critic_2.parameters(), lr=float(training["sac_critic_learning_rate"])
        )
        self.log_alpha = torch.tensor(
            np.log(float(training["sac_initial_temperature"])), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=float(training["sac_temperature_learning_rate"]))
        self.target_entropy = float(training["sac_target_entropy_rate"]) * np.log(self.action_dim)
        self.loss = nn.SmoothL1Loss()
        self.popart = _make_popart(method, training)
        buffer_seed = int(random_seed) + 29
        if method["target"] == "td":
            self.buffer = ReplayBuffer(int(training["buffer_capacity"]), state_dim, buffer_seed)
            self.accumulator = None
        else:
            self.buffer = FiniteHorizonBuffer(int(training["buffer_capacity"]), state_dim, buffer_seed)
            self.accumulator = FiniteHorizonAccumulator(
                int(training["finite_horizon"]), float(training["discount_factor"])
            )
        self.update_count = 0
        self.last_metrics: dict[str, float] = {}

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, state: np.ndarray, *, evaluate: bool) -> int:
        normalized = self.normalizer.normalize(state)
        with torch.no_grad():
            probabilities, _ = self.actor(_tensor(normalized[None, :], self.device))
        probs = probabilities[0].cpu().numpy()
        return int(np.argmax(probs) if evaluate else self.rng.choice(self.action_dim, p=probs))

    def observe(self, state, action, reward, next_state, done) -> None:
        if self.method["target"] == "td":
            self.buffer.push(state, action, reward, next_state, done)
            return
        written = self.buffer.push(self.accumulator.push(state, action, reward, done))
        if written is None or self.popart is None:
            return
        g_in, g_out = written
        self.popart.update_on_write(
            g_in,
            [self.critic_1, self.critic_2],
            g_out=g_out,
            capacity=self.buffer.capacity,
        )

    def update_state_statistics(self, state: np.ndarray) -> None:
        self.normalizer.update(state)

    def train_one_step(self) -> dict[str, float] | None:
        if len(self.buffer) < self.batch_size:
            return None
        metrics = self._train_td() if self.method["target"] == "td" else self._train_fh()
        self.update_count += 1
        self.last_metrics = metrics
        return metrics

    def _train_td(self) -> dict[str, float]:
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states_t = _tensor(self.normalizer.normalize(states), self.device)
        next_states_t = _tensor(self.normalizer.normalize(next_states), self.device)
        actions_t = _tensor(actions, self.device, dtype=torch.long)
        rewards_t = _tensor(rewards, self.device)
        dones_t = _tensor(dones, self.device)
        with torch.no_grad():
            z_prediction = self.critic_1(states_t).gather(1, actions_t[:, None]).squeeze(1)
            next_probs, next_log_probs = self.actor(next_states_t)
            next_q1 = self.target_1(next_states_t)
            next_q2 = self.target_2(next_states_t)
            entropy_scale = 1.0
            if self.popart is not None:
                next_q1 = self.popart.denormalize(next_q1)
                next_q2 = self.popart.denormalize(next_q2)
                entropy_scale = self.popart.std
            soft_value = (
                next_probs
                * (torch.minimum(next_q1, next_q2) - entropy_scale * self.alpha.detach() * next_log_probs)
            ).sum(dim=1)
            raw_target = rewards_t + self.gamma * (1.0 - dones_t) * soft_value
            target = raw_target
            if self.popart is not None:
                self.popart.update(raw_target, [self.critic_1, self.critic_2, self.target_1, self.target_2])
                target = self.popart.normalize(raw_target)
        loss_1 = self._critic_step(self.critic_1, self.critic_optimizer_1, states_t, actions_t, target)
        loss_2 = self._critic_step(self.critic_2, self.critic_optimizer_2, states_t, actions_t, target)
        actor_loss, entropy = self._actor_step(states_t)
        alpha_loss = self._alpha_step(entropy)
        _soft_update(self.target_1, self.critic_1, self.tau)
        _soft_update(self.target_2, self.critic_2, self.tau)
        return self._metrics(loss_1, loss_2, actor_loss, alpha_loss, entropy, raw_target, target, z_prediction)

    def _train_fh(self) -> dict[str, float]:
        states, actions, returns = self.buffer.sample(self.batch_size)
        states_t = _tensor(self.normalizer.normalize(states), self.device)
        actions_t = _tensor(actions, self.device, dtype=torch.long)
        raw_target = _tensor(returns, self.device)
        target = raw_target if self.popart is None else self.popart.normalize(raw_target)
        with torch.no_grad():
            z_prediction = self.critic_1(states_t).gather(1, actions_t[:, None]).squeeze(1)
        loss_1 = self._critic_step(self.critic_1, self.critic_optimizer_1, states_t, actions_t, target)
        loss_2 = self._critic_step(self.critic_2, self.critic_optimizer_2, states_t, actions_t, target)
        actor_loss, entropy = self._actor_step(states_t)
        alpha_loss = self._alpha_step(entropy)
        return self._metrics(loss_1, loss_2, actor_loss, alpha_loss, entropy, raw_target, target, z_prediction)

    def _critic_step(self, network, optimizer, states, actions, targets) -> torch.Tensor:
        prediction = network(states).gather(1, actions[:, None]).squeeze(1)
        loss = self.loss(prediction, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), self.gradient_clip)
        optimizer.step()
        return loss

    def _actor_step(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities, log_probabilities = self.actor(states)
        with torch.no_grad():
            q_values = torch.minimum(self.critic_1(states), self.critic_2(states))
        actor_loss = (probabilities * (self.alpha.detach() * log_probabilities - q_values)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip)
        self.actor_optimizer.step()
        entropy = -(probabilities.detach() * log_probabilities.detach()).sum(dim=1).mean()
        return actor_loss, entropy

    def _alpha_step(self, entropy: torch.Tensor) -> torch.Tensor:
        alpha_loss = self.alpha * (entropy - self.target_entropy)
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        return alpha_loss

    def _metrics(
        self,
        loss1,
        loss2,
        actor_loss,
        alpha_loss,
        entropy,
        raw,
        normalized,
        prediction: torch.Tensor,
    ) -> dict[str, float]:
        return {
            "critic_loss_1": float(loss1.item()),
            "critic_loss_2": float(loss2.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.detach().item()),
            "entropy": float(entropy.item()),
            "target_mean": float(raw.mean().item()),
            "target_std": float(raw.std(unbiased=False).item()),
            "normalized_target_std": float(normalized.std(unbiased=False).item()),
            **_z_batch_stats(prediction),
        }

    def shared_state(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "actor": deepcopy(self.actor.backbone.state_dict()),
            "critic_1": deepcopy(self.critic_1.backbone.state_dict()),
            "critic_2": deepcopy(self.critic_2.backbone.state_dict()),
        }

    def load_shared_state(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        mixed = mix_state_dicts(state, self.shared_state())
        self.actor.backbone.load_state_dict(mixed["actor"])
        self.critic_1.backbone.load_state_dict(mixed["critic_1"])
        self.critic_2.backbone.load_state_dict(mixed["critic_2"])
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=float(self.training["sac_actor_learning_rate"])
        )
        self.critic_optimizer_1 = optim.Adam(
            self.critic_1.parameters(), lr=float(self.training["sac_critic_learning_rate"])
        )
        self.critic_optimizer_2 = optim.Adam(
            self.critic_2.parameters(), lr=float(self.training["sac_critic_learning_rate"])
        )

    def private_snapshot(self) -> dict[str, Any]:
        return {
            "heads": {
                "actor": deepcopy(self.actor.head.state_dict()),
                "critic_1": deepcopy(self.critic_1.head.state_dict()),
                "critic_2": deepcopy(self.critic_2.head.state_dict()),
            }
        }


def make_agent(
    algorithm: str,
    state_dim: int,
    action_dim: int,
    training: dict[str, Any],
    method: dict[str, Any],
    *,
    shared_seed: int,
    private_seed: int,
    random_seed: int,
):
    agent_class = DQNAgent if algorithm == "dqn" else SACAgent
    return agent_class(
        state_dim,
        action_dim,
        training,
        method,
        shared_seed=shared_seed,
        private_seed=private_seed,
        random_seed=random_seed,
    )
