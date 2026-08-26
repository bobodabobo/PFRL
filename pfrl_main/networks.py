from __future__ import annotations

import math
from copy import deepcopy
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Iterable[int]) -> None:
        super().__init__()
        dims = [int(input_dim), *[int(value) for value in hidden_dims]]
        if dims[1:] != [64, 64]:
            raise ValueError("The manuscript architecture requires two 64-unit hidden layers.")
        self.layers = nn.ModuleList([nn.Linear(dims[index], dims[index + 1]) for index in range(len(dims) - 1)])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            values = F.leaky_relu(layer(values), negative_slope=0.01)
        return values


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Iterable[int]) -> None:
        super().__init__()
        self.backbone = SharedBackbone(state_dim, hidden_dims)
        self.head = nn.Linear(64, int(action_dim))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(state))

    def correct_popart(self, old_mean: float, old_std: float, new_mean: float, new_std: float) -> None:
        with torch.no_grad():
            self.head.weight.mul_(float(old_std) / float(new_std))
            corrected = (float(old_std) * self.head.bias + float(old_mean) - float(new_mean)) / float(new_std)
            self.head.bias.copy_(corrected)


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Iterable[int]) -> None:
        super().__init__()
        self.backbone = SharedBackbone(state_dim, hidden_dims)
        self.head = nn.Linear(64, int(action_dim))

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.head(self.backbone(state))
        return F.softmax(logits, dim=-1), F.log_softmax(logits, dim=-1)


class PopArt:
    def __init__(self, beta: float, epsilon: float = 1e-8) -> None:
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.mean = 0.0
        self.second_moment = 1.0
        self.std = math.sqrt(1.0 + self.epsilon)

    def update(self, targets: torch.Tensor, networks: Iterable[QNetwork]) -> None:
        detached = targets.detach().float()
        old_mean, old_std = self.mean, self.std
        batch_mean = float(detached.mean().item())
        batch_second = float((detached.square()).mean().item())
        self.mean = (1.0 - self.beta) * self.mean + self.beta * batch_mean
        self.second_moment = (1.0 - self.beta) * self.second_moment + self.beta * batch_second
        variance = max(self.second_moment - self.mean * self.mean, 0.0)
        self.std = math.sqrt(variance + self.epsilon)
        for network in networks:
            network.correct_popart(old_mean, old_std, self.mean, self.std)

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        return (targets - self.mean) / self.std

    def denormalize(self, predictions: torch.Tensor) -> torch.Tensor:
        return predictions * self.std + self.mean


class ExactMomentPopArt:
    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self.mean = 0.0
        self.second_moment = 0.0
        self.std = math.sqrt(self.epsilon)
        self.count = 0

    def update_on_write(
        self,
        g_in: float,
        networks: Iterable[QNetwork],
        *,
        g_out: float | None,
        capacity: int,
    ) -> None:
        old_mean, old_std = self.mean, self.std
        inbound = float(g_in)
        if g_out is None:
            next_count = self.count + 1
            self.mean = self.mean + (inbound - self.mean) / next_count
            self.second_moment = self.second_moment + (inbound * inbound - self.second_moment) / next_count
            self.count = next_count
        else:
            capacity = int(capacity)
            if capacity <= 0:
                raise ValueError("Exact-moment PopArt requires a positive buffer capacity.")
            outbound = float(g_out)
            self.mean = self.mean + (inbound - outbound) / capacity
            self.second_moment = self.second_moment + (inbound * inbound - outbound * outbound) / capacity
            self.count = capacity
        variance = max(self.second_moment - self.mean * self.mean, 0.0)
        self.std = math.sqrt(variance + self.epsilon)
        for network in networks:
            network.correct_popart(old_mean, old_std, self.mean, self.std)

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        return (targets - self.mean) / self.std

    def denormalize(self, predictions: torch.Tensor) -> torch.Tensor:
        return predictions * self.std + self.mean


def initialized_network(network_class, *args, shared_seed: int, private_seed: int):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(shared_seed))
        network = network_class(*args)
        torch.manual_seed(int(private_seed))
        network.head.reset_parameters()
    return network


def clone_network(network: nn.Module) -> nn.Module:
    return deepcopy(network)
