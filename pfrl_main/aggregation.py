from __future__ import annotations

from typing import Any

import torch


def uniform_average(states: list[dict[str, Any]]) -> dict[str, Any]:
    if not states:
        raise ValueError("At least one client state is required.")
    result: dict[str, Any] = {}
    for key, first in states[0].items():
        values = [state[key] for state in states]
        if isinstance(first, dict):
            result[key] = uniform_average(values)
        else:
            tensors = [value.detach().clone() for value in values]
            result[key] = torch.stack(tensors).mean(dim=0) if tensors[0].is_floating_point() else tensors[0]
    return result


def mix_state_dicts(
    remote: dict[str, Any],
    local: dict[str, Any],
    *,
    remote_weight: float = 0.5,
) -> dict[str, Any]:
    if set(remote) != set(local):
        raise ValueError("Remote and local state dictionaries must share the same keys.")
    local_weight = 1.0 - float(remote_weight)
    result: dict[str, Any] = {}
    for key, remote_value in remote.items():
        local_value = local[key]
        if isinstance(remote_value, dict):
            if not isinstance(local_value, dict):
                raise TypeError(f"Mismatched nested types for key '{key}'.")
            result[key] = mix_state_dicts(
                remote_value, local_value, remote_weight=remote_weight
            )
            continue
        if not isinstance(remote_value, torch.Tensor) or not isinstance(local_value, torch.Tensor):
            raise TypeError(f"Expected torch tensors for key '{key}'.")
        if remote_value.is_floating_point() and local_value.is_floating_point():
            result[key] = (
                float(remote_weight) * remote_value.detach()
                + local_weight * local_value.detach()
            ).clone()
        else:
            result[key] = remote_value.detach().clone()
    return result
