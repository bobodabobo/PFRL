from __future__ import annotations

import math
from typing import Any

import torch


def torch_state_norm(state: Any) -> float:
    if isinstance(state, dict):
        return math.sqrt(sum(torch_state_norm(value) ** 2 for value in state.values()))
    tensor = state.detach().float().reshape(-1).cpu()
    return float(torch.linalg.vector_norm(tensor).item())


def torch_state_norm_diff(left: Any, right: Any) -> float:
    if isinstance(left, dict):
        if set(left) != set(right):
            raise ValueError("Nested state dictionaries must share the same keys.")
        return math.sqrt(
            sum(torch_state_norm_diff(left[key], right[key]) ** 2 for key in left)
        )
    diff = left.detach().float().cpu() - right.detach().float().cpu()
    return float(torch.linalg.vector_norm(diff.reshape(-1)).item())


def relative_l2(left: Any, right: Any, *, epsilon: float = 1e-12) -> float:
    return torch_state_norm_diff(left, right) / (torch_state_norm(right) + float(epsilon))


def private_head_state(agent: Any) -> dict[str, Any]:
    snapshot = agent.private_snapshot()
    if "head" in snapshot:
        return {"head": snapshot["head"]}
    if "heads" in snapshot:
        return {"heads": snapshot["heads"]}
    raise KeyError("private_snapshot() must expose a head or heads entry.")
