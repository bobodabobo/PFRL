from __future__ import annotations

from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]


def resolve_code_output_path(path: str | Path, *, label: str) -> Path:
    raw_path = Path(path).expanduser()
    code_root = CODE_ROOT.resolve()
    results_root = code_root / "results"
    candidate = (
        raw_path.resolve()
        if raw_path.is_absolute()
        else (code_root / raw_path).resolve()
    )
    try:
        candidate.relative_to(results_root)
    except ValueError as error:
        raise ValueError(
            f"{label} must be located inside the code results directory: {results_root}"
        ) from error
    if candidate == results_root:
        raise ValueError(
            f"{label} must be a child of the code results directory: {results_root}"
        )
    return candidate
