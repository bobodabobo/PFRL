from __future__ import annotations

import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from .aggregation import uniform_average
from .benchmark import evaluate_cbs, tune_cbs
from .client import Client
from .config import load_config
from .envs import StoreTask, build_store_tasks
from .evaluation import METRIC_FIELDS, metric_row
from .io_utils import read_csv, read_json, write_csv, write_json
from .parameter_distance import private_head_state, relative_l2
from .paths import resolve_code_output_path


POLICY_FIELDS = [
    "meta_seed",
    "environment",
    "store_id",
    "scale_group",
    "scale_lambda",
    "base_stock_level",
    "order_cap",
    "search_normalized_cost",
]

TRAIN_FIELDS = [
    "meta_seed",
    "environment",
    "algorithm",
    "method",
    "step",
    "store_id",
    "scale_group",
    "loss",
    "critic_loss_1",
    "critic_loss_2",
    "actor_loss",
    "alpha_loss",
    "alpha",
    "entropy",
    "epsilon",
    "target_mean",
    "target_std",
    "normalized_target_std",
    "z_batch_mean",
    "z_batch_std",
]

Z_BATCH_FIELDS = [
    "meta_seed",
    "environment",
    "algorithm",
    "method",
    "step",
    "store_id",
    "scale_group",
    "scale_lambda",
    "z_batch_mean",
    "z_batch_std",
]

PARAMETER_DISTANCE_FIELDS = [
    "meta_seed",
    "environment",
    "algorithm",
    "method",
    "step",
    "shared_rel_l2",
    "private_rel_l2",
]

DEFAULT_WORKERS = 18
DEFAULT_JOB_THREADS = 1


def build_jobs(config: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    lead_times = config.get("lead_times")
    shelf_lives = config.get("shelf_lives")
    horizons = config.get("horizons")
    if lead_times is not None and shelf_lives is not None:
        raise ValueError("Configuration cannot set both lead_times and shelf_lives.")
    for seed in config["meta_seeds"]:
        for environment in config["environments"]:
            if bool(config.get("include_benchmark", True)):
                jobs.append(
                    {
                        "kind": "benchmark",
                        "meta_seed": int(seed),
                        "environment": environment,
                        "job_id": f"benchmark__{seed:02d}__{environment}",
                    }
                )
            for algorithm in config["algorithms"]:
                for method in config["methods"]:
                    if lead_times is None and shelf_lives is None:
                        jobs.append(
                            {
                                "kind": "rl",
                                "meta_seed": int(seed),
                                "environment": environment,
                                "algorithm": algorithm,
                                "method": method,
                                "job_id": (
                                    f"rl__{seed:02d}__{environment}__{algorithm}__{method['name']}"
                                ),
                            }
                        )
                        continue
                    factor_values = lead_times if lead_times is not None else shelf_lives
                    factor_name = "lead_time" if lead_times is not None else "shelf_life"
                    factor_tag = "L" if lead_times is not None else "M"
                    fixed_lead_time = int(config["environment"]["lead_time"])
                    for factor_value in factor_values:
                        factor_value = int(factor_value)
                        if method["target"] == "finite_horizon":
                            if horizons is None:
                                raise ValueError(
                                    "Finite-horizon methods require horizons in the configuration."
                                )
                            for horizon in horizons:
                                job = {
                                    "kind": "rl",
                                    "meta_seed": int(seed),
                                    "environment": environment,
                                    "algorithm": algorithm,
                                    "method": method,
                                    factor_name: factor_value,
                                    "horizon": int(horizon),
                                    "job_id": (
                                        f"rl__{seed:02d}__{environment}__{algorithm}__"
                                        f"{method['name']}__{factor_tag}{factor_value}_H{int(horizon)}"
                                    ),
                                }
                                if factor_name == "shelf_life":
                                    job["lead_time"] = fixed_lead_time
                                jobs.append(job)
                        else:
                            job = {
                                "kind": "rl",
                                "meta_seed": int(seed),
                                "environment": environment,
                                "algorithm": algorithm,
                                "method": method,
                                factor_name: factor_value,
                                "horizon": None,
                                "job_id": (
                                    f"rl__{seed:02d}__{environment}__{algorithm}__"
                                    f"{method['name']}__{factor_tag}{factor_value}"
                                ),
                            }
                            if factor_name == "shelf_life":
                                job["lead_time"] = fixed_lead_time
                            jobs.append(job)
    return jobs


def _job_runtime_config(config: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    runtime = deepcopy(config)
    if "lead_time" in job or "shelf_life" in job:
        runtime["environment"] = deepcopy(config["environment"])
        if "lead_time" in job:
            runtime["environment"]["lead_time"] = int(job["lead_time"])
        if "shelf_life" in job:
            runtime["environment"]["shelf_life"] = int(job["shelf_life"])
    if job.get("horizon") is not None:
        runtime["training"] = deepcopy(config["training"])
        runtime["training"]["finite_horizon"] = int(job["horizon"])
    return runtime


def run_experiment(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    workers: int = DEFAULT_WORKERS,
    job_threads: int = DEFAULT_JOB_THREADS,
    resume: bool = False,
    overwrite: bool = False,
) -> Path:
    output_dir = resolve_code_output_path(output_dir, label="Experiment output directory")
    config = load_config(config_path)
    protected = {Path(output_dir.anchor), Path.home().resolve(), Path.cwd().resolve(), Path(__file__).resolve().parents[1]}
    if output_dir in protected:
        raise ValueError(f"Refusing to use a protected directory as experiment output: {output_dir}")
    existing_config = output_dir / "metadata" / "resolved_config.json"
    if (
        resume
        and existing_config.exists()
        and read_json(existing_config) != config
    ):
        raise ValueError("Cannot resume because the resolved configuration differs from the existing run.")
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Use --resume or --overwrite.")
    (output_dir / "metadata" / "completed").mkdir(parents=True, exist_ok=True)
    (output_dir / "jobs").mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metadata" / "resolved_config.json", deepcopy(config))
    jobs = build_jobs(config)
    write_json(output_dir / "metadata" / "job_manifest.json", jobs)
    _write_store_metadata(config, output_dir)
    pending = [job for job in jobs if not _job_complete(output_dir, job)]
    if workers <= 1:
        for job in pending:
            _run_job(config, job, output_dir, job_threads)
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            futures = [executor.submit(_run_job, config, job, output_dir, job_threads) for job in pending]
            for future in as_completed(futures):
                future.result()
    _merge_outputs(output_dir, jobs)
    return output_dir


def _job_complete(output_dir: Path, job: dict[str, Any]) -> bool:
    marker = output_dir / "metadata" / "completed" / f"{job['job_id']}.json"
    job_dir = output_dir / "jobs" / job["job_id"]
    if job["kind"] == "benchmark":
        required = ["benchmark_metrics.csv", "benchmark_policies.csv"]
    else:
        required = [
            "learning_curves.csv",
            "test_metrics.csv",
            "train_metrics.csv",
        ]
        config_path = output_dir / "metadata" / "resolved_config.json"
        if config_path.exists():
            resolved = read_json(config_path)
            if int(resolved.get("parameter_distance_interval", 0)) > 0:
                required.append("parameter_distances.csv")
            if int(resolved.get("z_batch_interval", 0)) > 0:
                required.append("z_batch_metrics.csv")
    return marker.exists() and all((job_dir / filename).exists() for filename in required)


def _run_job(config: dict[str, Any], job: dict[str, Any], output_dir: Path, job_threads: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(job_threads))
    torch.set_num_threads(max(1, int(job_threads)))
    job_dir = output_dir / "jobs" / job["job_id"]
    if job_dir.exists():
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True)
    runtime = _job_runtime_config(config, job)
    tasks = build_store_tasks(runtime, job["environment"], int(job["meta_seed"]))
    if job["kind"] == "benchmark":
        _run_benchmark_job(runtime, tasks, job_dir)
    else:
        _run_rl_job(runtime, tasks, job, job_dir)
    write_json(
        output_dir / "metadata" / "completed" / f"{job['job_id']}.json",
        {"job_id": job["job_id"], "complete": True},
    )


def _run_benchmark_job(config: dict[str, Any], tasks: list[StoreTask], job_dir: Path) -> None:
    metric_rows = []
    policy_rows = []
    for task in tasks:
        policy = tune_cbs(config, task)
        policy_rows.append(
            {
                "meta_seed": task.meta_seed,
                "environment": task.environment,
                "store_id": task.store_id,
                "scale_group": task.scale_group,
                "scale_lambda": task.scale_lambda,
                **policy,
            }
        )
        for phase in ("validation", "test"):
            summary = evaluate_cbs(config, task, policy, phase)
            metric_rows.append(
                metric_row(task, summary, phase=phase, algorithm="operational", method="cbs", step=0)
            )
    write_csv(job_dir / "benchmark_metrics.csv", metric_rows, METRIC_FIELDS)
    write_csv(job_dir / "benchmark_policies.csv", policy_rows, POLICY_FIELDS)


def _run_rl_job(config: dict[str, Any], tasks: list[StoreTask], job: dict[str, Any], job_dir: Path) -> None:
    algorithm = str(job["algorithm"])
    method = job["method"]
    lead_time = job.get("lead_time")
    shelf_life = job.get("shelf_life")
    horizon = job.get("horizon")
    clients = [Client(config, task, algorithm, method) for task in tasks]
    curves = _evaluation_rows(
        clients,
        algorithm,
        method["name"],
        "validation",
        0,
        lead_time=lead_time,
        shelf_life=shelf_life,
        horizon=horizon,
    )
    training_rows: list[dict[str, Any]] = []
    distance_rows: list[dict[str, Any]] = []
    z_batch_rows: list[dict[str, Any]] = []
    interactions = int(config["training"]["interactions"])
    aggregation_interval = int(config["training"]["aggregation_interval"])
    validation_interval = int(config["training"]["validation_interval"])
    distance_interval = int(config.get("parameter_distance_interval", 0))
    z_batch_interval = int(config.get("z_batch_interval", 0))
    for step in range(interactions):
        if bool(method["federated"]) and step % aggregation_interval == 0:
            shared = uniform_average([client.agent.shared_state() for client in clients])
            for client in clients:
                client.agent.load_shared_state(shared)
        for client in clients:
            client.interact()
        completed = step + 1
        if distance_interval > 0 and completed % distance_interval == 0:
            distance_rows.append(
                _parameter_distance_row(clients, algorithm, method["name"], completed)
            )
        if z_batch_interval > 0 and completed % z_batch_interval == 0:
            z_batch_rows.extend(
                _z_batch_rows(clients, algorithm, method["name"], completed)
            )
        if completed % validation_interval == 0:
            curves.extend(
                _evaluation_rows(
                    clients,
                    algorithm,
                    method["name"],
                    "validation",
                    completed,
                    lead_time=lead_time,
                    shelf_life=shelf_life,
                    horizon=horizon,
                )
            )
            training_rows.extend(_training_rows(clients, algorithm, method["name"], completed))
    tests = _evaluation_rows(
        clients,
        algorithm,
        method["name"],
        "test",
        interactions,
        lead_time=lead_time,
        shelf_life=shelf_life,
        horizon=horizon,
    )
    write_csv(job_dir / "learning_curves.csv", curves, METRIC_FIELDS)
    write_csv(job_dir / "test_metrics.csv", tests, METRIC_FIELDS)
    write_csv(job_dir / "train_metrics.csv", training_rows, TRAIN_FIELDS)
    if distance_interval > 0:
        write_csv(job_dir / "parameter_distances.csv", distance_rows, PARAMETER_DISTANCE_FIELDS)
    if z_batch_interval > 0:
        write_csv(job_dir / "z_batch_metrics.csv", z_batch_rows, Z_BATCH_FIELDS)


def _z_batch_rows(
    clients: list[Client], algorithm: str, method: str, step: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for client in clients:
        metrics = client.agent.last_metrics
        if "z_batch_mean" not in metrics or "z_batch_std" not in metrics:
            continue
        rows.append(
            {
                "meta_seed": client.task.meta_seed,
                "environment": client.task.environment,
                "algorithm": algorithm,
                "method": method,
                "step": step,
                "store_id": client.task.store_id,
                "scale_group": client.task.scale_group,
                "scale_lambda": client.task.scale_lambda,
                "z_batch_mean": metrics["z_batch_mean"],
                "z_batch_std": metrics["z_batch_std"],
            }
        )
    return rows


def _parameter_distance_row(
    clients: list[Client], algorithm: str, method: str, step: int
) -> dict[str, Any]:
    by_lambda = {float(client.task.scale_lambda): client for client in clients}
    if 1.0 not in by_lambda or 100.0 not in by_lambda:
        raise ValueError("Parameter-distance logging requires stores with lambda 1 and 100.")
    low = by_lambda[1.0]
    high = by_lambda[100.0]
    return {
        "meta_seed": low.task.meta_seed,
        "environment": low.task.environment,
        "algorithm": algorithm,
        "method": method,
        "step": step,
        "shared_rel_l2": relative_l2(
            high.agent.shared_state(),
            low.agent.shared_state(),
        ),
        "private_rel_l2": relative_l2(
            private_head_state(high.agent), private_head_state(low.agent)
        ),
    }


def _evaluation_rows(
    clients: list[Client],
    algorithm: str,
    method: str,
    phase: str,
    step: int,
    *,
    lead_time: int | None = None,
    shelf_life: int | None = None,
    horizon: int | None = None,
):
    return [
        metric_row(
            client.task,
            client.evaluate(phase),
            phase=phase,
            algorithm=algorithm,
            method=method,
            step=step,
            lead_time=lead_time,
            shelf_life=shelf_life,
            horizon=horizon,
        )
        for client in clients
    ]


def _training_rows(clients: list[Client], algorithm: str, method: str, step: int) -> list[dict[str, Any]]:
    rows = []
    for client in clients:
        rows.append(
            {
                "meta_seed": client.task.meta_seed,
                "environment": client.task.environment,
                "algorithm": algorithm,
                "method": method,
                "step": step,
                "store_id": client.task.store_id,
                "scale_group": client.task.scale_group,
                **client.agent.last_metrics,
            }
        )
    return rows


def _write_store_metadata(config: dict[str, Any], output_dir: Path) -> None:
    rows = []
    for seed in config["meta_seeds"]:
        for environment in config["environments"]:
            rows.extend(task.to_dict() for task in build_store_tasks(config, environment, int(seed)))
    write_csv(output_dir / "metadata" / "store_configs.csv", rows)


def _merge_outputs(output_dir: Path, jobs: list[dict[str, Any]]) -> None:
    targets = {
        "benchmark_metrics.csv": METRIC_FIELDS,
        "benchmark_policies.csv": POLICY_FIELDS,
        "learning_curves.csv": METRIC_FIELDS,
        "test_metrics.csv": METRIC_FIELDS,
        "train_metrics.csv": TRAIN_FIELDS,
        "parameter_distances.csv": PARAMETER_DISTANCE_FIELDS,
        "z_batch_metrics.csv": Z_BATCH_FIELDS,
    }
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    for filename, fields in targets.items():
        rows = []
        for job in sorted(jobs, key=lambda item: item["job_id"]):
            rows.extend(read_csv(output_dir / "jobs" / job["job_id"] / filename))
        sort_keys = [
            "meta_seed",
            "environment",
            "algorithm",
            "method",
            "lead_time",
            "shelf_life",
            "horizon",
            "step",
            "store_id",
        ]
        rows.sort(key=lambda row: tuple(str(row.get(key, "")) for key in sort_keys))
        write_csv(metrics_dir / filename, rows, fields)
