from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from .io_utils import read_csv, read_json, write_csv
from .paths import resolve_code_output_path


METHOD_LABELS = {
    "td": "TD",
    "td_pa": "TD-PA",
    "td_fed": "TD-Fed",
    "td_fed_pa": "TD-Fed-PA",
    "fh": "FH",
    "fh_pa": "FH-PA",
    "fh_fed": "FH-Fed",
    "fh_fed_pa": "FH-Fed-PA",
    "cbs": "CBS",
}
METHOD_COLORS = {
    "td": "#2E5AA8",
    "td_fed": "#2E5AA8",
    "td_pa": "#2A8A82",
    "td_fed_pa": "#2A8A82",
    "fh": "#6A51A3",
    "fh_fed": "#6A51A3",
    "fh_pa": "#B8367E",
    "fh_fed_pa": "#B8367E",
}
METHOD_LINESTYLES = {
    "td": "--",
    "td_fed": "-",
    "td_pa": "--",
    "td_fed_pa": "-",
    "fh": "--",
    "fh_fed": "-",
    "fh_pa": "--",
    "fh_fed_pa": "-",
}
ENV_LABELS = {"lost_sales": "Lost-sales", "perishable": "Perishable"}
OVERALL_GROUP = "overall"
GROUP_LABELS = {"high": "High", "medium": "Medium", "low": "Low", OVERALL_GROUP: "Overall"}
GROUP_COLORS = {
    "high": "#2E5AA8",
    "medium": "#C65F10",
    "low": "#2A8A82",
    OVERALL_GROUP: "#4D4D4D",
}
ERROR_COLOR = "#2459A6"
FEDERATION_GAIN_YMAX = 25.0
FEDERATION_GAIN_YMIN = -125.0
_MANUSCRIPT_FIGURE_3_EXTRA_HEIGHT_PT = 30.0
_TEX_POINTS_PER_INCH = 72.27
_MANUSCRIPT_TEXTWIDTH_PT = 522.0
_MANUSCRIPT_TEXTHEIGHT_PT = 682.0
_MANUSCRIPT_FIGURE_HEIGHT_PT = 0.35 * _MANUSCRIPT_TEXTHEIGHT_PT
MANUSCRIPT_PANEL_FIGSIZE = (
    _MANUSCRIPT_TEXTWIDTH_PT / _TEX_POINTS_PER_INCH,
    _MANUSCRIPT_FIGURE_HEIGHT_PT / _TEX_POINTS_PER_INCH,
)
MANUSCRIPT_FIGURE_2_FIGSIZE = (
    MANUSCRIPT_PANEL_FIGSIZE[0],
    MANUSCRIPT_PANEL_FIGSIZE[1] * 1.5,
)
MANUSCRIPT_FIGURE_3_FIGSIZE = (
    MANUSCRIPT_PANEL_FIGSIZE[0],
    MANUSCRIPT_FIGURE_2_FIGSIZE[1] * 0.8
    + _MANUSCRIPT_FIGURE_3_EXTRA_HEIGHT_PT / _TEX_POINTS_PER_INCH,
)
NORMALIZATION_LAG_APPENDIX_FIGSIZE = (
    _MANUSCRIPT_TEXTWIDTH_PT / _TEX_POINTS_PER_INCH,
    0.895 * _MANUSCRIPT_TEXTHEIGHT_PT / _TEX_POINTS_PER_INCH,
)
FEDERATION_PAIRS = {
    "td_fed": "td",
    "td_fed_pa": "td_pa",
    "fh_fed": "fh",
    "fh_fed_pa": "fh_pa",
}
PAIR_KEY_FIELDS = ("meta_seed", "environment", "algorithm", "phase", "step", "store_id")
PAIR_METADATA_FIELDS = ("scale_group", "scale_lambda")
BENCHMARK_SUMMARY_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "normalized_cost_mean",
    "normalized_cost_ci95",
    "service_level_mean",
    "service_level_ci95",
    "store_federation_gain_mean",
    "store_federation_gain_ci95",
    "aggregate_cost_reduction_mean",
    "aggregate_cost_reduction_ci95",
    "federation_gain_disparity_mean",
    "federation_gain_disparity_ci95",
    "n_meta_seeds",
]
STORE_FEDERATION_GAIN_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "scale_group",
    "store_federation_gain_mean",
    "store_federation_gain_ci95",
    "n_meta_seeds",
]
AGGREGATE_COST_REDUCTION_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "scale_group",
    "local_normalized_cost_mean",
    "federated_normalized_cost_mean",
    "aggregate_cost_reduction_mean",
    "aggregate_cost_reduction_ci95",
    "n_meta_seeds",
]
FEDERATION_GAIN_DISPARITY_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "federation_gain_disparity_mean",
    "federation_gain_disparity_ci95",
    "n_meta_seeds",
]
SCALE_GROUPS_FOR_DISPARITY = ("high", "medium", "low")


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def mean_ci95(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return math.nan, math.nan
    mean = float(array.mean())
    if array.size == 1:
        return mean, 0.0
    return mean, 1.96 * float(array.std(ddof=1)) / math.sqrt(array.size)


def ratio_of_means_ci95(
    numerators: Iterable[float], denominators: Iterable[float]
) -> tuple[float, float]:
    numerator = np.asarray(list(numerators), dtype=float)
    denominator = np.asarray(list(denominators), dtype=float)
    if numerator.size == 0 or denominator.size == 0 or numerator.size != denominator.size:
        raise ValueError("Paired numerator and denominator values are required.")
    denominator_mean = float(denominator.mean())
    if denominator_mean <= 0.0:
        raise ValueError("The mean denominator must be positive.")
    numerator_mean = float(numerator.mean())
    ratio = 100.0 * numerator_mean / denominator_mean
    if numerator.size == 1:
        return ratio, 0.0
    covariance = np.cov(np.column_stack((numerator, denominator)), rowvar=False, ddof=1)
    gradient = np.asarray(
        (100.0 / denominator_mean, -100.0 * numerator_mean / denominator_mean**2),
        dtype=float,
    )
    variance = float(gradient @ (covariance / numerator.size) @ gradient)
    return ratio, 1.96 * math.sqrt(max(variance, 0.0))


def _expand_small_positive_reductions(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    scale = abs(FEDERATION_GAIN_YMIN) / FEDERATION_GAIN_YMAX
    return np.where(array <= 0.0, array, array * scale)


def _collapse_small_positive_reductions(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    scale = abs(FEDERATION_GAIN_YMIN) / FEDERATION_GAIN_YMAX
    return np.where(array <= 0.0, array, array / scale)


ALGORITHM_COLORS = {
    "dqn": METHOD_COLORS["td_pa"],
    "sac": METHOD_COLORS["fh"],
}
PANEL_TITLE_FONTSIZE = 8.0
AXIS_LABEL_FONTSIZE = 7.5
TICK_LABEL_FONTSIZE = 7.0
LEGEND_FONTSIZE = 6.5
DATA_LINEWIDTH = 1.0
CURVE_LINE_ALPHA = 0.9
REFERENCE_LINEWIDTH = 0.7
GRID_LINEWIDTH = 0.4
BAR_EDGE_LINEWIDTH = 0.6
ERROR_LINEWIDTH = 0.7
ERROR_CAPSIZE = 1.5


def _plot_curve(
    axis: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    color: str,
    linestyle: str,
    label: str,
) -> None:
    axis.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=DATA_LINEWIDTH,
        alpha=CURVE_LINE_ALPHA,
        solid_capstyle="round",
        dash_capstyle="round",
        label=label,
    )


TD_DISTANCE_METHODS = ["td", "td_fed", "td_pa", "td_fed_pa"]
FH_DISTANCE_METHODS = ["fh", "fh_fed", "fh_pa", "fh_fed_pa"]
PARAMETER_DISTANCE_SUMMARY_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "step",
    "parameter_kind",
    "rel_l2_mean",
    "rel_l2_ci95",
    "n_meta_seeds",
]
HORIZON_SENSITIVITY_SUMMARY_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "lead_time",
    "horizon",
    "normalized_cost_mean",
    "normalized_cost_ci95",
    "n_meta_seeds",
]
SHELF_LIFE_SENSITIVITY_SUMMARY_FIELDS = [
    "environment",
    "algorithm",
    "method",
    "shelf_life",
    "horizon",
    "normalized_cost_mean",
    "normalized_cost_ci95",
    "n_meta_seeds",
]


def analyze_run(run_dir: str | Path) -> Path:
    run_dir = resolve_code_output_path(run_dir, label="Analysis run directory")
    config = read_json(run_dir / "metadata" / "resolved_config.json")
    if str(config.get("experiment_name")) == "scale_heterogeneity":
        return _analyze_scale_heterogeneity(run_dir, config)
    if str(config.get("experiment_name")) == "horizon_sensitivity":
        return _analyze_horizon_sensitivity(run_dir, config)
    if str(config.get("experiment_name")) == "shelf_life_sensitivity":
        return _analyze_shelf_life_sensitivity(run_dir, config)
    if str(config.get("experiment_name")) == "normalization_lag":
        return _analyze_normalization_lag(run_dir, config)
    methods, groups = _configured_methods_and_groups(run_dir)
    benchmark = read_csv(run_dir / "metrics" / "benchmark_metrics.csv")
    tests = read_csv(run_dir / "metrics" / "test_metrics.csv")
    curves = read_csv(run_dir / "metrics" / "learning_curves.csv")
    if not benchmark or not tests or not curves:
        raise FileNotFoundError("Run metrics are incomplete; benchmark, test, and learning-curve rows are required.")
    analysis_dir = run_dir / "analysis"
    figures_dir = analysis_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    federation_rows = _with_federation_gain(tests)
    benchmark_rows = _benchmark_summaries(benchmark, tests, federation_rows)
    write_csv(
        analysis_dir / "benchmark_summary.csv",
        benchmark_rows,
        BENCHMARK_SUMMARY_FIELDS,
    )
    for environment in ("lost_sales", "perishable"):
        selected = [row for row in benchmark_rows if row["environment"] == environment]
        write_csv(
            analysis_dir / f"benchmark_{environment}.csv",
            selected,
            BENCHMARK_SUMMARY_FIELDS,
        )
        _write_latex_table(analysis_dir / f"benchmark_{environment}.tex", environment, selected, methods)

    store_gain_rows = _store_federation_gain_by_group(federation_rows)
    write_csv(
        analysis_dir / "federation_gain_by_group.csv",
        store_gain_rows,
        STORE_FEDERATION_GAIN_FIELDS,
    )
    cost_reduction_rows = _aggregate_cost_reduction_by_group(federation_rows)
    write_csv(
        analysis_dir / "aggregate_cost_reduction_by_group.csv",
        cost_reduction_rows,
        AGGREGATE_COST_REDUCTION_FIELDS,
    )
    disparity_rows = _federation_gain_disparity_summaries(federation_rows)
    write_csv(
        analysis_dir / "federation_gain_disparity.csv",
        disparity_rows,
        FEDERATION_GAIN_DISPARITY_FIELDS,
    )
    curve_summary, cbs_summary = _learning_summaries(curves, benchmark)
    write_csv(analysis_dir / "learning_curve_summary.csv", curve_summary)
    write_csv(analysis_dir / "cbs_validation_reference.csv", cbs_summary)
    federated_methods = [method for method in methods if method in FEDERATION_PAIRS]
    _plot_federation_gain(
        cost_reduction_rows, figures_dir, federated_methods, groups
    )
    _plot_learning(curve_summary, cbs_summary, figures_dir, methods)
    return analysis_dir


def _analyze_scale_heterogeneity(run_dir: Path, config: dict[str, Any]) -> Path:
    distances = read_csv(run_dir / "metrics" / "parameter_distances.csv")
    if not distances:
        raise FileNotFoundError("Scale-heterogeneity analysis requires parameter_distances.csv.")
    methods = [str(method["name"]) for method in config["methods"]]
    analysis_dir = run_dir / "analysis"
    figures_dir = analysis_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = _parameter_distance_summaries(distances)
    write_csv(analysis_dir / "parameter_distance_summary.csv", summary, PARAMETER_DISTANCE_SUMMARY_FIELDS)
    _plot_parameter_distances(
        summary,
        figures_dir / "Figure_4_td_parameter_distance",
        [method for method in TD_DISTANCE_METHODS if method in methods],
    )
    _plot_parameter_distances(
        summary,
        figures_dir / "Figure_5_fh_parameter_distance",
        [method for method in FH_DISTANCE_METHODS if method in methods],
    )
    return analysis_dir


NORMALIZATION_LAG_CURVE_COLORS = {
    ("td_fed_pa", 1.0): METHOD_COLORS["td"],
    ("td_fed_pa", 100.0): METHOD_COLORS["td_pa"],
    ("fh_fed_pa", 1.0): METHOD_COLORS["fh"],
    ("fh_fed_pa", 100.0): METHOD_COLORS["fh_pa"],
}
NORMALIZATION_LAG_SMOOTH_WINDOW = 9
NORMALIZATION_LAG_APPENDIX_COLUMNS = 2


def _smooth_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0 or window <= 1:
        return values
    window = min(window, values.size)
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return values
    half = window // 2
    padded = np.pad(values, (half, half), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


def _normalization_lag_dimensions(
    config: dict[str, Any],
) -> tuple[list[int], list[str], list[str], list[str], list[float]]:
    seeds = [int(seed) for seed in config["meta_seeds"]]
    environments = [str(environment) for environment in config["environments"]]
    algorithms = [str(algorithm) for algorithm in config["algorithms"]]
    methods = [str(method["name"]) for method in config["methods"]]
    store_groups = list(config["store_groups"])
    if any(int(group["count"]) != 1 for group in store_groups):
        raise ValueError("Normalization-lag plots require one store at each configured scale.")
    scale_lambdas = [float(group["lambda"]) for group in store_groups]
    dimensions = (seeds, environments, algorithms, methods, scale_lambdas)
    if any(not values for values in dimensions):
        raise ValueError("Normalization-lag configuration dimensions cannot be empty.")
    unsupported = [
        (method, scale_lambda)
        for method in methods
        for scale_lambda in scale_lambdas
        if (method, scale_lambda) not in NORMALIZATION_LAG_CURVE_COLORS
    ]
    if unsupported:
        raise ValueError(f"Missing normalization-lag curve styles for {unsupported}.")
    return dimensions


def _validate_normalization_lag_rows(
    rows: list[dict[str, str]], config: dict[str, Any]
) -> None:
    seeds, environments, algorithms, methods, scale_lambdas = (
        _normalization_lag_dimensions(config)
    )
    interval = int(config["z_batch_interval"])
    interactions = int(config["training"]["interactions"])
    if interval <= 0 or interactions < interval:
        raise ValueError("Normalization-lag sampling settings are invalid.")
    steps = range(interval, interactions + 1, interval)
    expected = {
        (seed, environment, algorithm, method, scale_lambda, step)
        for seed in seeds
        for environment in environments
        for algorithm in algorithms
        for method in methods
        for scale_lambda in scale_lambdas
        for step in steps
    }
    observed: dict[tuple[int, str, str, str, float, int], int] = defaultdict(int)
    unexpected: list[tuple[int, str, str, str, float, int]] = []
    for row in rows:
        key = (
            int(float(row["meta_seed"])),
            row["environment"],
            row["algorithm"],
            row["method"],
            float(row["scale_lambda"]),
            int(float(row["step"])),
        )
        if key not in expected:
            unexpected.append(key)
            continue
        if not all(
            math.isfinite(float(row[field]))
            for field in ("z_batch_mean", "z_batch_std")
        ):
            raise ValueError(f"Normalization-lag metrics contain non-finite values for {key}.")
        observed[key] += 1
    if unexpected:
        raise ValueError(
            "Normalization-lag metrics contain unexpected trajectories: "
            f"{unexpected[:3]}."
        )
    missing = sorted(expected - set(observed))
    if missing:
        raise ValueError(
            "Normalization-lag metrics are missing trajectory records: "
            f"{missing[:3]}."
        )
    duplicates = sorted(key for key, count in observed.items() if count != 1)
    if duplicates:
        raise ValueError(
            "Normalization-lag metrics contain duplicate trajectory records: "
            f"{duplicates[:3]}."
        )


def _normalization_lag_grid_shape(seed_count: int) -> tuple[int, int]:
    if seed_count <= 0:
        raise ValueError("At least one meta seed is required for a seed grid.")
    return math.ceil(seed_count / NORMALIZATION_LAG_APPENDIX_COLUMNS), NORMALIZATION_LAG_APPENDIX_COLUMNS


def _normalization_lag_appendix_specs(
    config: dict[str, Any],
) -> list[tuple[str, str, str]]:
    _, environments, algorithms, _, _ = _normalization_lag_dimensions(config)
    return [
        (
            f"Figure_A{index}_normalization_lag_{environment}_{algorithm}",
            environment,
            algorithm,
        )
        for index, (algorithm, environment) in enumerate(
            (
                (algorithm, environment)
                for algorithm in algorithms
                for environment in environments
            ),
            start=1,
        )
    ]


def _analyze_normalization_lag(run_dir: Path, config: dict[str, Any]) -> Path:
    rows = read_csv(run_dir / "metrics" / "z_batch_metrics.csv")
    if not rows:
        raise FileNotFoundError("Normalization-lag analysis requires z_batch_metrics.csv.")
    seeds, environments, algorithms, _, _ = _normalization_lag_dimensions(config)
    if len(seeds) != 10:
        raise ValueError("Normalization-lag appendix analysis requires exactly ten meta seeds.")
    if len(environments) != 2 or len(algorithms) != 2:
        raise ValueError("Normalization-lag overview requires two environments and two algorithms.")
    _validate_normalization_lag_rows(rows, config)
    analysis_dir = run_dir / "analysis"
    figures_dir = analysis_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_csv(analysis_dir / "z_batch_summary.csv", rows, list(rows[0].keys()))
    _plot_normalization_lag_z(
        rows,
        config,
        figures_dir / "Figure_6_normalization_lag_z_mean",
        value_key="z_batch_mean",
        reference=0.0,
        ylabel=r"$\bar{Z}_{\theta_i}$",
    )
    appendix_specs = _normalization_lag_appendix_specs(config)
    for stem, environment, algorithm in appendix_specs:
        _plot_normalization_lag_seed_grid(
            rows,
            config,
            figures_dir / stem,
            environment=environment,
            algorithm=algorithm,
            value_key="z_batch_mean",
            reference=0.0,
            ylabel=r"$\bar{Z}_{\theta_i}$",
        )
    return analysis_dir


def _normalization_lag_series(
    rows: list[dict[str, str]],
    *,
    seed: int,
    environment: str,
    algorithm: str,
    method: str,
    scale_lambda: float,
    value_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    selected = sorted(
        (
            row
            for row in rows
            if int(float(row["meta_seed"])) == seed
            and row["environment"] == environment
            and row["algorithm"] == algorithm
            and row["method"] == method
            and float(row["scale_lambda"]) == scale_lambda
        ),
        key=lambda row: int(float(row["step"])),
    )
    steps = np.asarray([int(float(row["step"])) for row in selected], dtype=float) / 1000.0
    values = np.asarray([float(row[value_key]) for row in selected], dtype=float)
    return steps, _smooth_moving_average(values, NORMALIZATION_LAG_SMOOTH_WINDOW)


def _draw_normalization_lag_panel(
    axis: plt.Axes,
    rows: list[dict[str, str]],
    *,
    seed: int,
    environment: str,
    algorithm: str,
    methods: list[str],
    scale_lambdas: list[float],
    value_key: str,
    reference: float,
) -> None:
    for method in methods:
        for scale_lambda in scale_lambdas:
            steps, values = _normalization_lag_series(
                rows,
                seed=seed,
                environment=environment,
                algorithm=algorithm,
                method=method,
                scale_lambda=scale_lambda,
                value_key=value_key,
            )
            _plot_curve(
                axis,
                steps,
                values,
                color=NORMALIZATION_LAG_CURVE_COLORS[(method, scale_lambda)],
                linestyle="-",
                label=f"{METHOD_LABELS[method]}, $\\lambda={int(scale_lambda)}$",
            )
    axis.axhline(
        reference,
        color="#4D4D4D",
        linestyle=":",
        linewidth=REFERENCE_LINEWIDTH,
    )
    axis.grid(alpha=0.22, linewidth=GRID_LINEWIDTH)
    axis.tick_params(
        labelsize=TICK_LABEL_FONTSIZE,
        length=2.5,
        width=0.5,
    )


def _plot_normalization_lag_z(
    rows: list[dict[str, str]],
    config: dict[str, Any],
    base_path: Path,
    *,
    value_key: str,
    reference: float,
    ylabel: str,
) -> None:
    seeds, environments, algorithms, methods, scale_lambdas = (
        _normalization_lag_dimensions(config)
    )
    fig, axes = plt.subplots(
        len(algorithms),
        len(environments),
        figsize=MANUSCRIPT_FIGURE_3_FIGSIZE,
        sharex=True,
        squeeze=False,
    )
    for row_index, algorithm in enumerate(algorithms):
        for column, environment in enumerate(environments):
            axis = axes[row_index, column]
            _draw_normalization_lag_panel(
                axis,
                rows,
                seed=seeds[0],
                environment=environment,
                algorithm=algorithm,
                methods=methods,
                scale_lambdas=scale_lambdas,
                value_key=value_key,
                reference=reference,
            )
            panel = row_index * len(environments) + column
            axis.set_title(
                f"({chr(ord('a') + panel)}) {ENV_LABELS[environment]}, {algorithm.upper()}",
                fontsize=PANEL_TITLE_FONTSIZE,
            )
            if row_index == len(algorithms) - 1:
                axis.set_xlabel("Local interactions (thousands)", fontsize=AXIS_LABEL_FONTSIZE)
            if column == 0:
                axis.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONTSIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.align_titles()
    fig.align_ylabels()
    _save_figure(fig, base_path)


def _plot_normalization_lag_seed_grid(
    rows: list[dict[str, str]],
    config: dict[str, Any],
    base_path: Path,
    *,
    environment: str,
    algorithm: str,
    value_key: str,
    reference: float,
    ylabel: str,
) -> None:
    seeds, _, _, methods, scale_lambdas = _normalization_lag_dimensions(config)
    grid_rows, grid_columns = _normalization_lag_grid_shape(len(seeds))
    fig, axes = plt.subplots(
        grid_rows,
        grid_columns,
        figsize=NORMALIZATION_LAG_APPENDIX_FIGSIZE,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for index, axis in enumerate(axes.flat):
        if index >= len(seeds):
            axis.set_visible(False)
            continue
        seed = seeds[index]
        _draw_normalization_lag_panel(
            axis,
            rows,
            seed=seed,
            environment=environment,
            algorithm=algorithm,
            methods=methods,
            scale_lambdas=scale_lambdas,
            value_key=value_key,
            reference=reference,
        )
        axis.set_title(
            f"({chr(ord('a') + index)}) Meta seed {seed}",
            fontsize=PANEL_TITLE_FONTSIZE,
        )
        row_index, column = divmod(index, grid_columns)
        if row_index == grid_rows - 1:
            axis.set_xlabel(
                "Local interactions (thousands)",
                fontsize=AXIS_LABEL_FONTSIZE,
            )
        if column == 0:
            axis.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONTSIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0), h_pad=0.5, w_pad=0.8)
    fig.align_titles()
    fig.align_ylabels()
    _save_figure(fig, base_path)


def _analyze_horizon_sensitivity(run_dir: Path, config: dict[str, Any]) -> Path:
    tests = read_csv(run_dir / "metrics" / "test_metrics.csv")
    if not tests:
        raise FileNotFoundError("Horizon-sensitivity analysis requires test_metrics.csv.")
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary = _horizon_sensitivity_summaries(tests)
    write_csv(analysis_dir / "horizon_sensitivity_summary.csv", summary, HORIZON_SENSITIVITY_SUMMARY_FIELDS)
    lead_times = [int(value) for value in config["lead_times"]]
    horizons = [int(value) for value in config["horizons"]]
    algorithms = [str(algorithm) for algorithm in config["algorithms"]]
    path = analysis_dir / "horizon_sensitivity.tex"
    _write_horizon_sensitivity_latex(
        path,
        summary,
        algorithms=algorithms,
        lead_times=lead_times,
        horizons=horizons,
    )
    return analysis_dir


def _horizon_sensitivity_summaries(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    within_seed: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        if row["phase"] != "test":
            continue
        horizon_raw = str(row.get("horizon", "")).strip()
        horizon = None if horizon_raw == "" else int(float(horizon_raw))
        key = (
            row["environment"],
            row["algorithm"],
            row["method"],
            int(float(row["lead_time"])),
            horizon,
            int(row["meta_seed"]),
        )
        within_seed[key].append(_float(row, "normalized_cost"))
    seed_means: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for (*group, _seed), values in within_seed.items():
        seed_means[tuple(group)].append(float(np.mean(values)))
    summaries: list[dict[str, Any]] = []
    for key, values in sorted(seed_means.items(), key=lambda item: (item[0][1], item[0][3], item[0][2], item[0][4] or -1)):
        environment, algorithm, method, lead_time, horizon = key
        mean, ci = mean_ci95(values)
        summaries.append(
            {
                "environment": environment,
                "algorithm": algorithm,
                "method": method,
                "lead_time": lead_time,
                "horizon": "" if horizon is None else horizon,
                "normalized_cost_mean": mean,
                "normalized_cost_ci95": ci,
                "n_meta_seeds": len(values),
            }
        )
    return summaries


def _format_horizon_cell(mean: float, ci: float, *, bold: bool, underline: bool) -> str:
    cell = f"{mean:.3f} $\\pm$ {ci:.3f}"
    if bold:
        cell = rf"\textbf{{{cell}}}"
    if underline:
        cell = rf"\underline{{{cell}}}"
    return cell


def _is_marked_best(mean: float, best: float, *, horizon: int, minimum_horizon: int, tied_count: int) -> bool:
    if mean > best + 1e-12:
        return False
    if tied_count <= 1:
        return True
    return horizon == minimum_horizon


def _write_horizon_sensitivity_latex(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    algorithms: list[str],
    lead_times: list[int],
    horizons: list[int],
) -> None:
    indexed = {
        (str(row["algorithm"]), str(row["method"]), int(row["lead_time"]), row["horizon"]): row
        for row in rows
    }
    header = r"Backbone & Setting & " + " & ".join(f"$L={lead_time}$" for lead_time in lead_times) + r" \\"
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll" + "c" * len(lead_times) + "@{}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for algorithm_index, algorithm in enumerate(algorithms):
        if algorithm_index > 0:
            lines.append(r"\midrule")
        best_by_lead = {}
        tied_by_lead = {}
        for lead_time in lead_times:
            fh_means = [
                float(indexed[(algorithm, "fh_pa", lead_time, horizon)]["normalized_cost_mean"])
                for horizon in horizons
            ]
            best = min(fh_means)
            best_by_lead[lead_time] = best
            tied_by_lead[lead_time] = sum(1 for value in fh_means if value <= best + 1e-12)
        td_cells = []
        for lead_time in lead_times:
            td_row = indexed[(algorithm, "td_pa", lead_time, "")]
            td_cells.append(
                _format_horizon_cell(
                    float(td_row["normalized_cost_mean"]),
                    float(td_row["normalized_cost_ci95"]),
                    bold=False,
                    underline=False,
                )
            )
        lines.append(f"{algorithm.upper()} & TD-PA & " + " & ".join(td_cells) + r" \\")
        for horizon in horizons:
            cells = []
            for lead_time in lead_times:
                row = indexed[(algorithm, "fh_pa", lead_time, horizon)]
                mean = float(row["normalized_cost_mean"])
                ci = float(row["normalized_cost_ci95"])
                cells.append(
                    _format_horizon_cell(
                        mean,
                        ci,
                        bold=_is_marked_best(
                            mean,
                            best_by_lead[lead_time],
                            horizon=horizon,
                            minimum_horizon=lead_time + 1,
                            tied_count=tied_by_lead[lead_time],
                        ),
                        underline=horizon == lead_time + 1,
                    )
                )
            lines.append(f" & $H={horizon}$ & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _manuscript_shelf_life(shelf_life: int) -> int:
    return int(shelf_life) - 1


def _analyze_shelf_life_sensitivity(run_dir: Path, config: dict[str, Any]) -> Path:
    tests = read_csv(run_dir / "metrics" / "test_metrics.csv")
    if not tests:
        raise FileNotFoundError("Shelf-life-sensitivity analysis requires test_metrics.csv.")
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary = _shelf_life_sensitivity_summaries(tests)
    write_csv(
        analysis_dir / "shelf_life_sensitivity_summary.csv",
        summary,
        SHELF_LIFE_SENSITIVITY_SUMMARY_FIELDS,
    )
    shelf_lives = [int(value) for value in config["shelf_lives"]]
    horizons = [int(value) for value in config["horizons"]]
    algorithms = [str(algorithm) for algorithm in config["algorithms"]]
    lead_time = int(config["environment"]["lead_time"])
    path = analysis_dir / "shelf_life_sensitivity.tex"
    _write_shelf_life_sensitivity_latex(
        path,
        summary,
        algorithms=algorithms,
        shelf_lives=shelf_lives,
        horizons=horizons,
        lead_time=lead_time,
    )
    return analysis_dir


def _shelf_life_sensitivity_summaries(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    within_seed: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        if row["phase"] != "test":
            continue
        horizon_raw = str(row.get("horizon", "")).strip()
        horizon = None if horizon_raw == "" else int(float(horizon_raw))
        key = (
            row["environment"],
            row["algorithm"],
            row["method"],
            int(float(row["shelf_life"])),
            horizon,
            int(row["meta_seed"]),
        )
        within_seed[key].append(_float(row, "normalized_cost"))
    seed_means: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for (*group, _seed), values in within_seed.items():
        seed_means[tuple(group)].append(float(np.mean(values)))
    summaries: list[dict[str, Any]] = []
    for key, values in sorted(
        seed_means.items(),
        key=lambda item: (item[0][1], item[0][3], item[0][2], item[0][4] or -1),
    ):
        environment, algorithm, method, shelf_life, horizon = key
        mean, ci = mean_ci95(values)
        summaries.append(
            {
                "environment": environment,
                "algorithm": algorithm,
                "method": method,
                "shelf_life": shelf_life,
                "horizon": "" if horizon is None else horizon,
                "normalized_cost_mean": mean,
                "normalized_cost_ci95": ci,
                "n_meta_seeds": len(values),
            }
        )
    return summaries


def _write_shelf_life_sensitivity_latex(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    algorithms: list[str],
    shelf_lives: list[int],
    horizons: list[int],
    lead_time: int,
) -> None:
    indexed = {
        (str(row["algorithm"]), str(row["method"]), int(row["shelf_life"]), row["horizon"]): row
        for row in rows
    }
    header = (
        r"Backbone & Setting & "
        + " & ".join(f"$M={_manuscript_shelf_life(shelf_life)}$" for shelf_life in shelf_lives)
        + r" \\"
    )
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll" + "c" * len(shelf_lives) + "@{}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for algorithm_index, algorithm in enumerate(algorithms):
        if algorithm_index > 0:
            lines.append(r"\midrule")
        best_by_shelf = {}
        tied_by_shelf = {}
        for shelf_life in shelf_lives:
            fh_means = [
                float(indexed[(algorithm, "fh_pa", shelf_life, horizon)]["normalized_cost_mean"])
                for horizon in horizons
            ]
            best = min(fh_means)
            best_by_shelf[shelf_life] = best
            tied_by_shelf[shelf_life] = sum(1 for value in fh_means if value <= best + 1e-12)
        td_cells = []
        for shelf_life in shelf_lives:
            td_row = indexed[(algorithm, "td_pa", shelf_life, "")]
            td_cells.append(
                _format_horizon_cell(
                    float(td_row["normalized_cost_mean"]),
                    float(td_row["normalized_cost_ci95"]),
                    bold=False,
                    underline=False,
                )
            )
        lines.append(f"{algorithm.upper()} & TD-PA & " + " & ".join(td_cells) + r" \\")
        for horizon in horizons:
            cells = []
            for shelf_life in shelf_lives:
                row = indexed[(algorithm, "fh_pa", shelf_life, horizon)]
                mean = float(row["normalized_cost_mean"])
                ci = float(row["normalized_cost_ci95"])
                cells.append(
                    _format_horizon_cell(
                        mean,
                        ci,
                        bold=_is_marked_best(
                            mean,
                            best_by_shelf[shelf_life],
                            horizon=horizon,
                            minimum_horizon=lead_time + 1,
                            tied_count=tied_by_shelf[shelf_life],
                        ),
                        underline=horizon == lead_time + 1,
                    )
                )
            lines.append(f" & $H={horizon}$ & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parameter_distance_summaries(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    within_seed: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        for kind, field in (("shared", "shared_rel_l2"), ("private", "private_rel_l2")):
            key = (
                row["environment"],
                row["algorithm"],
                row["method"],
                int(row["step"]),
                kind,
                row["meta_seed"],
            )
            within_seed[key].append({"value": float(row[field])})
    seed_means: dict[tuple[Any, ...], float] = {}
    for key, group in within_seed.items():
        seed_means[key] = float(np.mean([item["value"] for item in group]))
    across: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for (environment, algorithm, method, step, kind, _seed), value in seed_means.items():
        across[(environment, algorithm, method, step, kind)].append(value)
    output = []
    for key, values in sorted(across.items()):
        environment, algorithm, method, step, kind = key
        mean, ci = mean_ci95(values)
        output.append(
            {
                "environment": environment,
                "algorithm": algorithm,
                "method": method,
                "step": step,
                "parameter_kind": kind,
                "rel_l2_mean": mean,
                "rel_l2_ci95": ci,
                "n_meta_seeds": len(values),
            }
        )
    return output


def _plot_parameter_distances(
    rows: list[dict[str, Any]],
    base_path: Path,
    methods: list[str],
) -> None:
    if len(methods) != 4:
        raise ValueError(f"Expected four methods for a 2x2 distance figure, got {methods}.")
    fig, axes = plt.subplots(2, 2, figsize=MANUSCRIPT_FIGURE_3_FIGSIZE, sharex=True, sharey=True, squeeze=False)
    for index, method in enumerate(methods):
        axis = axes[index // 2, index % 2]
        for algorithm, color in ALGORITHM_COLORS.items():
            for kind, linestyle in (("shared", "-"), ("private", "--")):
                selected = sorted(
                    [
                        row
                        for row in rows
                        if row["method"] == method
                        and row["algorithm"] == algorithm
                        and row["parameter_kind"] == kind
                    ],
                    key=lambda row: int(row["step"]),
                )
                if not selected:
                    continue
                steps = np.asarray([int(row["step"]) for row in selected], dtype=float) / 1000.0
                means = np.asarray([float(row["rel_l2_mean"]) for row in selected], dtype=float)
                errors = np.asarray([float(row["rel_l2_ci95"]) for row in selected], dtype=float)
                label = f"{algorithm.upper()} {kind}"
                _plot_curve(
                    axis,
                    steps,
                    means,
                    color=color,
                    linestyle=linestyle,
                    label=label,
                )
                axis.fill_between(
                    steps,
                    np.maximum(means - errors, 0.0),
                    means + errors,
                    color=color,
                    alpha=0.13,
                )
        axis.set_title(
            f"({chr(ord('a') + index)}) {METHOD_LABELS[method]}",
            fontsize=PANEL_TITLE_FONTSIZE,
        )
        axis.set_ylim(-0.1, 0.5)
        axis.grid(alpha=0.22, linewidth=GRID_LINEWIDTH)
        axis.tick_params(
            labelsize=TICK_LABEL_FONTSIZE,
            length=2.5,
            width=0.5,
        )
        if index // 2 == 1:
            axis.set_xlabel("Local interactions (thousands)", fontsize=AXIS_LABEL_FONTSIZE)
        if index % 2 == 0:
            axis.set_ylabel("Relative parameter distance", fontsize=AXIS_LABEL_FONTSIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.align_titles()
    fig.align_ylabels()
    _save_figure(fig, base_path)


def _configured_methods_and_groups(run_dir: Path) -> tuple[list[str], list[str]]:
    config_path = run_dir / "metadata" / "resolved_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run metadata is missing the resolved configuration: {config_path}")
    config = read_json(config_path)
    methods = [str(method["name"]) for method in config.get("methods", [])]
    if not methods:
        raise ValueError("The resolved configuration contains no methods.")
    unsupported = [
        method
        for method in methods
        if method not in METHOD_LABELS
        or method not in METHOD_COLORS
        or method not in METHOD_LINESTYLES
    ]
    if unsupported:
        raise ValueError(f"Unsupported analysis methods: {', '.join(unsupported)}")
    groups = [str(group["name"]) for group in config.get("store_groups", [])]
    if not groups:
        raise ValueError("The resolved configuration contains no store groups.")
    if len(groups) != len(set(groups)):
        raise ValueError("The resolved configuration contains duplicate store-group names.")
    unsupported_groups = [group for group in groups if group not in GROUP_LABELS or group not in GROUP_COLORS]
    if unsupported_groups:
        raise ValueError(f"Unsupported analysis store groups: {', '.join(unsupported_groups)}")
    return methods, groups


def _pair_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row[field] for field in PAIR_KEY_FIELDS)


def _unique_method_index(
    rows: list[dict[str, str]],
    *,
    source: str,
) -> dict[tuple[tuple[Any, ...], str], dict[str, str]]:
    indexed: dict[tuple[tuple[Any, ...], str], dict[str, str]] = {}
    for row in rows:
        key = (_pair_key(row), row["method"])
        if key in indexed:
            raise ValueError(f"Duplicate method row in {source} for {key}.")
        indexed[key] = row
    return indexed


def _with_federation_gain(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    references = _unique_method_index(rows, source="test metrics")
    output = []
    for row in rows:
        local_method = FEDERATION_PAIRS.get(row["method"])
        if local_method is None:
            continue
        key = _pair_key(row)
        local_row = references.get((key, local_method))
        if local_row is None:
            raise ValueError(
                f"Missing matched local method '{local_method}' for federated row {key}."
            )
        for field in PAIR_METADATA_FIELDS:
            matches = row[field] == local_row[field]
            if field == "scale_lambda":
                matches = _float(row, field) == _float(local_row, field)
            if not matches:
                raise ValueError(
                    f"Matched federation pair disagrees on '{field}' for {key}."
                )
        local_cost = _float(local_row, "normalized_cost")
        if local_cost <= 0.0:
            raise ValueError(f"Matched local normalized cost must be positive for {key}.")
        federated_cost = _float(row, "normalized_cost")
        output.append(
            {
                **row,
                "local_normalized_cost": local_cost,
                "store_federation_gain": 100.0 * (local_cost - federated_cost) / local_cost,
            }
        )
    if not output:
        raise ValueError("The primary test metrics contain no supported federated methods.")
    return output


def _seed_first_summary(rows: list[dict[str, Any]], keys: list[str], metrics: list[str]) -> list[dict[str, Any]]:
    within_seed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        within_seed[tuple(row[key] for key in [*keys, "meta_seed"])].append(row)
    seed_rows = []
    for key, group in within_seed.items():
        seed_rows.append(
            {
                **dict(zip([*keys, "meta_seed"], key)),
                **{metric: float(np.mean([float(row[metric]) for row in group])) for metric in metrics},
            }
        )
    across_seed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        across_seed[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(across_seed.items()):
        record = dict(zip(keys, key))
        for metric in metrics:
            mean, ci = mean_ci95(float(row[metric]) for row in group)
            record[f"{metric}_mean"] = mean
            record[f"{metric}_ci95"] = ci
        record["n_meta_seeds"] = len(group)
        output.append(record)
    return output


def _benchmark_summaries(
    benchmark: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    federation_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cbs_rows = [
        row
        for row in benchmark
        if row["phase"] == "test" and row["method"] == "cbs"
    ]
    selected = cbs_rows + test_rows
    summaries = _seed_first_summary(
        selected,
        ["environment", "algorithm", "method"],
        ["normalized_cost", "service_level"],
    )
    store_gain_summaries = _seed_first_summary(
        federation_rows,
        ["environment", "algorithm", "method"],
        ["store_federation_gain"],
    )
    store_gain_by_key = {
        (row["environment"], row["algorithm"], row["method"]): row
        for row in store_gain_summaries
    }
    cost_reduction_by_key = {
        (row["environment"], row["algorithm"], row["method"]): row
        for row in _aggregate_cost_reduction_summaries(
            federation_rows,
            ["environment", "algorithm", "method"],
        )
    }
    disparity_by_key = {
        (row["environment"], row["algorithm"], row["method"]): row
        for row in _federation_gain_disparity_summaries(federation_rows)
    }
    for row in summaries:
        key = (row["environment"], row["algorithm"], row["method"])
        store_gain = store_gain_by_key.get(key)
        cost_reduction = cost_reduction_by_key.get(key)
        disparity = disparity_by_key.get(key)
        row["store_federation_gain_mean"] = (
            None if store_gain is None else store_gain["store_federation_gain_mean"]
        )
        row["store_federation_gain_ci95"] = (
            None if store_gain is None else store_gain["store_federation_gain_ci95"]
        )
        row["aggregate_cost_reduction_mean"] = (
            None if cost_reduction is None else cost_reduction["aggregate_cost_reduction_mean"]
        )
        row["aggregate_cost_reduction_ci95"] = (
            None if cost_reduction is None else cost_reduction["aggregate_cost_reduction_ci95"]
        )
        row["federation_gain_disparity_mean"] = (
            None if disparity is None else disparity["federation_gain_disparity_mean"]
        )
        row["federation_gain_disparity_ci95"] = (
            None if disparity is None else disparity["federation_gain_disparity_ci95"]
        )
    return summaries


def _store_federation_gain_summaries(test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _seed_first_summary(
        test_rows,
        ["environment", "algorithm", "method", "scale_group"],
        ["store_federation_gain"],
    )


def _store_federation_gain_by_group(test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_rows = _store_federation_gain_summaries(test_rows)
    overall_rows = _seed_first_summary(
        test_rows,
        ["environment", "algorithm", "method"],
        ["store_federation_gain"],
    )
    return [
        *group_rows,
        *[{**row, "scale_group": OVERALL_GROUP} for row in overall_rows],
    ]


def _seed_level_aggregate_costs(
    test_rows: list[dict[str, Any]], keys: list[str]
) -> list[dict[str, Any]]:
    within_seed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        within_seed[tuple(row[key] for key in [*keys, "meta_seed"])].append(row)
    seed_rows = []
    for key, group in within_seed.items():
        local_cost = float(np.mean([float(row["local_normalized_cost"]) for row in group]))
        federated_cost = float(np.mean([_float(row, "normalized_cost") for row in group]))
        if local_cost <= 0.0:
            raise ValueError(f"Mean matched local normalized cost must be positive for {key}.")
        seed_rows.append(
            {
                **dict(zip([*keys, "meta_seed"], key)),
                "local_normalized_cost": local_cost,
                "federated_normalized_cost": federated_cost,
                "aggregate_cost_reduction": 100.0 * (local_cost - federated_cost) / local_cost,
            }
        )
    return seed_rows


def _aggregate_cost_reduction_summaries(
    test_rows: list[dict[str, Any]], keys: list[str]
) -> list[dict[str, Any]]:
    seed_rows = _seed_level_aggregate_costs(test_rows, keys)
    across_seed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        across_seed[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(across_seed.items()):
        local_costs = [float(row["local_normalized_cost"]) for row in group]
        federated_costs = [float(row["federated_normalized_cost"]) for row in group]
        reductions = [float(row["aggregate_cost_reduction"]) for row in group]
        reduction_mean, reduction_ci95 = mean_ci95(reductions)
        output.append(
            {
                **dict(zip(keys, key)),
                "local_normalized_cost_mean": float(np.mean(local_costs)),
                "federated_normalized_cost_mean": float(np.mean(federated_costs)),
                "aggregate_cost_reduction_mean": reduction_mean,
                "aggregate_cost_reduction_ci95": reduction_ci95,
                "n_meta_seeds": len(group),
            }
        )
    return output


def _aggregate_cost_reduction_by_group(test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_rows = _aggregate_cost_reduction_summaries(
        test_rows,
        ["environment", "algorithm", "method", "scale_group"],
    )
    overall_rows = _aggregate_cost_reduction_summaries(
        test_rows,
        ["environment", "algorithm", "method"],
    )
    return [
        *group_rows,
        *[{**row, "scale_group": OVERALL_GROUP} for row in overall_rows],
    ]


def _federation_gain_disparity_summaries(test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_seed_rows = _seed_level_aggregate_costs(
        test_rows,
        ["environment", "algorithm", "method", "scale_group"],
    )
    by_seed: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for row in group_seed_rows:
        scale_group = str(row["scale_group"])
        if scale_group not in SCALE_GROUPS_FOR_DISPARITY:
            continue
        key = (row["environment"], row["algorithm"], row["method"], row["meta_seed"])
        by_seed[key][scale_group] = float(row["aggregate_cost_reduction"])
    seed_disparities: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for (environment, algorithm, method, _seed), group_fgr in by_seed.items():
        missing = [name for name in SCALE_GROUPS_FOR_DISPARITY if name not in group_fgr]
        if missing:
            raise ValueError(
                "Missing scale-group federation gains for disparity "
                f"({environment}, {algorithm}, {method}): {', '.join(missing)}."
            )
        values = [group_fgr[name] for name in SCALE_GROUPS_FOR_DISPARITY]
        seed_disparities[(environment, algorithm, method)].append(max(values) - min(values))
    output = []
    for key, values in sorted(seed_disparities.items()):
        mean, ci95 = mean_ci95(values)
        output.append(
            {
                "environment": key[0],
                "algorithm": key[1],
                "method": key[2],
                "federation_gain_disparity_mean": mean,
                "federation_gain_disparity_ci95": ci95,
                "n_meta_seeds": len(values),
            }
        )
    return output


def _learning_summaries(
    curve_rows: list[dict[str, Any]], benchmark: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expanded_curves = []
    for row in curve_rows:
        expanded_curves.append({**row, "report_group": row["scale_group"]})
        expanded_curves.append({**row, "report_group": "overall"})
    curve_summary = _seed_first_summary(
        expanded_curves,
        ["environment", "algorithm", "method", "report_group", "step"],
        ["normalized_cost"],
    )
    cbs = [row for row in benchmark if row["phase"] == "validation" and row["method"] == "cbs"]
    expanded_cbs = []
    for row in cbs:
        expanded_cbs.append({**row, "report_group": row["scale_group"]})
        expanded_cbs.append({**row, "report_group": "overall"})
    cbs_summary = _seed_first_summary(
        expanded_cbs,
        ["environment", "report_group"],
        ["normalized_cost"],
    )
    return curve_summary, cbs_summary


def _write_latex_table(
    path: Path, environment: str, rows: list[dict[str, Any]], methods: list[str]
) -> None:
    order = [("operational", "cbs")] + [(algorithm, method) for algorithm in ("dqn", "sac") for method in methods]
    indexed = {(row["algorithm"], row["method"]): row for row in rows}
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Backbone & Method & NC & SL & Store FG (\%) & Aggregate CR (\%) \\",
        r"\midrule",
    ]
    for algorithm, method in order:
        row = indexed[(algorithm, method)]
        backbone = "---" if algorithm == "operational" else algorithm.upper()
        nc = f"{row['normalized_cost_mean']:.3f} $\\pm$ {row['normalized_cost_ci95']:.3f}"
        sl = f"{row['service_level_mean']:.3f} $\\pm$ {row['service_level_ci95']:.3f}"
        store_fg = "---"
        aggregate_cr = "---"
        if row["store_federation_gain_mean"] is not None:
            store_fg = (
                f"{row['store_federation_gain_mean']:.2f} "
                f"$\\pm$ {row['store_federation_gain_ci95']:.2f}"
            )
            aggregate_cr = (
                f"{row['aggregate_cost_reduction_mean']:.2f} "
                f"$\\pm$ {row['aggregate_cost_reduction_ci95']:.2f}"
            )
        lines.append(
            f"{backbone} & {METHOD_LABELS[method]} & {nc} & {sl} & {store_fg} & {aggregate_cr} "
            + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_federation_gain(
    aggregate_rows: list[dict[str, Any]],
    figures_dir: Path,
    methods: list[str],
    groups: list[str],
) -> None:
    aggregate_indexed = {
        (row["algorithm"], row["environment"], row["method"], row["scale_group"]): row
        for row in aggregate_rows
    }
    fig, axes = plt.subplots(
        2,
        2,
        figsize=MANUSCRIPT_FIGURE_2_FIGSIZE,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    x = np.arange(len(methods), dtype=float)
    plot_groups = [*groups, OVERALL_GROUP]
    width = min(0.62, 0.78 / len(plot_groups))
    for row_index, algorithm in enumerate(("dqn", "sac")):
        for column, environment in enumerate(("lost_sales", "perishable")):
            axis = axes[row_index, column]
            for offset, group in enumerate(plot_groups):
                selected = [
                    aggregate_indexed[(algorithm, environment, method, group)]
                    for method in methods
                ]
                means = [row["aggregate_cost_reduction_mean"] for row in selected]
                errors = [row["aggregate_cost_reduction_ci95"] for row in selected]
                axis.bar(
                    x + (offset - (len(plot_groups) - 1) / 2.0) * width,
                    means,
                    width,
                    yerr=errors,
                    color=to_rgba(GROUP_COLORS[group], alpha=0.20),
                    edgecolor=GROUP_COLORS[group],
                    linewidth=BAR_EDGE_LINEWIDTH,
                    error_kw={
                        "ecolor": ERROR_COLOR,
                        "capsize": ERROR_CAPSIZE,
                        "elinewidth": ERROR_LINEWIDTH,
                        "capthick": ERROR_LINEWIDTH,
                        "alpha": 1.0,
                    },
                    label=GROUP_LABELS[group],
            )
            axis.axhline(
                0.0,
                color="#222222",
                linestyle="--",
                linewidth=REFERENCE_LINEWIDTH,
            )
            axis.set_yscale(
                "function",
                functions=(_expand_small_positive_reductions, _collapse_small_positive_reductions),
            )
            axis.set_ylim(FEDERATION_GAIN_YMIN, FEDERATION_GAIN_YMAX)
            axis.set_yticks(
                [-125.0, -100.0, -75.0, -50.0, -25.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
            )
            axis.set_xticks(
                x,
                [METHOD_LABELS[method] for method in methods],
                rotation=0,
                ha="center",
            )
            axis.tick_params(axis="x", labelbottom=(row_index == 1))
            panel = row_index * 2 + column
            axis.set_title(
                f"({chr(ord('a') + panel)}) {ENV_LABELS[environment]}, {algorithm.upper()}",
                fontsize=PANEL_TITLE_FONTSIZE,
            )
            axis.grid(axis="y", alpha=0.22, linewidth=GRID_LINEWIDTH)
            axis.tick_params(
                labelsize=TICK_LABEL_FONTSIZE,
                length=2.5,
                width=0.5,
            )
        axes[row_index, 0].set_ylabel("Federation gain rate (%)", fontsize=AXIS_LABEL_FONTSIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 1].legend(
        handles,
        labels,
        loc="lower right",
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )
    fig.tight_layout()
    fig.align_titles()
    fig.align_ylabels()
    _save_figure(fig, figures_dir / "figure_federation_gain")


def _plot_learning(
    rows: list[dict[str, Any]],
    cbs_rows: list[dict[str, Any]],
    figures_dir: Path,
    methods: list[str],
) -> None:
    cbs = {(row["environment"], row["report_group"]): row for row in cbs_rows}
    fig, axes = plt.subplots(2, 2, figsize=MANUSCRIPT_FIGURE_3_FIGSIZE, sharex=True, squeeze=False)
    report_group = "overall"
    for row_index, algorithm in enumerate(("dqn", "sac")):
        for column, environment in enumerate(("lost_sales", "perishable")):
            axis = axes[row_index, column]
            for method in methods:
                selected = sorted(
                    [
                        row
                        for row in rows
                        if row["algorithm"] == algorithm
                        and row["environment"] == environment
                        and row["method"] == method
                        and row["report_group"] == report_group
                    ],
                    key=lambda row: int(row["step"]),
                )
                steps = np.asarray([int(row["step"]) for row in selected], dtype=float) / 1000.0
                means = np.asarray([row["normalized_cost_mean"] for row in selected], dtype=float)
                errors = np.asarray([row["normalized_cost_ci95"] for row in selected], dtype=float)
                _plot_curve(
                    axis,
                    steps,
                    means,
                    color=METHOD_COLORS[method],
                    linestyle=METHOD_LINESTYLES[method],
                    label=METHOD_LABELS[method],
                )
                axis.fill_between(steps, means - errors, means + errors, color=METHOD_COLORS[method], alpha=0.13)
            reference = cbs[(environment, report_group)]
            axis.axhline(
                reference["normalized_cost_mean"],
                color="#222222",
                linestyle="--",
                linewidth=REFERENCE_LINEWIDTH,
                label="CBS",
            )
            panel = row_index * 2 + column
            axis.set_title(
                f"({chr(ord('a') + panel)}) {ENV_LABELS[environment]}, {algorithm.upper()}",
                fontsize=PANEL_TITLE_FONTSIZE,
            )
            axis.grid(alpha=0.22, linewidth=GRID_LINEWIDTH)
            axis.tick_params(
                labelsize=TICK_LABEL_FONTSIZE,
                length=2.5,
                width=0.5,
            )
            if row_index == 1:
                axis.set_xlabel("Local interactions (thousands)", fontsize=AXIS_LABEL_FONTSIZE)
            if column == 0:
                axis.set_ylabel("Normalized validation cost", fontsize=AXIS_LABEL_FONTSIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, len(methods) + 1),
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.align_titles()
    fig.align_ylabels()
    _save_figure(fig, figures_dir / "figure_training_curves")


def _save_figure(fig: plt.Figure, base_path: Path) -> None:
    fig.savefig(base_path.with_suffix(".pdf"))
    plt.close(fig)
