#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_packet_logs.py
=======================
Post-execution packet-level evaluator comparing Baseline MTIP ("Without Automata")
against AutomAdapt cumulative models ("With Automata") from paired CONTROLLER.json
and DEVICE.json logs (Section IV-C-3, Figure 9, and Table IV).

All packet-level parsing, metric computations, rolling-window compliance, model
ranking, target gaps, deltas vs. baseline, and temporal envelopes are delegated
to `mtip_log_etl.py`. This script handles directory discovery, CONTROLLER/DEVICE
log pairing, tabular CSV/report generation, and optional diagnostic figures.

Supported directory layouts under `root_dir`:
  1. Baseline MTIP ("Without Automata"):
       <root_dir>/Without Automata/<L<loss>_D<dup>>/<Scenario_...>/<rep>_CONTROLLER.json
  2. AutomAdapt ("With Automata" or `run_closed_loop_evaluation.py` output):
       <root_dir>/With Automata/<Model>/<Scenario_..._20s>/<L_D_timestamp>_CONTROLLER.json
       <root_dir>/Evaluation_Logs/<Model>/<Scenario_..._20s>/<L_D_timestamp>_CONTROLLER.json
       <Evaluation_Logs>/<Model>/<Scenario_..._20s>/<L_D_timestamp>_CONTROLLER.json

Outputs (under `--output-dir`):
  packet_level_runs.csv             one row per execution (514 runs in the full campaign)
  aggregated_model_comparison.csv   mean +- std per (scenario, target, model)
  comparative_analysis_report.txt   per-scenario/target summary tables, rankings, and deltas
  skipped_runs_errors.csv           written only if malformed/unpaired logs are skipped
  comparative_figures/*.png         boxplots and rolling/cumulative temporal bands (unless --no-figures)

Usage:
  python3 evaluate_packet_logs.py /path/to/OctQty-reduced --output-dir results --no-figures
  python3 evaluate_packet_logs.py /path/to/OctQty-reduced --output-dir results --top-k 3
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mtip_log_etl as etl

# =============================================================================
# CONFIGURATION
# =============================================================================
# Skip exploratory extreme-chaos stress tests that have asymmetric CONTROLLER/DEVICE run counts.
IGNORE_EXTREME_CHAOS = True
IGNORED_SCENARIOS = frozenset({"Scenario_Chaos_Extremo", "Scenario_Extreme_Chaos"})

BASELINE_MODEL = "Baseline"
TYPE_BASELINE = "Without Automata"
TYPE_AUTOMATA = "With Automata"
EVALUATION_LOGS_DIR = "Evaluation_Logs"

# mtip_log_etl metric key -> English CSV column header
COLUMN_OF = {
    "reliability_final": "Real_Reliability_Final_%",
    "reliability_compliance": "Real_Reliability_Compliance_%",
    "waste_final": "Real_Resource_Waste_Final_%",
    "ack_on_time": "ACK_ON_TIME_%",
    "ack_late": "ACK_LATE_%",
    "ack_duplicate": "ACK_DUPLICATE_%",
    "ack_not_received": "ACK_NOT_RECEIVED_%",
    "sublinks_avg": "Avg_Active_Sublinks",
}
ID_COLUMNS = [
    "Execution_Type",
    "Scenario",
    "Target_Config",
    "Model",
    "Source_Log",
]
EXECUTION_COLUMNS = ID_COLUMNS + [COLUMN_OF[k] for k in etl.METRIC_KEYS]
GROUP_COLUMNS = ["Scenario", "Target_Config", "Model"]
ERROR_COLUMNS = ["File", "Stage", "Error", "Detail"]

# Matches both "Automata 1".."Automata 5" (Zenodo archive) and "A1_phase_1".."A5_phases_1-5" (Evaluation_Logs)
PHASE_MODEL_RE = re.compile(r"^(?:Automata[\s_-]*|A)(?P<idx>\d+)(?:_phases?.*)?$", re.IGNORECASE)
BASELINE_SCENARIO_SUFFIX_RE = re.compile(r"_(?:-?\d+(?:\.\d+)?_){2}-?\d+(?:\.\d+)?$")
AUTOMATA_SCENARIO_SUFFIX_RE = re.compile(r"_20s$", re.IGNORECASE)


def say(message: str) -> None:
    print(message, flush=True)


# =============================================================================
# PATH / NAME HELPERS (directory-layout resolution only; no metric calculations)
# =============================================================================
def slug(text: str, max_len: int = 140) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")
    return text[:max_len] or "unnamed"


def canonical_scenario(folder_name: str, exec_type: str) -> str:
    pattern = AUTOMATA_SCENARIO_SUFFIX_RE if exec_type == TYPE_AUTOMATA else BASELINE_SCENARIO_SUFFIX_RE
    return pattern.sub("", folder_name)


def iteration_id(controller_path: Path, run_idx: int, n_runs: int) -> str:
    stem = re.sub(r"_?CONTROLLER\.json$", "", controller_path.name, flags=re.IGNORECASE)
    return stem if n_runs <= 1 else f"{stem}_run{run_idx:02d}"


def matching_device_path(controller_path: Path) -> Path:
    name = re.sub(r"CONTROLLER\.json$", "DEVICE.json", controller_path.name, flags=re.IGNORECASE)
    return controller_path.with_name(name)


def classify_path(path: Path, root: Path) -> Optional[Tuple[str, Path, Path, Optional[Path]]]:
    """
    Classify a CONTROLLER.json path into:
      (exec_type, scenario_dir, container_dir, model_dir)
    where `container_dir` is the target folder for Baseline runs or the model folder for Automata runs.
    """
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return None

    if TYPE_BASELINE in parts:
        i = parts.index(TYPE_BASELINE)
        if len(parts) < i + 4:
            return None
        return TYPE_BASELINE, root.joinpath(*parts[: i + 3]), root.joinpath(*parts[: i + 2]), None

    auto_root = next(
        (p for p in parts if p.startswith(TYPE_AUTOMATA) or p == EVALUATION_LOGS_DIR),
        None,
    )
    if auto_root is not None:
        i = parts.index(auto_root)
        if len(parts) < i + 4:
            return None
        model_dir = root.joinpath(*parts[: i + 2])
        return TYPE_AUTOMATA, root.joinpath(*parts[: i + 3]), model_dir, model_dir

    # Support pointing `root_dir` directly at `Evaluation_Logs/` (<Model>/<Scenario>/<File>)
    if len(parts) >= 3 and PHASE_MODEL_RE.match(parts[0]):
        model_dir = root / parts[0]
        scenario_dir = root / parts[0] / parts[1]
        return TYPE_AUTOMATA, scenario_dir, model_dir, model_dir

    return None


def discover_controller_files(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*.json") if re.search(r"CONTROLLER\.json$", p.name, re.IGNORECASE))


def model_sort_key(name: str) -> Tuple[int, str]:
    if name == BASELINE_MODEL:
        return (-1, name)
    m = PHASE_MODEL_RE.match(name)
    if m:
        return (int(m.group("idx")), name)
    return (9999, name)


def short_model_label(name: str) -> str:
    return "Baseline" if name == BASELINE_MODEL else name


# =============================================================================
# DATA CONTAINERS
# =============================================================================
@dataclass(frozen=True)
class RunRecord:
    exec_type: str
    scenario: str
    target: str          # etl.TargetConfig.label
    model: str
    origin: str
    result: etl.RunResult

    def csv_row(self) -> Dict[str, Any]:
        row = dict(zip(ID_COLUMNS, [self.exec_type, self.scenario, self.target, self.model, self.origin]))
        row.update({COLUMN_OF[k]: self.result.metrics[k] for k in etl.METRIC_KEYS})
        return row


# (scenario, target) -> model -> runs
Groups = Dict[Tuple[str, str], Dict[str, List[RunRecord]]]


def group_records(records: List[RunRecord]) -> Groups:
    groups: Groups = defaultdict(lambda: defaultdict(list))
    for rec in records:
        groups[(rec.scenario, rec.target)][rec.model].append(rec)
    return groups


def results_of(records: List[RunRecord]) -> List[etl.RunResult]:
    return [r.result for r in records]


# =============================================================================
# LOADING (delegates parsing and metrics to mtip_log_etl)
# =============================================================================
def record_skip(errors: List[Dict[str, str]], path: Path, stage: str, exc: Exception, detail: str = "") -> None:
    errors.append({
        "File": str(path),
        "Stage": stage,
        "Error": f"{type(exc).__name__}: {exc}",
        "Detail": detail,
    })
    say(f"[SKIPPED] {path} [{stage}] -> {type(exc).__name__}: {exc}")


def process_all(root: Path) -> Tuple[List[RunRecord], List[Dict[str, str]]]:
    records: List[RunRecord] = []
    errors: List[Dict[str, str]] = []
    files = discover_controller_files(root)
    say(f"Found {len(files)} CONTROLLER.json files")

    for idx, controller_path in enumerate(files, 1):
        classification = classify_path(controller_path, root)
        if classification is None:
            say(f"[IGNORED] outside expected folder layout: {controller_path}")
            continue

        exec_type, scenario_dir, container_dir, model_dir = classification
        scenario = canonical_scenario(scenario_dir.name, exec_type)
        if IGNORE_EXTREME_CHAOS and scenario in IGNORED_SCENARIOS:
            say(f"[IGNORED BY CONFIG] {controller_path}")
            continue

        static_target: Optional[etl.TargetConfig] = None
        if exec_type == TYPE_BASELINE:
            model_name = BASELINE_MODEL
            try:
                static_target = etl.target_from_label(container_dir.name, source="folder")
            except ValueError as exc:
                record_skip(errors, controller_path, "target_baseline", exc)
                continue
        else:
            model_name = (model_dir or container_dir).name

        device_path = matching_device_path(controller_path)
        if not device_path.exists():
            record_skip(errors, controller_path, "device_pairing",
                        FileNotFoundError(f"missing sibling DEVICE file: {device_path.name}"))
            continue

        try:
            controller_runs = etl.split_into_runs(etl.load_snapshots(str(controller_path)))
        except Exception as exc:
            record_skip(errors, controller_path, "read_controller", exc)
            continue
        try:
            device_runs = etl.split_into_runs(etl.load_snapshots(str(device_path)))
        except Exception as exc:
            record_skip(errors, device_path, "read_device", exc)
            continue

        if not controller_runs:
            record_skip(errors, controller_path, "split_runs", ValueError("file has no runs"))
            continue
        if len(controller_runs) != len(device_runs):
            record_skip(errors, controller_path, "run_pairing",
                        ValueError(f"run count differs: CONTROLLER={len(controller_runs)}, "
                                   f"DEVICE={len(device_runs)}"))
            continue

        for run_idx, (c_run, d_run) in enumerate(zip(controller_runs, device_runs)):
            origin = iteration_id(controller_path, run_idx, len(controller_runs))
            try:
                result = etl.process_run_pair(c_run, d_run, fallback_path=str(controller_path),
                                              target=static_target)
            except Exception as exc:
                record_skip(errors, controller_path, f"run_{run_idx}", exc,
                            detail=traceback.format_exc(limit=2))
                continue
            records.append(RunRecord(exec_type, scenario, result.target.label, model_name, origin, result))

        if idx % 50 == 0 or idx == len(files):
            say(f"Processed {idx}/{len(files)} CONTROLLER files")
    return records, errors


# =============================================================================
# COMPARATIVE REPORT (text formatting only; every number comes from mtip_log_etl)
# =============================================================================
def _f(value: Any, nd: int = 2, sign: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:+.{nd}f}" if sign else f"{value:.{nd}f}"


def _target_status(vt: Dict[str, Any]) -> str:
    missed = [n for n, ok in (("rel", vt["reliability_met"]), ("waste", vt["waste_met"])) if ok is False]
    if any(v is None for v in (vt["reliability_met"], vt["waste_met"])):
        return "n/a"
    return "MET" if not missed else "MISSED:" + "+".join(missed)


def _table(headers: List[str], rows: List[List[str]], indent: str = "  ") -> List[str]:
    widths = [max(len(str(c)) for c in col) for col in zip(headers, *rows)] if rows else [len(h) for h in headers]

    def line(cells: List[str]) -> str:
        return indent + "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                                  for i, (c, w) in enumerate(zip(cells, widths)))

    rule = indent + "  ".join("-" * w for w in widths)
    return [line(headers), rule] + [line(r) for r in rows]


def build_report(groups: Groups, n_skipped: int) -> str:
    out: List[str] = [
        "COMPARATIVE ANALYSIS: Without Automata vs With Automata",
        "=" * 80,
        "Definitions",
        "  Rel final %   ACK_ON_TIME + ACK_DUPLICATE over all packets of the run (controller egress, final status per seq)",
        "  Waste final % ACK_DUPLICATE over all packets of the run (device ingress, final status per seq)",
        "  Compliance %  share of distinct device samples whose rolling reliability (last 100 packets) >= target",
        "  Rel gap       Rel final - target reliability   (>= 0 is good)",
        "  Waste gap     Waste final - target waste       (<= 0 is good)",
        "  Samples       device points where the window changed / all device points",
        "  d vs base     model mean - baseline mean",
    ]

    for (scenario, target), by_model in sorted(groups.items()):
        tgt = next(iter(by_model.values()))[0].result.target
        baseline = by_model.get(BASELINE_MODEL)
        base_results = results_of(baseline) if baseline else None
        automata = [m for m in by_model if m != BASELINE_MODEL]
        ranking = etl.rank_models({m: results_of(by_model[m]) for m in automata}, len(automata))
        rank_of = {m: i + 1 for i, m in enumerate(ranking)}
        ordered = ([BASELINE_MODEL] if baseline else []) + sorted(automata, key=lambda m: rank_of[m])

        out += ["", "=" * 80,
                f"SCENARIO: {scenario}   TARGET: {target}   "
                f"(reliability >= {tgt.reliability:.1f}%, waste <= {tgt.waste:.1f}%)",
                "=" * 80, "", "Summary (means over logs; automata ranked best first)"]

        rows = []
        for model in ordered:
            cmp = etl.compare_groups(results_of(by_model[model]), tgt, base_results)
            c, d = cmp.candidate, cmp.deltas
            is_base = model == BASELINE_MODEL
            rows.append([
                short_model_label(model), "-" if is_base else str(rank_of[model]), str(c["reliability_final"].n),
                _f(c["reliability_final"].mean), _f(c["waste_final"].mean),
                _f(c["reliability_compliance"].mean), _f(c["sublinks_avg"].mean),
                "-" if is_base or not d else _f(d["reliability_final"], sign=True),
                "-" if is_base or not d else _f(d["waste_final"], sign=True),
                "-" if is_base or not d else _f(d["reliability_compliance"], sign=True),
                {None: "n/a", True: "yes", False: "NO"}[cmp.reliability_target_met],
                {None: "n/a", True: "yes", False: "NO"}[cmp.waste_target_met],
            ])
        out += _table(["Model", "Rank", "Logs", "Rel %", "Waste %", "Compl %", "Sublinks",
                       "d Rel", "d Waste", "d Compl", "Rel ok", "Waste ok"], rows)

        for model in ordered:
            runs = sorted(by_model[model], key=lambda r: r.origin)
            kind = runs[0].exec_type
            out += ["", f"Model: {short_model_label(model)}  ({kind}"
                        f"{'' if model == BASELINE_MODEL else ', ' + model})  -  {len(runs)} log(s)"]
            rows = []
            for rec in runs:
                m, r = rec.result.metrics, rec.result
                vt = etl.run_vs_target(r)
                rows.append([
                    rec.origin, _f(m["reliability_final"]), _f(m["waste_final"]),
                    _f(m["reliability_compliance"]), _f(m["sublinks_avg"]),
                    _f(vt["reliability_gap"], sign=True), _f(vt["waste_gap"], sign=True),
                    _target_status(vt), str(r.n_packets), f"{r.n_window_updates}/{r.n_points}",
                ])
            st = etl.aggregate_metrics(results_of(runs))
            rows.append(["MEAN", _f(st["reliability_final"].mean), _f(st["waste_final"].mean),
                         _f(st["reliability_compliance"].mean), _f(st["sublinks_avg"].mean),
                         "", "", "", "", ""])
            rows.append(["STD", _f(st["reliability_final"].std), _f(st["waste_final"].std),
                         _f(st["reliability_compliance"].std), _f(st["sublinks_avg"].std),
                         "", "", "", "", ""])
            out += _table(["Log", "Rel %", "Waste %", "Compl %", "Sublinks", "Rel gap", "Waste gap",
                           "Target", "Packets", "Samples"], rows)

    if n_skipped:
        out += ["", "=" * 80, f"{n_skipped} log(s)/run(s) were skipped: see skipped_runs_errors.csv"]
    return "\n".join(out) + "\n"


# =============================================================================
# CSV OUTPUT
# =============================================================================
def _csv_value(v: Any) -> Any:
    return "" if isinstance(v, float) and math.isnan(v) else v


def write_csv(path: Path, columns: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _csv_value(row.get(c, "")) for c in columns})


def aggregate_rows(groups: Groups) -> List[Dict[str, Any]]:
    rows = []
    for (scenario, target), by_model in sorted(groups.items()):
        for model in sorted(by_model, key=model_sort_key):
            stats = etl.aggregate_metrics(results_of(by_model[model]))
            row: Dict[str, Any] = {
                "Scenario": scenario,
                "Target_Config": target,
                "Model": model,
                "Num_Runs": len(by_model[model]),
            }
            for key in etl.METRIC_KEYS:
                s = stats[key]
                row[COLUMN_OF[key]] = "N/A" if s.n == 0 else f"{s.mean:.3f} ± {s.std:.3f}"
            rows.append(row)
    return rows


# =============================================================================
# DIAGNOSTIC FIGURES (OPTIONAL)
# =============================================================================
def _load_plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import colorcet as cc
        palette = list(cc.glasbey)
    except ImportError:  # pragma: no cover
        palette = (
            [c for c in plt.get_cmap("tab10").colors if c != (0.4980392156862745,) * 3 and c[0] != c[1]]
            + list(plt.get_cmap("tab20b").colors)
            + list(plt.get_cmap("tab20c").colors)
        )
    return plt, palette


def _plot_band(ax: Any, runs: List[RunRecord], series: str, label: str, color: Optional[Any] = None,
               linestyle: str = "-") -> bool:
    band = etl.band_for(results_of(runs), series)
    if band is None:
        return False
    line, = ax.plot(band.grid, band.mean, linewidth=1.8, linestyle=linestyle, label=label, color=color)
    ax.fill_between(band.grid, band.lo, band.hi, alpha=0.12, color=line.get_color())
    return True


def plot_boxplots(plt: Any, by_model: Dict[str, List[RunRecord]], scenario: str, target: str, out_dir: Path) -> Path:
    models = sorted(by_model, key=model_sort_key)
    fig, axes = plt.subplots(2, 1, figsize=(max(14, 0.65 * len(models)), 11), constrained_layout=True)
    specs = [
        ("reliability_final", "Real Reliability Final (%)"),
        ("waste_final", "Real Resource Waste Final (%)"),
    ]
    labels = [short_model_label(m) for m in models]

    for ax, (metric, ylabel) in zip(axes, specs):
        data = [etl.samples(results_of(by_model[m]), metric) for m in models]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks(range(1, len(models) + 1))
        ax.set_xticklabels(labels, rotation=55, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_title(f"Metric Distribution Comparison\n{scenario} | {target}")
    axes[1].set_xlabel("Model (Baseline vs. Cumulative Learned Automata)")
    out_path = out_dir / f"boxplots__{slug(scenario)}__{slug(target)}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_temporal(plt: Any, palette: List[Any], by_model: Dict[str, List[RunRecord]], scenario: str, target: str,
                  out_dir: Path, top_k: int, all_models: bool, cumulative: bool = False) -> Optional[Path]:
    """cumulative=False: rolling-window series. cumulative=True: cumulative series from run start."""
    rel_series, waste_series = ("reliability_cum", "waste_cum") if cumulative else ("reliability", "waste")
    automata = sorted((m for m in by_model if m != BASELINE_MODEL), key=model_sort_key)
    if not all_models:
        automata = etl.rank_models({m: results_of(by_model[m]) for m in automata}, top_k)
    selected = ([BASELINE_MODEL] if BASELINE_MODEL in by_model else []) + automata
    if not selected:
        return None

    colors = {m: palette[i % len(palette)] for i, m in enumerate(automata)}
    colors[BASELINE_MODEL] = "#7f7f7f"   # neutral grey; black is reserved for targets

    fig, axes = plt.subplots(4, 1, figsize=(15, 16), constrained_layout=True)
    ax_rel, ax_waste, ax_sub, ax_thresh = axes

    for model in selected:
        runs, label, color = by_model[model], short_model_label(model), colors[model]
        _plot_band(ax_rel, runs, rel_series, label, color)
        _plot_band(ax_waste, runs, waste_series, label, color)
        _plot_band(ax_sub, runs, "sublinks", label, color)

    thresh_models = automata if all_models else automata[:max(1, top_k // 3)]
    for model in thresh_models:
        runs, label, color = by_model[model], short_model_label(model), colors[model]
        _plot_band(ax_thresh, runs, "dup_threshold", f"{label} - Dup Thresh", color, "-")
        _plot_band(ax_thresh, runs, "latency_weight", f"{label} - Lat Weight", color, ":")
        _plot_band(ax_thresh, runs, "losslate_threshold", f"{label} - Loss Thresh", color, "--")

    target_runs = by_model.get(BASELINE_MODEL) or by_model[selected[0]]
    has_rel = _plot_band(ax_rel, target_runs, "target_reliability", "Target Reliability", "black", "--")
    has_waste = _plot_band(ax_waste, target_runs, "target_waste", "Target Resource Waste", "black", "--")
    try:
        cfg = etl.target_from_label(target)
        if not has_rel:
            ax_rel.axhline(cfg.reliability, color="black", linestyle="--", linewidth=1.5,
                           label=f"Target Rel ({cfg.reliability:.1f}%)")
        if not has_waste:
            ax_waste.axhline(cfg.waste, color="black", linestyle="--", linewidth=1.5,
                             label=f"Target Waste ({cfg.waste:.1f}%)")
    except ValueError:
        pass

    ax_rel.set_ylabel("Reliability (%)")
    ax_waste.set_ylabel("Resource Waste (%)")
    ax_sub.set_ylabel("Active Sublinks")
    ax_thresh.set_ylabel("Parameter Value")
    ax_thresh.set_xlabel("Elapsed Time (s)")
    scope = "All automata" if all_models else f"Top {len(automata)} automata"
    kind = "cumulative (from start)" if cumulative else "(rolling window)"
    ax_rel.set_title(f"Mean temporal evolution {kind} with min/max envelope\n{scenario} | {target} ({scope})")
    ax_waste.set_title("Real Resource Waste vs. Target")
    ax_sub.set_title("Active Sublinks")
    ax_thresh.set_title(f"Scheduling Thresholds ({'All' if all_models else f'Top {len(thresh_models)}'} automata)")
    for ax in axes:
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=7 if len(selected) > 10 else 8)
    ax_rel.set_ylim(0, 100)
    ax_waste.set_ylim(0, 100)

    suffix = f"{'_all' if all_models else ''}{'_cumulative' if cumulative else ''}"
    out_path = out_dir / f"temporal__{slug(scenario)}__{slug(target)}{suffix}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_figures(groups: Groups, out_dir: Path, top_k: int, all_models: bool) -> None:
    plt, palette = _load_plotting()
    out_dir.mkdir(parents=True, exist_ok=True)
    for (scenario, target), by_model in sorted(groups.items()):
        n_auto = sum(1 for m in by_model if m != BASELINE_MODEL)
        if n_auto == 0:
            say(f"[FIG SKIPPED] {scenario} | {target}: no 'With Automata' runs")
            continue
        say(f"[FIG] {scenario} | {target} (automata: {n_auto}, baseline: {BASELINE_MODEL in by_model})")
        try:
            plot_boxplots(plt, by_model, scenario, target, out_dir)
            plot_temporal(plt, palette, by_model, scenario, target, out_dir, top_k, all_models)
            plot_temporal(plt, palette, by_model, scenario, target, out_dir, top_k, all_models, cumulative=True)
        except Exception as exc:
            plt.close("all")
            say(f"[FIG ERROR] {scenario} | {target}: {type(exc).__name__}: {exc}")


# =============================================================================
# MAIN
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare Baseline ('Without Automata') vs. AutomAdapt ('With Automata') MTIP packet logs."
    )
    p.add_argument("root_dir", type=Path,
                   help="Root folder containing 'Without Automata' and 'With Automata' (or 'Evaluation_Logs')")
    p.add_argument("--output-dir", type=Path, default=Path("results"),
                   help="Output directory for CSVs, text report, and optional figures (default: results)")
    p.add_argument("--top-k", type=int, default=10,
                   help="Number of top-ranked automata to display in temporal plots (default: 10)")
    p.add_argument("--all-models", "-a", action="store_true",
                   help="Plot all automata instead of only the top-k")
    p.add_argument("--no-figures", action="store_true",
                   help="Skip generating PNG plots under comparative_figures/ (fast tabular export)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if not root.is_dir():
        print(f"ERROR: root_dir is not a directory: {root}", file=sys.stderr)
        return 2
    if args.top_k < 1:
        print("ERROR: --top-k must be >= 1", file=sys.stderr)
        return 2

    output.mkdir(parents=True, exist_ok=True)
    say(f"Logs root: {root}\nOutput:    {output}")

    records, errors = process_all(root)
    groups = group_records(records)

    csv_path = output / "packet_level_runs.csv"
    summary_path = output / "aggregated_model_comparison.csv"
    error_path = output / "skipped_runs_errors.csv"
    report_path = output / "comparative_analysis_report.txt"

    write_csv(csv_path, EXECUTION_COLUMNS, [r.csv_row() for r in records])
    write_csv(summary_path, GROUP_COLUMNS + ["Num_Runs"] + [COLUMN_OF[k] for k in etl.METRIC_KEYS],
              aggregate_rows(groups))
    report_path.write_text(build_report(groups, len(errors)), encoding="utf-8")
    if errors:
        write_csv(error_path, ERROR_COLUMNS, errors)
    elif error_path.exists():
        error_path.unlink()

    if not args.no_figures:
        generate_figures(groups, output / "comparative_figures", args.top_k, args.all_models)

    say("\n=== SUMMARY ===")
    say(f"Valid runs: {len(records)}   Skipped: {len(errors)}")
    for exec_type, n in Counter(r.exec_type for r in records).items():
        say(f"  {exec_type}: {n}")
    say(f"Report:  {report_path}")
    say(f"CSV:     {csv_path}")
    say(f"Summary: {summary_path}")
    if not args.no_figures:
        say(f"Figures: {output / 'comparative_figures'}")
    if errors:
        say(f"Errors:  {error_path}")
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
