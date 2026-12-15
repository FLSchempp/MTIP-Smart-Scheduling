#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mtip_log_etl.py
===============
Post-execution packet-level ETL pipeline for MTIP CONTROLLER and DEVICE JSON logs
(Section IV-C, Figure 9, and Table IV).

    load_snapshots -> split_into_runs -> EXTRACT -> TRANSFORM -> (metrics)

Layers (each layer only depends on the ones above it):

    1. LOAD       load_snapshots, split_into_runs     file I/O and run boundaries
    2. EXTRACT    extract_*_record                    JSON dict -> flat record, no maths
    3. TRANSFORM  transform_*_run                     types, time axis, merged ACK state
    4. METRICS    compute_window_metrics              reliability / waste formulas

Metric definitions (over a rolling window of the most recent packets):
    reliability = 100 * (ACK_ON_TIME + ACK_DUPLICATE) / packets_in_window
    waste       = 100 * ACK_DUPLICATE / packets_in_window
ACK_CONTROL packets are control frames (not application data packets) and are excluded from both.

    5. COMPARISON API  process_run_pair, mean_band, rank_models, ...   used by evaluate_packet_logs.py

Each run result also has a "summary": totals and percentages over ALL packets of
the run (final status of each seq) plus the targets. See summarize_statuses().
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("mtip_log_etl")
logger.addHandler(logging.NullHandler())


def configure_logging(level: int = logging.INFO, enabled: bool = True) -> None:
    """Enable, disable or tune the verbosity of this module's logs."""
    logger.setLevel(level)
    logger.disabled = not enabled
    if enabled and not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.NullHandler)
                           for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)


# =============================================================================
# Constants: names as they appear in the JSON files
# =============================================================================

APP_SECTION = "APP_IN: Application preferences"
SCHED_SECTION = "PRO_OUT: Scheduling parameters"
EGRESS_SECTION = "PRO_IN: KPI (egress)"
INGRESS_SECTION = "PRO_IN: KPI (ingress)"

# Scheduler parameters (PRO_OUT). Matching is case/underscore/whitespace-insensitive.
LOSSLATE_KEYS = ("Losslate threshold", "Lossrate threshold")
DUPLICATE_KEYS = ("Duplicate threshold",)
LATENCY_WEIGHT_KEYS = ("Latency weight",)

SEQ_KEY = "Seq num"
EGRESS_STATUS_KEY = "Loss and DupRx (ack)"
INGRESS_STATUS_KEY = "Loss and DupRx (real)"

ACK_ON_TIME = "ACK_ON_TIME"
ACK_DUPLICATE = "ACK_DUPLICATE"
ACK_LATE = "ACK_LATE"
ACK_NOT_RECEIVED = "ACK_NOT_RECEIVED"
ACK_CONTROL = "ACK_CONTROL"

ARRIVED = frozenset({ACK_ON_TIME, ACK_DUPLICATE})


# =============================================================================
# 1. LOAD: file reading and run splitting
# =============================================================================

def load_snapshots(filepath: str) -> List[Dict[str, Any]]:
    """
    Read every JSON object in a file. Supports a JSON list, a single object,
    or several objects one after another (the format the logger produces).
    Raises ValueError if the file contains invalid JSON.
    """
    logger.info("Loading log file: %s", filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    decoder = json.JSONDecoder()
    snapshots: List[Dict[str, Any]] = []
    idx, length = 0, len(content)

    while True:
        while idx < length and content[idx] in " \t\r\n,":
            idx += 1
        if idx >= length:
            break
        try:
            obj, idx = decoder.raw_decode(content, idx)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {filepath} near character {idx}: {e.msg}") from e
        if isinstance(obj, list):
            snapshots.extend(obj)
        else:
            snapshots.append(obj)

    logger.info("Loaded %d snapshots.", len(snapshots))
    return snapshots


def split_into_runs(snapshots: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """A new run starts whenever the timestamp goes backwards."""
    runs: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    prev_t: Optional[float] = None

    for idx, snap in enumerate(snapshots):
        t = extract_time(snap, default=None)
        if t is not None:
            if prev_t is not None and t < prev_t and current:
                logger.info("Timestamp reset at snapshot %d (%s < %s): new run.", idx, t, prev_t)
                runs.append(current)
                current = []
            prev_t = t
        current.append(snap)

    if current:
        runs.append(current)
    logger.info("Detected %d run(s).", len(runs))
    return runs


# =============================================================================
# 2. EXTRACT: JSON dict -> flat record. No maths, no guessing, no fallbacks.
# =============================================================================

def parse_timestamp(raw: Any) -> Optional[float]:
    """'sec:usec' (usec = microseconds) or a plain number -> seconds as float."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        sec, _, usec = raw.strip().partition(":")
        try:
            return float(sec) + (int(usec) / 1e6 if usec else 0.0)
        except ValueError:
            pass
    logger.warning("Could not parse timestamp %r", raw)
    return None


def _first_item(snap: Dict[str, Any], section: str) -> Dict[str, Any]:
    items = snap.get(section)
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return items[0]
    return {}


def _norm_key(key: Any) -> str:
    return re.sub(r"[\s_]+", " ", str(key).strip()).lower()


def _get_ci(d: Dict[str, Any], *names: str) -> Any:
    """Dict lookup ignoring case, underscores and repeated whitespace."""
    wanted = {_norm_key(n) for n in names}
    for k, v in d.items():
        if _norm_key(k) in wanted:
            return v
    return None


def _status_by_seq(snap: Dict[str, Any], section: str, status_key: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for pkt in snap.get(section) or []:
        if isinstance(pkt, dict):
            seq, status = pkt.get(SEQ_KEY), pkt.get(status_key)
            if seq is not None and status is not None:   # seq 0 is valid
                out[seq] = status
    return out


@dataclass(frozen=True)
class ControllerRecord:
    t_abs: Optional[float]
    target_reliability: Any
    target_waste: Any
    sublinks_in_use: Any
    egress: Dict[int, str] = field(default_factory=dict)
    losslate_threshold: Any = None
    dup_threshold: Any = None
    latency_weight: Any = None


@dataclass(frozen=True)
class DeviceRecord:
    t_abs: Optional[float]
    target_reliability: Any
    target_waste: Any
    ingress: Dict[int, str] = field(default_factory=dict)


def extract_time(snap: Dict[str, Any], default: Optional[float] = 0.0) -> Optional[float]:
    t = parse_timestamp(_first_item(snap, APP_SECTION).get("Timestamp"))
    return t if t is not None else default


def extract_controller_record(snap: Dict[str, Any]) -> ControllerRecord:
    app = _first_item(snap, APP_SECTION)
    sched = _first_item(snap, SCHED_SECTION)
    return ControllerRecord(
        t_abs=extract_time(snap, default=None),
        target_reliability=app.get("Target Reliability"),
        target_waste=app.get("Target Resource Waste"),
        sublinks_in_use=sched.get("Sublinks in use"),
        egress=_status_by_seq(snap, EGRESS_SECTION, EGRESS_STATUS_KEY),
        losslate_threshold=_get_ci(sched, *LOSSLATE_KEYS),
        dup_threshold=_get_ci(sched, *DUPLICATE_KEYS),
        latency_weight=_get_ci(sched, *LATENCY_WEIGHT_KEYS),
    )


def extract_device_record(snap: Dict[str, Any]) -> DeviceRecord:
    app = _first_item(snap, APP_SECTION)
    return DeviceRecord(
        t_abs=extract_time(snap, default=None),
        target_reliability=app.get("Target Reliability"),
        target_waste=app.get("Target Resource Waste"),
        ingress=_status_by_seq(snap, INGRESS_SECTION, INGRESS_STATUS_KEY),
    )


# =============================================================================
# 3. TRANSFORM: types, time axis, merged ACK state
# =============================================================================

def to_float(val: Any, default: float = np.nan) -> float:
    """Safe float conversion (accepts numbers and numeric strings)."""
    try:
        f = float(val)
    except (ValueError, TypeError):
        return default
    return default if np.isnan(f) else f


def relative_times(t_abs: Sequence[Optional[float]]) -> List[float]:
    """Seconds since the first valid timestamp; NaN where a timestamp is missing."""
    t0 = next((t for t in t_abs if t is not None), None)
    if t0 is None:
        return [np.nan] * len(t_abs)
    return [np.nan if t is None else t - t0 for t in t_abs]


@dataclass(frozen=True)
class WindowConfig:
    """
    Rolling window for the cumulative metrics.
      mode="count": the `size` most recent packets (highest seq numbers).
      mode="time":  packets first seen in the last `size` seconds.
    """
    mode: str = "count"
    size: float = 100

    def __post_init__(self):
        if self.mode not in ("count", "time"):
            raise ValueError("WindowConfig.mode must be 'count' or 'time'")
        if self.size <= 0:
            raise ValueError("WindowConfig.size must be > 0")


class StatusTracker:
    """
    Merges the sliding KPI windows of successive snapshots into one state per seq.
    The most recent snapshot wins, because a packet's status can still change
    (e.g. ACK_ON_TIME -> ACK_DUPLICATE) while it is inside the logger's window.
    """

    def __init__(self) -> None:
        self.status: Dict[int, str] = {}
        self.counts: Counter = Counter()          # statuses of ALL seqs seen so far
        self._first_seen: Dict[int, float] = {}

    def update(self, t_rel: float, statuses: Dict[int, str]) -> bool:
        """Merge one snapshot. True if it added a seq or changed a status."""
        changed = False
        for seq, st in statuses.items():
            old = self.status.get(seq)
            if old != st:
                changed = True
                if old is not None:
                    self.counts[old] -= 1
                self.counts[st] += 1
            self.status[seq] = st
            self._first_seen.setdefault(seq, t_rel)
        return changed

    def window(self, t_rel: float, cfg: WindowConfig) -> List[str]:
        if cfg.mode == "count":
            seqs = sorted(self.status)[-int(cfg.size):]
        else:
            seqs = [s for s in self.status if self._first_seen[s] >= t_rel - cfg.size]
        return [self.status[s] for s in seqs]


def transform_controller_run(records: Sequence[ControllerRecord]) -> Dict[str, Any]:
    secs = relative_times([r.t_abs for r in records])
    tracker = StatusTracker()
    history = []
    for r, t in zip(records, secs):
        tracker.update(t, r.egress)
        if r.egress:
            history.append(dict(r.egress))
    target_rel = [to_float(r.target_reliability) for r in records]
    target_waste = [to_float(r.target_waste) for r in records]
    return {
        "secs": secs,
        "target_reliability": target_rel,
        "target_waste": target_waste,
        "sublinks_in_use": [to_float(r.sublinks_in_use) for r in records],
        "losslate_threshold": [to_float(r.losslate_threshold) for r in records],
        "dup_threshold": [to_float(r.dup_threshold) for r in records],
        "latency_weight": [to_float(r.latency_weight) for r in records],
        "last_status": dict(tracker.status),
        "status_history": history,
        "summary": build_run_summary(tracker.status, _last(target_rel), _last(target_waste)),
    }


def transform_device_run(records: Sequence[DeviceRecord],
                         window: Optional[WindowConfig] = None) -> Dict[str, Any]:
    window = window or WindowConfig()
    secs = relative_times([r.t_abs for r in records])
    tracker = StatusTracker()
    rel, waste, window_changed = [], [], []
    rel_all, waste_all = [], []          # from the start of the run, all packets seen so far

    for r, t in zip(records, secs):
        window_changed.append(tracker.update(t, r.ingress))
        rel_i, waste_i = compute_window_metrics(tracker.window(t, window))
        rel.append(rel_i)
        waste.append(waste_i)
        so_far = summarize_counts(tracker.counts)
        rel_all.append(so_far["arrived"]["pct"])
        waste_all.append(so_far["waste_pct"])

    return {
        "secs": secs,
        "reliability_cumulative": np.array(rel, dtype=float),
        "waste_cumulative": np.array(waste, dtype=float),
        # NOTE: the two "*_cumulative" keys above are the ROLLING window; these are
        # the true cumulative-from-start curves (all packets seen so far).
        "reliability_from_start": np.array(rel_all, dtype=float),
        "waste_from_start": np.array(waste_all, dtype=float),
        "target_reliability": [to_float(r.target_reliability) for r in records],
        "target_waste": [to_float(r.target_waste) for r in records],
        "window_changed": window_changed,   # False = snapshot brought no new/changed packet (repeated point)
        "deduplicated_ingress": [
            {SEQ_KEY: seq, INGRESS_STATUS_KEY: st} for seq, st in sorted(tracker.status.items())
        ],
        "summary": build_run_summary(
            tracker.status,
            _last([to_float(r.target_reliability) for r in records]),
            _last([to_float(r.target_waste) for r in records]),
        ),
    }


# =============================================================================
# 4. METRICS: the formulas, in one place
# =============================================================================

def summarize_counts(counts: Mapping[str, int]) -> Dict[str, Any]:
    """
    Counts and percentages from {status: count} (ACK_CONTROL excluded).

        on_time    ACK_ON_TIME
        duplicated ACK_DUPLICATE
        arrived    on_time + duplicated          (its pct is the reliability)
        late       ACK_LATE
        loss       ACK_NOT_RECEIVED
        waste_pct  = duplicated pct

    Percentages are relative to `total` and are NaN when there is no data.
    Any status not listed above is reported in `other`, so nothing is silently lost.
    """
    c = Counter({k: v for k, v in counts.items() if k != ACK_CONTROL and v > 0})
    total = sum(c.values())

    def item(count: int) -> Dict[str, float]:
        return {"count": count, "pct": 100.0 * count / total if total else np.nan}

    known = {ACK_ON_TIME, ACK_DUPLICATE, ACK_LATE, ACK_NOT_RECEIVED}
    duplicated = item(c[ACK_DUPLICATE])
    return {
        "total": total,
        "on_time": item(c[ACK_ON_TIME]),
        "duplicated": duplicated,
        "arrived": item(c[ACK_ON_TIME] + c[ACK_DUPLICATE]),
        "late": item(c[ACK_LATE]),
        "loss": item(c[ACK_NOT_RECEIVED]),
        "waste_pct": duplicated["pct"],
        "other": {st: n for st, n in c.items() if st not in known},
    }


def summarize_statuses(statuses: Sequence[str]) -> Dict[str, Any]:
    """Same as summarize_counts, from a list of statuses."""
    return summarize_counts(Counter(statuses))


def compute_window_metrics(statuses: Sequence[str]) -> Tuple[float, float]:
    """(reliability %, waste %) for a list of ACK statuses. NaN if there is no data."""
    summary = summarize_statuses(statuses)
    return summary["arrived"]["pct"], summary["waste_pct"]


def _last(values: Sequence[float]) -> float:
    return values[-1] if len(values) else np.nan


def build_run_summary(final_statuses: Dict[int, str],
                      target_reliability: float, target_waste: float) -> Dict[str, Any]:
    """Run-level totals over the final state of every seq, plus the targets."""
    summary = summarize_statuses(list(final_statuses.values()))
    summary["target_reliability"] = target_reliability
    summary["target_waste"] = target_waste
    return summary


# =============================================================================
# Public entry points
# =============================================================================

def process_controller_file(path: str) -> List[Dict[str, Any]]:
    """One result dict per run."""
    return [extract_run(run) for run in split_into_runs(load_snapshots(path))]


def process_device_file(path: str, window: Optional[WindowConfig] = None) -> List[Dict[str, Any]]:
    """One result dict per run."""
    return [extract_device_metrics(run, window) for run in split_into_runs(load_snapshots(path))]


# Wrappers that keep the old names working.
def extract_run(controller_run: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return transform_controller_run([extract_controller_record(s) for s in controller_run])


def extract_device_metrics(device_run: Sequence[Dict[str, Any]],
                           window: Optional[WindowConfig] = None) -> Dict[str, Any]:
    return transform_device_run([extract_device_record(s) for s in device_run], window)


# =============================================================================
# 5. COMPARISON API: precomputed run comparisons and temporal bands
# =============================================================================
# evaluate_packet_logs.py performs no arithmetic on data: it calls the functions
# below and handles directory discovery, CSV/report export, and plotting.

# Flat per-run metrics (keys of RunResult.metrics).
METRIC_KEYS = (
    "reliability_final",        # % ON_TIME + DUPLICATE over final status per seq
    "reliability_compliance",   # % of device samples with reliability >= target
    "waste_final",              # % ACK_DUPLICATE over the whole run (device ingress, final status per seq)
    "ack_on_time",
    "ack_late",
    "ack_duplicate",
    "ack_not_received",
    "sublinks_avg",
)

# Time series (keys of RunResult.series). Each one is (t_seconds, values).
# reliability / waste: rolling window (last N packets). *_cum: from the start of the run.
DEVICE_SERIES = ("reliability", "waste", "reliability_cum", "waste_cum",
                 "target_reliability", "target_waste")
CONTROLLER_SERIES = ("sublinks", "dup_threshold", "latency_weight", "losslate_threshold")
SERIES_KEYS = DEVICE_SERIES + CONTROLLER_SERIES
STEP_SERIES = frozenset({"target_reliability", "target_waste", *CONTROLLER_SERIES})

Series = Tuple[np.ndarray, np.ndarray]


def format_number(value: float) -> str:
    """Stable label formatting: 10 -> '10.0', 1.25 -> '1.25'."""
    x = float(value)
    return f"{x:.1f}" if x.is_integer() else f"{x:g}"


def _finite(value: Any) -> Optional[float]:
    f = to_float(value)
    return f if math.isfinite(f) else None


# ---- target configuration ---------------------------------------------------

@dataclass(frozen=True)
class TargetConfig:
    """Target as the loss/duplicate pair used in folder names (L<loss>_D<dup>)."""
    loss: float
    dup: float
    source: str = "unknown"      # where it came from; see infer_target_config()

    @property
    def reliability(self) -> float:
        return 100.0 - self.loss

    @property
    def waste(self) -> float:
        return self.dup

    @property
    def label(self) -> str:
        return f"L{format_number(self.loss)}_D{format_number(self.dup)}"


_LABEL_RE = re.compile(r"L(-?\d+(?:\.\d+)?)_D(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_LOSS_NAMES = {"losslate", "losslate threshold", "losslatethreshold", "loss threshold", "lossrate threshold"}
_DUP_NAMES = {"duplicate", "duplicate threshold", "duplicatethreshold", "dup", "dup threshold"}


def target_from_label(text: str, source: str = "label") -> TargetConfig:
    """'L1.0_D50.0' (folder name, label or path) -> TargetConfig. ValueError if no match."""
    m = _LABEL_RE.search(str(text))
    if not m:
        raise ValueError(f"No L<loss>_D<dup> pattern in {text!r}")
    return TargetConfig(float(m.group(1)), float(m.group(2)), source)


def _pair_from_mapping(mapping: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    loss = dup = None
    for k, v in mapping.items():
        nk = _norm_key(k)
        if loss is None and nk in _LOSS_NAMES:
            loss = _finite(v)
        if dup is None and nk in _DUP_NAMES:
            dup = _finite(v)
    return (loss, dup) if loss is not None and dup is not None else None


def _recursive_pair(obj: Any) -> Optional[Tuple[float, float]]:
    if isinstance(obj, dict):
        pair = _pair_from_mapping(obj)
        if pair:
            return pair
        children: Sequence[Any] = list(obj.values())
    elif isinstance(obj, list):
        children = obj
    else:
        return None
    for child in children:
        pair = _recursive_pair(child)
        if pair:
            return pair
    return None


def infer_target_config(run: Sequence[Dict[str, Any]], fallback_path: Optional[str] = None) -> TargetConfig:
    """
    Target of a CONTROLLER run. First hit wins; `source` tells which rule fired:
      app_explicit  APP_IN has Losslate/Duplicate keys
      app_targets   APP_IN Target Reliability / Target Resource Waste (loss = 100 - reliability)
      recursive     any block of any snapshot has both keys
      scheduler     PRO_OUT scheduling parameters
      path          L<x>_D<y> found in fallback_path
    Raises ValueError if nothing matches.
    """
    for snap in run:
        app = _first_item(snap, APP_SECTION)
        if not app:
            continue
        pair = _pair_from_mapping(app)
        if pair:
            return TargetConfig(pair[0], pair[1], "app_explicit")
        rel, waste = _finite(app.get("Target Reliability")), _finite(app.get("Target Resource Waste"))
        if rel is not None and waste is not None:
            return TargetConfig(100.0 - rel, waste, "app_targets")
    for snap in run:
        pair = _recursive_pair(snap)
        if pair:
            return TargetConfig(pair[0], pair[1], "recursive")
    for snap in run:
        pair = _pair_from_mapping(_first_item(snap, SCHED_SECTION))
        if pair:
            return TargetConfig(pair[0], pair[1], "scheduler")
    if fallback_path and _LABEL_RE.search(str(fallback_path)):
        return target_from_label(fallback_path, source="path")
    raise ValueError("Could not infer target (Losslate/Duplicate) from the JSON")


# ---- sampling helpers -------------------------------------------------------

def step_values_at(query_t: Sequence[float], source_t: Sequence[float], source_y: Sequence[float]) -> np.ndarray:
    """Sample-and-hold: latest source_y whose time <= query_t (first value before the first sample)."""
    qt = np.asarray(query_t, dtype=float)
    st = np.asarray(source_t, dtype=float)
    sy = np.asarray(source_y, dtype=float)
    if qt.size == 0:
        return np.array([], dtype=float)
    n = min(st.size, sy.size)
    st, sy = st[:n], sy[:n]
    ok = np.isfinite(st)
    st, sy = st[ok], sy[ok]
    if st.size == 0:
        return np.full(qt.shape, np.nan)
    order = np.argsort(st, kind="stable")
    st, sy = st[order], sy[order]
    idx = np.clip(np.searchsorted(st, qt, side="right") - 1, 0, len(sy) - 1)
    return sy[idx]


def _last_finite(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr[-1]) if arr.size else np.nan


def _mean_finite(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else np.nan


def _compliance_pct(dev_t, dev_rel, ctrl_t, ctrl_target, use=None) -> float:
    """
    % of device samples whose rolling reliability >= the controller target in force.
    `use` (bool mask) keeps only samples where the window actually changed, so
    snapshots that repeat the previous window do not weigh extra.
    """
    dev_t = np.asarray(dev_t, dtype=float)
    rel = np.asarray(dev_rel, dtype=float)
    if use is not None:
        use = np.asarray(use, dtype=bool)[: rel.size]
        dev_t, rel = dev_t[: use.size][use], rel[: use.size][use]
    target = step_values_at(dev_t, ctrl_t, ctrl_target)
    n = min(rel.size, target.size)
    if n == 0:
        return np.nan
    valid = np.isfinite(rel[:n]) & np.isfinite(target[:n])
    return 100.0 * float(np.mean(rel[:n][valid] >= target[:n][valid])) if valid.any() else np.nan


# ---- one run ----------------------------------------------------------------

@dataclass(frozen=True)
class RunResult:
    target: TargetConfig
    metrics: Dict[str, float]            # keys: METRIC_KEYS
    series: Dict[str, Series]            # keys: SERIES_KEYS
    n_packets: int                       # distinct data seqs seen by the controller
    n_snapshots_controller: int
    n_snapshots_device: int
    duration_s: float                    # last device timestamp, seconds since start
    n_points: int = 0                    # device snapshots (points of the rolling series)
    n_window_updates: int = 0            # of those, how many changed the window (distinct points)
    warnings: Tuple[str, ...] = ()       # data-quality findings, ready to log


def process_run_pair(controller_run: Sequence[Dict[str, Any]],
                     device_run: Sequence[Dict[str, Any]],
                     window: Optional[WindowConfig] = None,
                     fallback_path: Optional[str] = None,
                     target: Optional[TargetConfig] = None) -> RunResult:
    """
    One CONTROLLER run + its DEVICE run -> RunResult (metrics, series, warnings).
    `target` overrides inference (baseline runs know it from the folder name).
    """
    ctrl = extract_run(controller_run)
    dev = extract_device_metrics(device_run, window)
    warnings: List[str] = []

    if target is None:
        target = infer_target_config(controller_run, fallback_path)
        if target.source not in ("app_explicit", "app_targets"):
            warnings.append(f"target inferred from '{target.source}' (no APP_IN target)")

    summary = ctrl["summary"]
    if summary["total"] == 0:
        warnings.append("no data packets in controller egress KPI")
    if summary["other"]:
        warnings.append(f"unknown ACK statuses ignored: {summary['other']}")

    dev_t = np.asarray(dev["secs"], dtype=float)
    ctrl_t = np.asarray(ctrl["secs"], dtype=float)
    dev_rel = np.asarray(dev["reliability_cumulative"], dtype=float)
    dev_waste = np.asarray(dev["waste_cumulative"], dtype=float)
    if dev_rel.size == 0 or not np.isfinite(dev_rel).any():
        warnings.append("device reliability series has no valid points")

    # Device targets, falling back to the controller's when the DEVICE log has none.
    def device_target(key: str) -> np.ndarray:
        own = np.asarray(dev[key], dtype=float)
        if own.size and np.isfinite(own).any():
            return own
        return step_values_at(dev_t, ctrl_t, ctrl[key])

    metrics = {
        "reliability_final": summary["arrived"]["pct"],
        "reliability_compliance": _compliance_pct(dev_t, dev_rel, ctrl_t, ctrl["target_reliability"],
                                                  use=dev["window_changed"]),
        "waste_final": dev["summary"]["waste_pct"],
        "ack_on_time": summary["on_time"]["pct"],
        "ack_late": summary["late"]["pct"],
        "ack_duplicate": summary["duplicated"]["pct"],
        "ack_not_received": summary["loss"]["pct"],
        "sublinks_avg": _mean_finite(ctrl["sublinks_in_use"]),
    }
    series: Dict[str, Series] = {
        "reliability": (dev_t, dev_rel),
        "waste": (dev_t, dev_waste),
        "reliability_cum": (dev_t, np.asarray(dev["reliability_from_start"], dtype=float)),
        "waste_cum": (dev_t, np.asarray(dev["waste_from_start"], dtype=float)),
        "target_reliability": (dev_t, device_target("target_reliability")),
        "target_waste": (dev_t, device_target("target_waste")),
        "sublinks": (ctrl_t, np.asarray(ctrl["sublinks_in_use"], dtype=float)),
        "dup_threshold": (ctrl_t, np.asarray(ctrl["dup_threshold"], dtype=float)),
        "latency_weight": (ctrl_t, np.asarray(ctrl["latency_weight"], dtype=float)),
        "losslate_threshold": (ctrl_t, np.asarray(ctrl["losslate_threshold"], dtype=float)),
    }
    return RunResult(
        target=target,
        metrics=metrics,
        series=series,
        n_packets=summary["total"],
        n_snapshots_controller=len(controller_run),
        n_snapshots_device=len(device_run),
        duration_s=_last_finite(dev_t),
        n_points=len(dev_t),
        n_window_updates=int(sum(dev["window_changed"])),
        warnings=tuple(warnings),
    )


def run_vs_target(run: RunResult) -> Dict[str, Any]:
    """
    Final result of one run against its target.
    gaps are result - target (reliability: >= 0 is good; waste: <= 0 is good).
    *_met is None when the result is missing.
    """
    rel, waste = run.metrics["reliability_final"], run.metrics["waste_final"]
    rel_gap = rel - run.target.reliability
    waste_gap = waste - run.target.waste
    return {
        "reliability_gap": rel_gap,
        "waste_gap": waste_gap,
        "reliability_met": None if math.isnan(rel_gap) else bool(rel_gap >= 0),
        "waste_met": None if math.isnan(waste_gap) else bool(waste_gap <= 0),
    }


# ---- groups of runs ---------------------------------------------------------

@dataclass(frozen=True)
class MetricStats:
    n: int
    mean: float
    std: float          # sample std (ddof=1); 0.0 when n == 1
    min: float
    max: float


def samples(runs: Sequence[RunResult], metric: str) -> List[float]:
    """Finite per-run values of one metric (what a boxplot needs)."""
    vals = [r.metrics[metric] for r in runs]
    return [v for v in vals if math.isfinite(v)]


def aggregate_metrics(runs: Sequence[RunResult]) -> Dict[str, MetricStats]:
    """MetricStats for every METRIC_KEYS entry over a group of runs."""
    out: Dict[str, MetricStats] = {}
    for key in METRIC_KEYS:
        x = np.asarray(samples(runs, key), dtype=float)
        if x.size == 0:
            out[key] = MetricStats(0, np.nan, np.nan, np.nan, np.nan)
        else:
            out[key] = MetricStats(int(x.size), float(x.mean()),
                                   float(x.std(ddof=1)) if x.size > 1 else 0.0,
                                   float(x.min()), float(x.max()))
    return out


@dataclass(frozen=True)
class GroupComparison:
    target: TargetConfig
    candidate: Dict[str, MetricStats]
    baseline: Optional[Dict[str, MetricStats]]
    deltas: Dict[str, float]                    # candidate.mean - baseline.mean; empty without baseline
    reliability_target_met: Optional[bool]      # mean reliability_final >= target reliability
    waste_target_met: Optional[bool]            # mean waste_final <= target waste


def compare_groups(candidate_runs: Sequence[RunResult], target: TargetConfig,
                   baseline_runs: Optional[Sequence[RunResult]] = None) -> GroupComparison:
    """Candidate vs (optional) baseline and vs target. None flags mean 'no data'."""
    cand = aggregate_metrics(candidate_runs)
    base = aggregate_metrics(baseline_runs) if baseline_runs else None
    deltas = {k: cand[k].mean - base[k].mean for k in METRIC_KEYS} if base else {}

    rel, waste = cand["reliability_final"].mean, cand["waste_final"].mean
    return GroupComparison(
        target=target, candidate=cand, baseline=base, deltas=deltas,
        reliability_target_met=None if math.isnan(rel) else bool(rel >= target.reliability),
        waste_target_met=None if math.isnan(waste) else bool(waste <= target.waste),
    )


def rank_models(runs_by_model: Dict[str, Sequence[RunResult]], top_k: int) -> List[str]:
    """
    Best `top_k` models. Rank per metric over per-model means (reliability_final
    desc, reliability_compliance desc, waste_final asc; ties share the lowest
    rank), average the ranks, break ties by reliability then waste then name.
    """
    means = {m: {k: s.mean for k, s in aggregate_metrics(runs).items()} for m, runs in runs_by_model.items()}
    specs = (("reliability_final", True), ("reliability_compliance", True), ("waste_final", False))

    def ranks(key: str, higher_better: bool) -> Dict[str, float]:
        vals = {m: v[key] for m, v in means.items() if math.isfinite(v[key])}
        return {m: 1 + sum((o > v) if higher_better else (o < v) for o in vals.values())
                for m, v in vals.items()}

    per_metric = [ranks(k, hb) for k, hb in specs]

    def sort_key(m: str):
        rs = [r[m] for r in per_metric if m in r]
        score = sum(rs) / len(rs) if rs else math.inf
        rel, waste = means[m]["reliability_final"], means[m]["waste_final"]
        return (score,
                -rel if math.isfinite(rel) else math.inf,
                waste if math.isfinite(waste) else math.inf,
                m)

    return sorted(means, key=sort_key)[:max(0, top_k)]


# ---- temporal bands ---------------------------------------------------------

@dataclass(frozen=True)
class Band:
    grid: np.ndarray
    mean: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    n_runs: int


def mean_band(series_list: Sequence[Series], step: bool = False, max_points: int = 350) -> Optional[Band]:
    """
    Mean and min/max envelope of several runs on a common time grid, truncated
    to the shortest run so every run contributes to every point.
    step=True holds the last value (targets, thresholds); otherwise linear.
    Returns None when no run has valid points.
    """
    cleaned: List[Series] = []
    for t, y in series_list:
        t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
        n = min(t.size, y.size)
        t, y = t[:n], y[:n]
        ok = np.isfinite(t) & np.isfinite(y)
        t, y = t[ok], y[ok]
        if t.size == 0:
            continue
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
        last_of_each_time = np.append(t[1:] != t[:-1], True)     # duplicate times keep the last value
        cleaned.append((t[last_of_each_time], y[last_of_each_time]))
    if not cleaned:
        return None

    end = float(min(t[-1] for t, _ in cleaned))
    grid = np.array([0.0]) if end <= 0 else np.linspace(0.0, end, min(max_points, max(2, int(end) + 1)))

    curves = []
    for t, y in cleaned:
        if step:
            curves.append(step_values_at(grid, t, y))
        else:
            curves.append(np.full_like(grid, y[0]) if t.size == 1 else np.interp(grid, t, y))
    stack = np.vstack(curves)
    return Band(grid, stack.mean(axis=0), stack.min(axis=0), stack.max(axis=0), len(curves))


def band_for(runs: Sequence[RunResult], series_name: str) -> Optional[Band]:
    """mean_band over one named series of a group of runs (step/linear chosen by mtip_log_etl)."""
    if series_name not in SERIES_KEYS:
        raise KeyError(f"Unknown series {series_name!r}; expected one of {SERIES_KEYS}")
    return mean_band([r.series[series_name] for r in runs], step=series_name in STEP_SERIES)
