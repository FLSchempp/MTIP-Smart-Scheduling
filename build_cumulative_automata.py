#!/usr/bin/env python3
"""
Phase 1 — Phased Cumulative Offline Learning (Section IV-B-2, Table II, Figure 8 top):
Processes the raw per-packet and per-sublink Parquet exports from `export_influx_traces.py`
to construct the five cumulative knowledge bases D_1 subset D_2 subset ... subset D_5:

  - models/A1_phase_1.pkl      (6 configs,  P_1)
  - models/A2_phases_1-2.pkl   (12 configs, P_1 U P_2)
  - models/A3_phases_1-3.pkl   (18 configs, P_1 U ... U P_3)
  - models/A4_phases_1-4.pkl   (24 configs, P_1 U ... U P_4)
  - models/A5_phases_1-5.pkl   (30 configs, P_1 U ... U P_5)

Also generates per-model manifest files (`*_metadata.txt`) and `automata_summary_by_profile.csv`.
"""
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd

from mtip_knowledge import (
    DUPLICATE_STATUS,
    LATE_STATUS,
    WINDOW_PACKETS,
    MTIPAutomaton,
    MTIPKnowledge,
    Trace,
    sublink_key,
)

RAW_DIR = sys.argv[1] if len(sys.argv) > 1 else "Influx_PerPacket"
OUTPUT_DIR = os.environ.get("MTIP_MODELS_DIR", "models")
GRANULARITY = os.environ.get("GRANULARITY", "low")
PHASE_FILES = [(k, f"FINAL_df_fase{k}.pkl") for k in range(1, 6)]
LATENCY_NS_PER_MS = 1e6
MAX_SEQ = 20000                # Offline scenario executions transmit at most 14,667 packets

# Six representative QoS target configurations (L, D) analyzed in detail in Section IV-C
PROFILES = {
    "L4_D10": (4, 10),
    "L10_D10": (10, 10),
    "L1_D50": (1, 50),
    "L2_D5": (2, 5),
    "L5_D15": (5, 15),
    "L5_D80": (5, 80),
}

EXEC_RE = re.compile(r"Scenario_(?P<scen>.+)_(?P<latw>\d+)_(?P<dup>\d+)_(?P<loss>\d+)/(?P<rep>\d+)_$")


def model_stem(k):
    """Return canonical filename stem for cumulative phase k in {1..5}."""
    return "A1_phase_1" if k == 1 else f"A{k}_phases_1-{k}"


def parse_execution(name):
    """Parse 'Logs/<run>/Scenario_<scenario>_<LatW>_<Dup>_<Loss>/<rep>_' -> (scenario, (lt, dt, lw), rep)."""
    m = EXEC_RE.search(name)
    if not m:
        return None
    cfg = (int(m["loss"]), int(m["dup"]), int(m["latw"]))
    return m["scen"], cfg, int(m["rep"])


def phase_membership():
    """Map each execution identifier to its exploration phase k in {1..5} (Table II)."""
    membership = {}
    for phase, path in PHASE_FILES:
        execs = pd.read_pickle(path, compression="infer")["Execution"].unique()
        for e in execs:
            membership[e] = phase
    return membership


def read_parts(prefix):
    parts = [pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(RAW_DIR, f"{prefix}_*.parquet")))]
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)


def load_packets():
    """
    Reconstruct the final DEVICE reception status of every packet: one row per (Execution, Seq num).
    In PRO_IN each packet is timestamped at _time = execution_start + Seq_num (microseconds).
    """
    ex = read_parts("ex")
    ex["time"] = pd.to_datetime(ex["_time"], format="ISO8601")
    ex["base"] = ex["time"] - pd.to_timedelta(pd.to_numeric(ex["Seq num"]), unit="us")
    starts = (ex.groupby("Execution")["base"].agg(lambda b: b.mode().iloc[0])
                .rename("base").reset_index().sort_values("base"))

    rx = read_parts("rx")
    rx = pd.DataFrame({
        "time": pd.to_datetime(rx["_time"], format="ISO8601"),
        "ID": pd.to_numeric(rx["ID"], errors="coerce").astype("int32"),
        "status": rx["Loss and DupRx (real)"].astype("category"),
    }).sort_values("time")
    rx = pd.merge_asof(rx, starts, left_on="time", right_on="base", direction="backward")
    rx["seq"] = ((rx["time"] - rx["base"]) // pd.Timedelta(microseconds=1)).astype("int64")
    rx = rx[rx["seq"].between(1, MAX_SEQ)].drop(columns=["time", "base"])
    rx["Execution"] = rx["Execution"].astype("category")

    # Frame ID -> highest Seq num reported in that frame (aligns SBL_IN sublink frames to 100-packet windows)
    frame_seq = rx.groupby(["Execution", "ID"], observed=True)["seq"].max().rename("frame_seq").reset_index()

    # Keep the latest status reported by the DEVICE across overlapping frames
    rx = rx.sort_values(["Execution", "seq", "ID"]).drop_duplicates(["Execution", "seq"], keep="last")
    return rx[["Execution", "seq", "status"]], frame_seq


def load_sublinks(frame_seq):
    parts = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "sbl_*.parquet"))):
        d = pd.read_parquet(path)
        if d.empty:
            continue
        d = d.dropna(subset=["Execution", "Sublink ID"])
        parts.append(pd.DataFrame({
            "Execution": d["Execution"],
            "ID": pd.to_numeric(d["ID"], errors="coerce").astype("int32"),
            "sublink": d["Sublink ID"].map(sublink_key),
            "lat_ms": pd.to_numeric(d["Latency_f"], errors="coerce") / LATENCY_NS_PER_MS,
            "loss": 1.0 - pd.to_numeric(d["Reliability_f"], errors="coerce"),
        }))
    sbl = pd.concat(parts, ignore_index=True)
    sbl["Execution"] = sbl["Execution"].astype("category")
    frame_seq = frame_seq.assign(Execution=frame_seq["Execution"].astype(str))
    sbl = sbl.assign(Execution=sbl["Execution"].astype(str)).merge(frame_seq, on=["Execution", "ID"], how="inner")
    sbl["window"] = (sbl["frame_seq"] - 1) // WINDOW_PACKETS
    sbl = sbl[(sbl["lat_ms"] >= 0) & (sbl["loss"].between(0, 1))]
    return sbl.groupby(["Execution", "window", "sublink"])[["lat_ms", "loss"]].mean()


def window_kpis(packets):
    """
    Compute per-(Execution, window) loss-late (%) and duplicateRx (%) over 100-packet windows.
    Windows with zero received packets during link outages are preserved with 100% loss.
    """
    p = packets.assign(
        window=(packets["seq"] - 1) // WINDOW_PACKETS,
        late=(packets["status"] == LATE_STATUS).astype("int8"),
        duplicated=(packets["status"] == DUPLICATE_STATUS).astype("int8"),
    )
    g = p.groupby(["Execution", "window"], observed=True)
    w = pd.DataFrame({
        "received": g["seq"].size(),
        "late": g["late"].sum(),
        "duplicated": g["duplicated"].sum(),
    }).reset_index()
    w["Execution"] = w["Execution"].astype(str)
    full = [(e, k) for e, last in w.groupby("Execution")["window"].max().items() for k in range(int(last))]
    w = (w.set_index(["Execution", "window"])
          .reindex(pd.MultiIndex.from_tuples(full, names=["Execution", "window"]), fill_value=0)
          .reset_index())
    w["loss"] = 100.0 * (WINDOW_PACKETS - w["received"] + w["late"]) / WINDOW_PACKETS
    w["dup"] = 100.0 * w["duplicated"] / WINDOW_PACKETS
    w["dup_tx"] = np.nan
    return w


def build_traces(windows, sbl, membership):
    traces = {k: [] for k in range(1, 6)}
    skipped = set()
    sbl_by_exec = {e: f for e, f in sbl.reset_index().groupby("Execution")}
    for execution, w in windows.groupby("Execution", sort=False):
        phase = membership.get(execution)
        parsed = parse_execution(execution)
        if phase is None or parsed is None:
            skipped.add(execution)
            continue
        scenario, cfg, rep = parsed
        w = w.sort_values("window")
        first = int(w["window"].iloc[0])
        expected = np.arange(first, first + len(w))
        if not np.array_equal(w["window"].to_numpy(), expected):
            stop = int(np.argmax(w["window"].to_numpy() != expected))
            w = w.iloc[:stop]
        s = sbl_by_exec.get(execution)
        sub = {}
        if s is not None:
            for win, sub_id, lat_ms, loss in zip(s["window"], s["sublink"], s["lat_ms"], s["loss"]):
                sub.setdefault(int(win), {})[sub_id] = (float(lat_ms), float(loss))
        trace = Trace(execution, "offline", scenario=scenario, rep=rep, phase=phase, first_window=first)
        for row in w.itertuples(index=False):
            trace.append(cfg, row.loss, row.dup, row.dup_tx, sub.get(int(row.window)))
        traces[phase].append(trace)
    return traces, skipped


def format_manifest_lines(name, phases_up_to, knowledge, granularity=GRANULARITY):
    """Format human-readable manifest metadata for cumulative model A_k."""
    lines = [
        f"MANIFEST: {name}",
        f"PHASES                 : {', '.join(str(i) for i in range(1, phases_up_to + 1))}",
        f"WINDOW PACKETS         : {knowledge.window_packets}",
        f"TRACES (EXECUTIONS)    : {len(knowledge.traces)}",
        f"SNAPSHOTS (WINDOWS)    : {knowledge.n_windows()}",
        f"CONFIGURATIONS         : {len(knowledge.configs())}",
        f"GRANULARITY            : {granularity}",
        "QTY LEVELS             : +2, +1, 0, -1, -2, -3 (q = min(q_r, q_d); Table I)",
    ]
    summary_rows = []
    for profile, targets in PROFILES.items():
        s = MTIPAutomaton(knowledge, targets, granularity=granularity).summary()
        summary_rows.append({"Model": name, "Profile": profile, **{kk: v for kk, v in s.items() if kk != "targets"}})
        lines.append(
            f"  {profile:<8} states={s['states']:<4} qd_unique={s['qd_unique_transitions']:<5} "
            f"qd_episodes={s['rd_transitions']:<6} cf_records={s['cf_aligned_edges']:<6} "
            f"action_coverage={s['action_coverage_pct']:.1f}% good_share={s['good_share']:.3f}"
        )
    return lines, summary_rows


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    membership = phase_membership()
    print(f"Executions indexed across phase files: {len(membership)}")

    packets, frame_seq = load_packets()
    print(f"Packets: {len(packets)} ({packets['Execution'].nunique()} executions) [{time.perf_counter() - t0:.0f}s]")
    windows = window_kpis(packets)
    sbl = load_sublinks(frame_seq)
    del packets
    traces, skipped = build_traces(windows, sbl, membership)
    print(f"Windows: {len(windows)} | executions outside phase files: {len(skipped)}")
    missing = set(membership) - {t.trace_id for ts in traces.values() for t in ts}
    if missing:
        print(f"Warning: {len(missing)} executions in phase files have no per-packet records in InfluxDB")

    knowledge = MTIPKnowledge(WINDOW_PACKETS)
    rows = []
    for k in range(1, 6):
        for t in traces[k]:
            knowledge.add_trace(t)
        knowledge.description = f"Phases 1-{k}"
        name = model_stem(k)
        knowledge.save(os.path.join(OUTPUT_DIR, f"{name}.pkl"))

        lines, profile_rows = format_manifest_lines(name, k, knowledge, GRANULARITY)
        rows.extend(profile_rows)
        with open(os.path.join(OUTPUT_DIR, f"{name}_metadata.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))

    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "automata_summary_by_profile.csv"), index=False)
    print(f"Completed in {time.perf_counter() - t0:.0f}s -> {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
