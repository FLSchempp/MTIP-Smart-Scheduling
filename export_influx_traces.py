#!/usr/bin/env python3
"""
Phase 1 — Offline Training Data Export (Section IV-B-1, Figure 8 top):
Exports time-stamped per-packet DEVICE reception status (PRO_IN) and per-frame sublink
measurements (SBL_IN) from InfluxDB into resumable hourly Parquet files consumed by
`build_cumulative_automata.py`.

Usage:
  INFLUX_TOKEN=<token> [INFLUX_URL=http://localhost:8086] python3 export_influx_traces.py [workers]
"""
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import pandas as pd
from influxdb_client import InfluxDBClient

INFLUX_URL = os.environ.get("INFLUX_URL", "http://localhost:8086")
INFLUX_ORG = os.environ.get("INFLUX_ORG", "UMA")
INFLUX_BUCKET = os.environ.get("INFLUX_BUCKET", "MTIP")
OUT_DIR = os.environ.get("RAW_PARQUET_DIR", "Influx_PerPacket")

# Offline data-collection campaign time windows in InfluxDB
WINDOWS = [
    ("2026-07-28T12:05:00", "2026-08-03T20:26:00"),
    ("2026-08-04T12:30:00", "2026-08-07T13:11:00"),
]

# In PRO_IN every packet of an execution is timestamped at _time = execution_start + Seq_num (us),
# with one point per reporting frame (ID tag). Only DEVICE reception status is exported per packet ("rx");
# execution identifiers and base timestamps are obtained from each run's initial frame ("ex", ID == "1").
MEAS = {
    "rx": ("PRO_IN: KPI", ["Loss and DupRx (real)"], None),
    "ex": ("PRO_IN: KPI", ["Execution", "Seq num"], "1"),
    "sbl": ("SBL_IN: Sublink status", ["Execution", "Sublink ID", "Latency_f", "Reliability_f"], None),
}


def chunks(hours):
    for a, b in WINDOWS:
        s, e = datetime.fromisoformat(a), datetime.fromisoformat(b)
        while s < e:
            n = min(s + timedelta(hours=hours), e)
            yield s, n
            s = n


def fetch(query_api, kind, s, e):
    path = os.path.join(OUT_DIR, f"{kind}_{s:%Y%m%dT%H%M}.parquet")
    if os.path.exists(path):
        return path, -1, 0
    meas, fields, frame_id = MEAS[kind]
    ff = " or ".join(f'r._field=="{f}"' for f in fields)
    fid = f' and r.ID=="{frame_id}"' if frame_id else ""
    flux_query = (
        f'from(bucket:"{INFLUX_BUCKET}") |> range(start: {s:%Y-%m-%dT%H:%M:%SZ}, stop: {e:%Y-%m-%dT%H:%M:%SZ})\n'
        f' |> filter(fn:(r)=> r._measurement=="{meas}"{fid} and ({ff}))\n'
        f' |> keep(columns:["_time","ID","_field","_value"])'
    )
    t0 = time.time()
    for _ in range(4):
        try:
            raw = query_api.query_raw(flux_query, dialect=None)
            data = raw.data if hasattr(raw, "data") else raw.read()
            break
        except Exception as exc:
            print(f"Retrying {kind} {s}: {exc}", flush=True)
            time.sleep(10)
    else:
        raise RuntimeError(f"Failed to export {kind} for window starting at {s}")

    d = pd.read_csv(io.BytesIO(data), comment="#", usecols=["_time", "ID", "_field", "_value"], dtype=str)
    d = d[d["_field"] != "_field"]  # Filter repeated CSV headers between Flux tables
    if d.empty:
        p = pd.DataFrame(columns=["_time", "ID"] + fields)
    elif len(fields) == 1:
        p = d.rename(columns={"_value": fields[0]}).drop(columns="_field")
    else:
        p = d.pivot_table(index=["_time", "ID"], columns="_field", values="_value", aggfunc="first").reset_index()
        p.columns.name = None
    p.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return path, len(p), time.time() - t0


def main():
    if "INFLUX_TOKEN" not in os.environ:
        print("Error: INFLUX_TOKEN environment variable must be set.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    client = InfluxDBClient(url=INFLUX_URL, token=os.environ["INFLUX_TOKEN"], org=INFLUX_ORG, timeout=600000)
    query_api = client.query_api()

    jobs = [("ex", datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in WINDOWS]
    jobs += [(k, s, e) for s, e in chunks(1) for k in ("rx", "sbl")]
    print(f"Scheduled {len(jobs)} export jobs -> {OUT_DIR}/", flush=True)

    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch, query_api, *j): j for j in jobs}
        for fut in as_completed(futures):
            done += 1
            k, s, _ = futures[fut]
            try:
                _, n_rows, secs = fut.result()
                print(f"[{done}/{len(jobs)}] {k} {s} rows={n_rows} ({secs:.0f}s)", flush=True)
            except Exception as exc:
                print(f"[{done}/{len(jobs)}] FAIL {k} {s}: {exc}", flush=True)
    print("Export completed.", flush=True)


if __name__ == "__main__":
    main()
