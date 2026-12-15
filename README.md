# MTIP-Smart-Scheduling

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25243108.svg)](https://doi.org/10.5281/zenodo.25243108)

Companion source code, cumulative learned automata ($\mathcal{A}_1$--$\mathcal{A}_5$), UGV mobility scenario traces, and online evaluation datasets for *Smart Scheduling for the Multi-connection Tactile Internet Protocol Using Automata Learning*.

---

## Repository Structure

```text
MTIP-Smart-Scheduling/
├── mtip_knowledge.py               # Knowledge base, quality function qty(r, d), abstract automaton <c, q, net>, and Algorithm 1
├── mtip_automadapt.py              # AutomAdapt runtime modules (WindowMonitor, AdaptationEngine, ECO mechanism, cooldown/probation)
├── export_influx_traces.py         # Phase 1: export raw packet & sublink time-series traces from InfluxDB to Parquet
├── build_cumulative_automata.py    # Phase 1: build cumulative learned models A1..A5 across Phases 1..5
├── reproduce_table3_anatomy.py     # Phase 1: compute Table III structural metrics of A1..A5 from models/
├── emulate_mobility_scenario.py    # Phase 2: dynamic 4G / 5G NSA / 5G SA wireless link emulator (Linux tc / Netem)
├── run_closed_loop_evaluation.py   # Phase 2: real-time closed-loop evaluation harness over Mininet + Netem
├── run_target_sweep.py             # Phase 2: batch orchestrator across the 40 evaluated QoS target pairs (L, D)
├── mtip_log_etl.py                 # Post-execution ETL pipeline for paired CONTROLLER.json & DEVICE.json packet logs
├── evaluate_packet_logs.py         # Post-execution evaluator comparing Baseline MTIP vs. AutomAdapt (A1..A5)
├── models/                         # Cumulative learned automata (A1_phase_1.pkl .. A5_phases_1-5.pkl) + manifests
├── scenarios/                      # All 16 UGV triangular-circuit mobility and stop-combination CSV traces
├── results/
│   ├── packet_level_runs.csv               # Packet-level KPIs for all 514 valid runs (370 AutomAdapt + 144 Baseline)
│   ├── aggregated_model_comparison.csv     # Mean ± std packet-level KPIs per (Scenario, Target_Config, Model)
│   ├── comparative_analysis_report.txt     # Per-scenario/target rankings, compliance status, and deltas vs. Baseline
│   └── controller_actions/                 # Online controller decision matrices (results_L<L>_D<D>.csv, 40 target pairs)
├── LICENSE                         # MIT open-source license for AutomAdapt-MTIP scripts, models, and datasets
└── requirements.txt                # Python package dependencies
```

---

## System Architecture & End-to-End File Workflow

Mirroring the two-phase methodology described in Section IV and Figure 8 of the paper, the files in this repository interact across **Phase 1 (Offline Training)**, **Phase 2 (Online Closed-Loop Deployment)**, and **Post-Execution Packet-Level Evaluation** around the shared core library (`mtip_knowledge.py` and `mtip_automadapt.py`):

```mermaid
flowchart TD
    subgraph P1["Phase 1: Offline Training & Model Analysis (Section IV-B)"]
        INF[("InfluxDB\nOffline Campaign Traces")] -->|"export_influx_traces.py"| PARQ["Hourly Parquet Chunks\n(PRO_IN & SBL_IN)"]
        PARQ -->|"build_cumulative_automata.py\n(uses mtip_knowledge.py)"| MODS[("models/\nA1_phase_1.pkl ... A5_phases_1-5.pkl")]
        MODS -->|"reproduce_table3_anatomy.py"| TAB3["Table III\nAutomata Structural Metrics"]
    end

    subgraph P2["Phase 2: Online Closed-Loop Deployment (Section IV-C)"]
        SWEEP["run_target_sweep.py\nQoS Targets (L, D)"] -->|"invokes per target pair"| EVAL["run_closed_loop_evaluation.py\nMininet + AutomAdapt Harness"]
        SCEN[("scenarios/\n16 UGV Mobility CSVs")] -->|"emulate_mobility_scenario.py\n(tc / Netem on 4G, 5G NSA, 5G SA)"| MININET["Live Emulated MTIP Session\n(CONTROLLER_param & DEVICE_param)"]
        EVAL -->|"spawns topology & endpoints"| MININET
        MININET -->|"live JSON KPI streams"| MON["mtip_automadapt.py\nWindowMonitor (100-pkt windows)"]
        MODS -->|"instantiates MTIPAutomaton"| PRED["mtip_knowledge.py + mtip_automadapt.py\nAdaptationEngine & predict() (Algorithm 1)"]
        MON -->|"window KPIs (loss-late, dupRx, sublinks)"| PRED
        PRED -->|"/tmp/mtip_config.txt\n(lt, dt, lw) + cooldown T_cool"| MININET
        EVAL -->|"exports controller summary"| CTRL_RES[("results/controller_actions/\nresults_L*_D*.csv (40 matrices)")]
        MININET -->|"raw CONTROLLER.json & DEVICE.json"| RAW_LOGS[("Raw Packet Logs\n(Evaluation_Logs/ or Zenodo Archive)")]
    end

    subgraph P3["Post-Execution Packet-Level Evaluation (Section IV-C-3, Fig. 9 & Table IV)"]
        RAW_LOGS -->|"mtip_log_etl.py +\nevaluate_packet_logs.py"| PKT_RES[("results/\npacket_level_runs.csv\naggregated_model_comparison.csv\ncomparative_analysis_report.txt")]
    end
```

### How the Modules Connect

1. **Shared Core (`mtip_knowledge.py` & `mtip_automadapt.py`)**:
   - `mtip_knowledge.py` defines the portable `Trace` and `MTIPKnowledge` containers stored inside `models/*.pkl`, the multipath quality function $q = \mathrm{qty}(r, d) = \min(q_r(r), q_d(d))$ (Equation 1 and Table I), the per-sublink signature $\mathit{net}$, the finite-state automaton `MTIPAutomaton` ($\langle c, q, \mathit{net}\rangle$, quality-drift episodes $\mathcal{T}_{qd}$, and cross-configuration records $\mathcal{T}_{cf}$), and the hierarchical contextual lookup in `predict()` (Algorithm 1).
   - `mtip_automadapt.py` implements the runtime loop: `WindowMonitor` correlates live `CONTROLLER` egress and `DEVICE` ingress JSON frames by packet sequence number to close 100-packet windows, while `AdaptationEngine` enforces the post-reconfiguration stability cooldown ($T_{\mathrm{cool}} = 2$), runs the ECO redundancy-reduction mechanism ($T_{\mathrm{eco}} = 4$, probation $= 3$ windows), calls `predict()`, and records unseen states (`Unknown`) and fallback alerts (`Warning`).

2. **Phase 1 Pipeline (`export_influx_traces.py` $\rightarrow$ `build_cumulative_automata.py` $\rightarrow$ `reproduce_table3_anatomy.py`)**:
   - `export_influx_traces.py` downloads the raw packet reception outcomes and sublink telemetry from InfluxDB into Parquet chunks.
   - `build_cumulative_automata.py` aggregates those packet streams into 100-packet `Trace` objects across the five cumulative configuration sets ($\mathcal{P}_1 \dots \mathcal{P}_5$, Table II) and serializes `models/A1_phase_1.pkl` through `models/A5_phases_1-5.pkl` along with `*_metadata.txt` manifests.
   - `reproduce_table3_anatomy.py` loads the five `.pkl` models directly via `mtip_knowledge.py` to output Table III.

3. **Phase 2 Pipeline (`run_target_sweep.py` $\rightarrow$ `run_closed_loop_evaluation.py` $\leftrightarrow$ `emulate_mobility_scenario.py`)**:
   - `run_target_sweep.py` iterates over the application QoS target pairs $(L, D)$ and launches `run_closed_loop_evaluation.py` with the corresponding `TARGET_LOSS` and `TARGET_WASTE` environment variables.
   - For each model $\mathcal{A}_1$--$\mathcal{A}_5$ and mobility scenario, `run_closed_loop_evaluation.py` builds the 3-path Mininet network, runs `emulate_mobility_scenario.py` to dynamically update Netem latency/loss rules from `scenarios/*.csv`, tails the live MTIP JSON logs through `WindowMonitor` and `AdaptationEngine`, writes updated scheduling triplets $(lt, dt, lw)$ atomically to `/tmp/mtip_config.txt`, and saves the runtime decision matrices in `results/controller_actions/results_L<L>_D<D>.csv`.

4. **Post-Execution Packet-Level Evaluation (`mtip_log_etl.py` $\rightarrow$ `evaluate_packet_logs.py`)**:
   - `mtip_log_etl.py` parses paired `CONTROLLER.json` (egress ACK outcomes and active sublinks) and `DEVICE.json` (ingress duplicate reception and rolling 100-packet reliability compliance) logs to compute exact per-packet KPIs, target compliance gaps, deltas against Baseline MTIP, and multi-metric phase rankings.
   - `evaluate_packet_logs.py` traverses raw log directories (`Without Automata/` and `With Automata/`, or `Evaluation_Logs/`) and generates `results/packet_level_runs.csv`, `results/aggregated_model_comparison.csv`, `results/comparative_analysis_report.txt`, and optional diagnostic figures (`comparative_figures/`).

---

## Evaluation Datasets (`results/` & Raw Logs)

- **Included in this repository (`results/`)**:
  - `packet_level_runs.csv` & `aggregated_model_comparison.csv`: Complete packet-level outcomes across the 37 valid QoS target configurations for $\mathcal{A}_1$--$\mathcal{A}_5$ (370 AutomAdapt runs across the single-stop and four-stop scenarios) alongside the 144 Baseline MTIP runs (`Without Automata`, 3 reference targets $\times$ 16 scenarios $\times$ 3 repetitions), backing Section IV-C-3, Figure 9, and Table IV.
  - `comparative_analysis_report.txt`: Detailed per-scenario and per-target breakdown ranking $\mathcal{A}_1$--$\mathcal{A}_5$ against Baseline MTIP.
  - `controller_actions/results_L<L>_D<D>.csv`: Runtime controller telemetry for all 40 evaluated target pairs (100-packet window counts, hierarchical contextual matches `Adapt_A1`/`A2`/`A3`, best-effort/emergency fallbacks `Adapt_B`/`C`, `Adapt_ECO` triggers, `Warnings`, and `Unknown States`).
- **Raw Packet Logs Archive (Zenodo — DOI: [10.5281/zenodo.25243108](https://doi.org/10.5281/zenodo.25243108))**:
  - Because the uncompressed raw `CONTROLLER.json`, `DEVICE.json`, and `Netem.log` traces exceed GitHub repository size limits (~3.7 GB uncompressed; ~196 MB compressed in `MTIP_Smart_Scheduling_Raw_Logs.zip`), the raw execution archive (`With Automata/` and `Without Automata/`) is hosted on Zenodo at [https://doi.org/10.5281/zenodo.25243108](https://doi.org/10.5281/zenodo.25243108) and can be reprocessed directly with `evaluate_packet_logs.py`.

---

## Requirements

- Python 3.9+ (`numpy`, `pandas`, `pyarrow`, `matplotlib`, and `influxdb-client` for offline InfluxDB export):
  ```bash
  pip install -r requirements.txt
  ```
- Note: `mtip_knowledge.py`, `mtip_automadapt.py`, and `reproduce_table3_anatomy.py` use only the Python standard library, so inspecting `models/*.pkl` and reproducing Table III require zero third-party packages.
- Executing live Phase 2 emulations (`run_closed_loop_evaluation.py` and `emulate_mobility_scenario.py`) requires Linux with **Mininet**, **iproute2 (`tc`/`netem`)**, and the **MTIP** `CONTROLLER_param` / `DEVICE_param` binaries (see Section IV-E regarding protocol binary licensing).

---

## Usage

### 1. Reproduce Table III (Automata Anatomy)
```bash
python3 reproduce_table3_anatomy.py --format markdown
```
Use `--format latex` to print the LaTeX table directly.

### 2. Phase 1 — Rebuild Cumulative Models from Raw Exports
```bash
INFLUX_TOKEN=<token> python3 export_influx_traces.py
python3 build_cumulative_automata.py
```

### 3. Phase 2 — Online Closed-Loop Evaluation (Mininet + Netem)
Evaluate a single QoS target configuration $(L, D)$ across $\mathcal{A}_1$--$\mathcal{A}_5$:
```bash
sudo TARGET_LOSS=4.0 TARGET_WASTE=10.0 APP_PROFILE=L4_D10 python3 run_closed_loop_evaluation.py
```

Run the six detailed reference configurations analyzed in Section IV-C (`L4_D10`, `L10_D10`, `L1_D50`, `L2_D5`, `L5_D15`, `L5_D80`) or the full 40-configuration sweep:
```bash
sudo PROFILE_SET=reference python3 run_target_sweep.py
sudo PROFILE_SET=all python3 run_target_sweep.py
```

### 4. Post-Execution Packet-Level Evaluation (Baseline vs. AutomAdapt)
Recompute `results/packet_level_runs.csv`, `results/aggregated_model_comparison.csv`, and `results/comparative_analysis_report.txt` from the Zenodo raw log archive ([10.5281/zenodo.25243108](https://doi.org/10.5281/zenodo.25243108)) or a local `Evaluation_Logs/` directory:
```bash
unzip MTIP_Smart_Scheduling_Raw_Logs.zip -d raw_logs
python3 evaluate_packet_logs.py raw_logs --output-dir results --no-figures
```
Omit `--no-figures` (and optionally pass `--top-k 3` or `--all-models`) to also generate per-scenario boxplots and temporal rolling/cumulative confidence-band figures under `results/comparative_figures/`.
