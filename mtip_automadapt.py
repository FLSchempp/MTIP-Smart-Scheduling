"""
AutomAdapt runtime modules for online MTIP sublink scheduling (Section III-A & Algorithm 1).

Decouples protocol monitoring, prediction, ECO redundancy optimization, and reconfiguration
cooldown/probation management from the underlying Mininet / host I/O transport:

  - `WindowMonitor`    : Monitoring^MTIP (Section III-A-a). Aggregates live CONTROLLER egress and
                         DEVICE ingress streams into 100-packet observation windows.
  - `AdaptationEngine` : Prediction^MTIP + Reconfiguration^MTIP (Section III-A-c, Section III-A-d,
                         and Algorithm 1, including ECO lines 7-13 and cooldown T_cool).
"""
import os
from collections import Counter

from mtip_knowledge import (
    CONTINUE,
    DUPLICATE_STATUS,
    LATE_STATUS,
    QUALITY_LEVELS,
    RECONF,
    RECONF_A1,
    RECONF_A2,
    RECONF_A3,
    RECONF_B,
    RECONF_C,
    normalize_config,
    predict,
    sublink_key,
)


def env_flag(name, default):
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes")


# Default operational hyperparameters matching Section IV-A of the article
DEFAULT_PARAMS = {
    # Per-sublink discretization bands: "low" -> {5, 10, 15} ms and {0.97, 0.91, 0.85} (Section IV-B-3)
    "granularity": os.environ.get("GRANULARITY", "low"),
    # Prediction & Reconfiguration thresholds (Section IV-A & Algorithm 1)
    "stability_windows": 2,        # Post-reconfiguration stability cooldown T_cool = 2 windows
    "rd_horizon": 3,               # Quality-drift lookahead horizon (windows)
    "rd_risk_threshold": 0.5,      # Empirical drift probability threshold to trigger preemptive lookup
    "min_p_good": 0.6,             # Minimum target satisfaction probability p_min = 0.6
    "min_cf_support": 3,           # Minimum historical observation count n_min = 3
    "cf_prior_weight": 5.0,        # Weight (in observations) of offline cross-config records vs live cf
    "min_gain": 0.1,               # Minimum probability gain Delta_min = 0.1 over keeping current config (l=1)
    # ECO redundancy-reduction extension (Section III-A-c, Algorithm 1 lines 7-13, & Section IV-A)
    "eco_enabled": env_flag("ECO_ENABLED", True),
    "eco_min_good_windows": 4,     # Activation threshold T_eco = 4 consecutive satisfactory windows
    "eco_min_p_good": 0.8,         # Stricter QoS confidence threshold p_eco = 0.8
    "eco_min_dup_gain": 2.0,       # Minimum expected duplicateRx reduction Delta_dup = 2.0 percentage points
    "eco_explore": env_flag("ECO_EXPLORE", True),   # Single-step adjustment along empirical duplication trend
    "eco_explore_step": 10,
    "eco_probation_windows": 3,    # Post-cooldown probation window (3 windows) with automatic rollback
    # Initial scheduling configuration policy
    "initial_config": os.environ.get("INITIAL_CONFIG", "automaton"),
}

# Wait for 25 subsequent packet reports from the DEVICE before closing a window so late/duplicate copies settle
DUP_SETTLE_PACKETS = 25


class WindowMonitor:
    """
    Monitoring^MTIP (Section III-A-a):
    Correlates CONTROLLER egress frames and DEVICE ingress frames by packet sequence number and emits
    one observation snapshot every `window` packets (100 packets) containing:
      - loss-late rate (%)   : packets absent at DEVICE ingress or marked ACK_LATE,
      - duplicateRx rate (%) : packets marked ACK_DUPLICATE (received more than once),
      - mean DupTx           : average packet copies transmitted per application message,
      - per-sublink status   : mean one-way latency (ms) and packet loss rate (1 - reliability).
    """

    def __init__(self, window):
        self.window = window
        self.rx_status = {}       # Seq num -> latest "Loss and DupRx (real)" status at DEVICE
        self.max_rx_seq = 0
        self.dup_tx = {}          # Seq num -> copies sent at CONTROLLER egress
        self.max_tx_seq = 0
        self.sublinks = {}        # window_idx -> sublink_tech -> [lat_ms_sum, loss_sum, count]
        self.next_window = 0

    def ingest_device_frame(self, frame):
        for entry in frame.get('PRO_IN: KPI (ingress)', []) or []:
            try:
                seq = int(entry['Seq num'])
            except (KeyError, TypeError, ValueError):
                continue
            # Later frames overwrite earlier statuses when a redundant packet copy arrives
            if seq > self.next_window * self.window:
                self.rx_status[seq] = entry.get('Loss and DupRx (real)')
            self.max_rx_seq = max(self.max_rx_seq, seq)

    def ingest_controller_frame(self, frame):
        seqs = []
        for entry in frame.get('PRO_IN: KPI (egress)', []) or []:
            try:
                seq = int(entry['Seq num'])
            except (KeyError, TypeError, ValueError):
                continue
            seqs.append(seq)
            try:
                self.dup_tx[seq] = float(entry.get('DupTx'))
            except (TypeError, ValueError):
                pass
        if not seqs:
            return
        frame_seq = max(seqs)
        self.max_tx_seq = max(self.max_tx_seq, frame_seq)
        win = (frame_seq - 1) // self.window
        for entry in frame.get('SBL_IN: Sublink status', []) or []:
            try:
                lat_ms = float(entry.get('Latency_f', entry.get('Latency'))) / 1e6
                loss = 1.0 - float(entry.get('Reliability_f', entry.get('Reliability')))
            except (TypeError, ValueError):
                continue
            acc = self.sublinks.setdefault(win, {}).setdefault(sublink_key(entry.get('Sublink ID')), [0.0, 0.0, 0])
            acc[0] += lat_ms
            acc[1] += loss
            acc[2] += 1

    def ready_windows(self, force=False):
        """Yield (window_idx, loss_pct, dup_pct, mean_dup_tx, sublinks_dict) for every settled window."""
        while True:
            start = self.next_window * self.window + 1
            end = start + self.window - 1
            if self.max_tx_seq < end:
                return
            if not force and self.max_rx_seq < end + DUP_SETTLE_PACKETS:
                return
            lost = dup = 0
            copies = []
            for seq in range(start, end + 1):
                status = self.rx_status.pop(seq, None)
                if status is None or status == LATE_STATUS:
                    lost += 1
                elif status == DUPLICATE_STATUS:
                    dup += 1
                if seq in self.dup_tx:
                    copies.append(self.dup_tx.pop(seq))
            subs = {k: (v[0] / v[2], v[1] / v[2]) for k, v in self.sublinks.pop(self.next_window, {}).items() if v[2]}
            win = self.next_window
            self.next_window += 1
            yield (win, 100.0 * lost / self.window, 100.0 * dup / self.window,
                   sum(copies) / len(copies) if copies else float("nan"), subs)


class AdaptationEngine:
    """
    Online Prediction^MTIP and Reconfiguration^MTIP loop (Algorithm 1):
    Evaluates each closed monitoring window, enforces the post-reconfiguration cooldown T_cool
    and ECO probation rollback, queries `predict()`, and dispatches scheduling parameter updates.
    """

    def __init__(self, automaton, targets, actuator, session_trace=None, params=None, log=print,
                 initial_latency_weight=50):
        self.automaton = automaton
        self.targets = (float(targets[0]), float(targets[1]))
        self.actuator = actuator
        self.trace = session_trace
        self.p = dict(DEFAULT_PARAMS, **(params or {}))
        self.log = log

        best = automaton.best_initial_config()
        if self.p["initial_config"] == "automaton" and best is not None:
            self.config = best
        else:
            self.config = normalize_config((targets[0], targets[1], initial_latency_weight))
        self.reported = None            # Active scheduling triplet confirmed by MTIP PRO_OUT

        self.prev_state = None
        self.elapsed = 0
        self.windows_since_reconf = self.p["stability_windows"] + 1
        self.good_streak = 0
        self.probation = None
        self.eco_blacklist = set()
        self.eco_dir = automaton.duplicate_trend()

        self.windows = 0
        self.bad_windows = 0
        self.levels = Counter()
        self.actions = Counter()
        self.adapt = Counter()
        self.adaptations = 0
        self.warnings = 0
        self.unknown_states = set()
        self.loss_sum = 0.0
        self.dup_sum = 0.0
        self.recent_dup = []

    def start(self):
        self.log(f"[AUTOMADAPT] Initial configuration ({self.p['initial_config']}): {self.config}")
        self.actuator(self.config)
        return self.config

    # ------------------------------------------------------------------ Reconfiguration^MTIP
    def apply(self, config, kind, reason):
        """Apply new scheduling parameters c = (lt, dt, lw) and start cooldown T_cool."""
        config = normalize_config(config)
        if config == self.config:
            return False
        self.actuator(config)
        self.adaptations += 1
        self.adapt[kind] += 1
        self.log(f"[ADAPTATION #{self.adaptations}] [{kind}] {self.config} -> {config} | {reason}")
        self.config = config
        self.reported = None
        self.windows_since_reconf = 0
        self.good_streak = 0
        return True

    # ------------------------------------------------------------------ ECO mechanism (Algorithm 1, lines 7-13)
    def eco_proposal(self, state):
        """
        Search for an alternative configuration reducing expected duplicateRx by at least Delta_dup
        percentage points while maintaining Pr(q'' >= q_min) >= p_eco (or perform a 1-step adjustment
        along the empirical duplication trend).
        """
        a, p = self.automaton, self.p
        here = a.states.get(state)
        current_dup = here.mean_dup() if here else sum(self.recent_dup) / max(1, len(self.recent_dup))
        best = None
        if a.knows(state):
            for cfg in a.configs():
                if cfg == state[0] or cfg in self.eco_blacklist:
                    continue
                out = a.cf_outcome(state, cfg, p["cf_prior_weight"])
                if (out and out["support"] >= p["min_cf_support"] and out["p_good"] >= p["eco_min_p_good"]
                        and out["mean_dup"] <= current_dup - p["eco_min_dup_gain"]):
                    if best is None or (out["mean_dup"], -out["p_good"]) < (best[1]["mean_dup"], -best[1]["p_good"]):
                        best = (cfg, out)
        if best:
            return best[0], "ECO", (f"expected dupRx {best[1]['mean_dup']:.1f}% vs {current_dup:.1f}%, "
                                    f"P(good)={best[1]['p_good']:.2f}")
        if p["eco_explore"] and self.eco_dir:
            idx, direction = self.eco_dir
            cfg = list(state[0])
            cfg[idx] = min(100, max(0, cfg[idx] + direction * p["eco_explore_step"]))
            cfg = tuple(cfg)
            out = a.cf_outcome(state, cfg, p["cf_prior_weight"]) if a.knows(state) else None
            if cfg != state[0] and cfg not in self.eco_blacklist and not (out and out["p_good"] < p["eco_min_p_good"]):
                name = ("Losslate", "Duplicate")[idx]
                return cfg, "ECO_EXPLORE", f"{name} threshold {state[0][idx]} -> {cfg[idx]} (1-step trend)"
        return None

    # ------------------------------------------------------------------ Closed-loop window handler
    def on_window(self, win, loss_pct, dup_pct, dup_tx=float("nan"), subs=None):
        p = self.p
        cfg = self.reported if self.reported is not None else self.config
        state = self.automaton.abstract(cfg, loss_pct, subs=subs)
        level = state[1]
        shown = ", ".join(map(str, state))

        # Section III-A-d: Append every closed monitoring window to the running session trace
        if self.trace is not None:
            self.trace.append(cfg, loss_pct, dup_pct, dup_tx, subs)

        self.windows += 1
        self.levels[level] += 1
        self.loss_sum += loss_pct
        self.dup_sum += dup_pct
        self.recent_dup = (self.recent_dup + [dup_pct])[-p["eco_min_good_windows"]:]
        if not self.automaton.is_good(level):
            self.bad_windows += 1
        self.elapsed = self.elapsed + 1 if state == self.prev_state else 1
        self.prev_state = state
        self.good_streak = self.good_streak + 1 if self.automaton.is_good(level) else 0
        self.windows_since_reconf += 1

        if self.windows in (1, 2, 3, 5, 10, 20) or self.windows % 25 == 0:
            self.log(f"[AUTOMADAPT] Window {win}: loss = {loss_pct:.1f}% (target {self.targets[0]}%) | dupRx = "
                     f"{dup_pct:.1f}% (target {self.targets[1]}%) | state = <{shown}> x{self.elapsed}")

        # Enforce post-reconfiguration stability cooldown T_cool (Section III-A-d)
        if self.windows_since_reconf <= p["stability_windows"]:
            self.actions["Stabilizing"] += 1
            return

        # Wait if MTIP has not yet applied the last written configuration
        if self.reported is not None and self.reported != self.config:
            self.actions["ConfigNotApplied"] += 1
            return

        # Post-cooldown ECO probation: automatically roll back if quality drops below q_min
        if self.probation is not None:
            if not self.automaton.is_good(level):
                previous = self.probation["previous"]
                self.eco_blacklist.add(self.probation["config"])
                self.probation = None
                self.apply(previous, "ECO_ROLLBACK", f"ECO config led to quality level {level}")
                return
            self.probation["windows"] += 1
            if self.probation["windows"] >= p["eco_probation_windows"]:
                self.probation = None

        # Query Prediction^MTIP (Algorithm 1)
        action, candidates, info = predict(self.automaton, state, self.elapsed, p["rd_horizon"],
                                           p["rd_risk_threshold"], p["min_p_good"], p["min_cf_support"],
                                           p["cf_prior_weight"], p["min_gain"])
        self.actions[action] += 1

        # Algorithm 1, lines 1-3: Flag Unknown signal and record unseen state for future learning
        if not info["state_known"]:
            if state not in self.unknown_states:
                self.log(f"[UNKNOWN] <{shown}> not in the automaton: recorded for future learning")
            self.unknown_states.add(state)

        # Dispatch reconfiguration / ECO decisions (Algorithm 1, lines 7-13 & 31-45)
        if action in (RECONF, RECONF_A1, RECONF_A2, RECONF_A3):
            cfg_new, out = candidates[0]
            why = f"qd risk {info.get('rd_risk', 0.0):.2f}" if "rd_risk" in info else f"quality level {level}"
            kind = action if action != RECONF else "Reconf_A1"
            self.apply(cfg_new, kind, f"{why}; P(good)={out['p_good']:.2f}, support={out.get('support', 0):.0f}, "
                                      f"{len(candidates)} candidates")
        elif action == RECONF_B:
            cfg_new, out = candidates[0]
            self.warnings += 1
            self.log(f"[WARNING] <{shown}>: no high-confidence cf candidate, applying best-effort escape "
                     f"(warning x{self.warnings})")
            self.apply(cfg_new, "Adapt_B", f"Best-effort escape; P(good)={out['p_good']:.2f}, support={out.get('support', 0):.0f}")
        elif action == RECONF_C:
            cfg_new, out = candidates[0]
            self.warnings += 1
            self.log(f"[WARNING] <{shown}>: no historical cf records available, applying emergency fallback "
                     f"(warning x{self.warnings})")
            self.apply(cfg_new, "Adapt_C", f"Emergency fallback ({out.get('reason', 'fallback')})")
        elif action == CONTINUE and p["eco_enabled"] and self.good_streak >= p["eco_min_good_windows"] \
                and info.get("rd_risk", 0.0) < p["rd_risk_threshold"]:
            proposal = self.eco_proposal(state)
            if proposal:
                cfg_new, kind, why = proposal
                if self.apply(cfg_new, kind, why):
                    self.probation = {"config": cfg_new, "previous": cfg, "windows": 0}

    def results(self):
        n = self.windows
        adapt_a1 = self.adapt.get("Reconf_A1", 0) + self.adapt.get("Adapt_A1", 0)
        adapt_a2 = self.adapt.get("Reconf_A2", 0) + self.adapt.get("Adapt_A2", 0)
        adapt_a3 = self.adapt.get("Reconf_A3", 0) + self.adapt.get("Adapt_A3", 0)
        adapt_a = adapt_a1 + adapt_a2 + adapt_a3 + self.adapt.get("Reconf", 0) + self.adapt.get("Adapt_A", 0)
        adapt_b = self.adapt.get("Adapt_B", 0) + self.adapt.get("Reconf_B", 0)
        adapt_c = self.adapt.get("Adapt_C", 0) + self.adapt.get("Reconf_C", 0)
        adapt_eco = self.adapt.get("ECO", 0) + self.adapt.get("ECO_EXPLORE", 0) + self.adapt.get("Adapt_ECO", 0)

        return {
            "windows": n,
            "sla_violation_windows": self.bad_windows,
            "sla_compliance_pct": 100.0 * (n - self.bad_windows) / n if n else None,
            "levels": {q: self.levels[q] for q in QUALITY_LEVELS},
            "actions": dict(self.actions),
            "adaptations": self.adaptations,
            "adapt": dict(self.adapt),
            "adapt_A": adapt_a,
            "adapt_A1": adapt_a1,
            "adapt_A2": adapt_a2,
            "adapt_A3": adapt_a3,
            "adapt_B": adapt_b,
            "adapt_C": adapt_c,
            "adapt_ECO": adapt_eco,
            "warnings": self.warnings,
            "unknown_states": len(self.unknown_states),
            "mean_loss_pct": self.loss_sum / n if n else None,
            "mean_waste_pct": self.dup_sum / n if n else None,
            "final_config": self.config,
        }
