"""
Knowledge representation, abstract automaton construction (Learning^MTIP), and hierarchical
prediction engine (Prediction^MTIP) for smart multipath scheduling in MTIP.

Paper correspondence:
  - Section III-A-a (Monitoring^MTIP)  : `Trace` and `MTIPKnowledge` (100-packet windows).
  - Section III-A-b (Learning^MTIP)    : `qty()` (Equation 1 & Table I), `abstract_sublinks()`,
                                         and `MTIPAutomaton` (state s = <c, q, net>, quality-drift
                                         transitions T_qd, and cross-configuration records T_cf).
  - Section III-A-c & Algorithm 1      : `predict()` (Unknown check, quality-drift lookahead,
                                         three-level contextual lookup, and safe fallbacks).

Note on serialization compatibility:
  The cumulative `.pkl` files in `models/` serialize `mtip_knowledge.MTIPKnowledge` and
  `mtip_knowledge.Trace` using only Python standard-library types (no NumPy/Pandas objects),
  ensuring fast, portable loading on any host or vehicle computer.
"""
import math
import os
import pickle
from array import array
from collections import Counter, defaultdict

KNOWLEDGE_FORMAT = 1

# Observation window size (Section IV-A): fixed packet-count logical clock (MTIP frames carry 50 packets)
WINDOW_PACKETS = 100

# Packet reception status labels reported at DEVICE ingress ("Loss and DupRx (real)")
LATE_STATUS = "ACK_LATE"
DUPLICATE_STATUS = "ACK_DUPLICATE"

# Finite, totally ordered set of discrete quality grades Q = {-3, -2, -1, 0, +1, +2} (Section III-A-b, Table I)
QTY_LEVELS = (2, 1, 0, -1, -2, -3)
QTY_NAMES = {
    2: "Q+2_Ultra",
    1: "Q+1_Nominal",
    0: "Q0_Tolerable",
    -1: "Q-1_MildDegradation",
    -2: "Q-2_SevereDegradation",
    -3: "Q-3_Outage",
}
QUALITY_LEVELS = QTY_LEVELS
GOOD_LEVELS = frozenset({2, 1})

# Emulated testbed IP-to-technology mapping (Section IV-A: 4G, 5G mmWave NSA, 5G SA)
TECH_BY_SUBLINK = {"10.0.0.2": "4G", "11.0.0.2": "5G_NSA", "12.0.0.2": "5G_SA"}


def sublink_key(sublink_id):
    """Map raw endpoint string (e.g. '10.0.0.2:5555->10.0.0.1:1111') to cellular technology ('4G')."""
    s = str(sublink_id)
    for ip, tech in TECH_BY_SUBLINK.items():
        if s.startswith(ip):
            return tech
    return s


def normalize_config(config):
    """Normalize scheduling triplet c = (lt, dt, lw) = (loss-late, duplicate, latency weight) to plain ints."""
    return tuple(int(round(float(v))) for v in config)


# =====================================================================
# 0. QUALITY FUNCTION qty(r, d) AND SUBLINK SIGNATURE net (Section III-A-b)
# =====================================================================
def qty_reliability(loss_pct):
    """
    Discretize window reliability r = 100 - loss_pct (%) into ordinal score q_r(r) in Q
    according to Table I (Section IV-A).
    """
    if loss_pct is None or math.isnan(loss_pct):
        return -3
    rel = 100.0 - loss_pct
    if rel >= 98.0: return 2
    if rel >= 95.0: return 1
    if rel >= 90.0: return 0
    if rel >= 80.0: return -1
    if rel >= 50.0: return -2
    return -3


def qty_delay(subs):
    """
    Discretize effective multipath delay d = min_{i in S_act} L_i (ms) into ordinal score q_d(d) in Q
    according to Table I (Section IV-A), where the minimum reflects parallel transmission governed by
    the fastest active sublink.
    """
    if not subs:
        return -3
    lats = [lat for lat, _ in subs.values() if lat == lat and lat >= 0]
    if not lats:
        return -3
    best_lat = min(lats)
    if best_lat <= 6.0: return 2
    if best_lat <= 12.0: return 1
    if best_lat <= 20.0: return 0
    if best_lat <= 50.0: return -1
    if best_lat <= 150.0: return -2
    return -3


def qty(loss_pct, subs=None):
    """
    Multipath-aware quality function (Equation 1 & Table I):
        q = qty(r, d) = min(q_r(r), q_d(d)) in Q = {-3, -2, -1, 0, +1, +2}

    Grade thresholds (Table I):
      +2 : Reliability >= 98.0%       and Delay <= 6.0 ms
      +1 : Reliability in [95.0, 98)% and Delay in (6.0, 12.0] ms
       0 : Reliability in [90.0, 95)% and Delay in (12.0, 20.0] ms
      -1 : Reliability in [80.0, 90)% or  Delay in (20.0, 50.0] ms
      -2 : Reliability in [50.0, 80)% or  Delay in (50.0, 150.0] ms
      -3 : Reliability < 50.0%        or  Delay > 150.0 ms (or link outage)

    Note: Packet duplication (duplicateRx / waste) is intentionally excluded from Equation (1) so that
    high-reliability, low-latency states achieved via redundancy are not penalized as degraded quality;
    waste is regulated separately by the ECO mechanism once q >= q_min holds.
    """
    q_r = qty_reliability(loss_pct)
    q_d = qty_delay(subs) if subs is not None else q_r
    return min(q_r, q_d)


def target_to_qty(targets):
    """
    Map the application's allowable loss-late target L (from targets=(L, D) or scalar) through the
    reliability boundaries of Table I to establish the minimum acceptable quality level q_min in Q
    (Section III-A-c).
    """
    if isinstance(targets, (int, float)):
        return int(targets)
    if isinstance(targets, (tuple, list)):
        loss_t = float(targets[0])
        if loss_t <= 2.0:
            return 2
        elif loss_t <= 5.0:
            return 1
        elif loss_t <= 10.0:
            return 0
        return -1
    return 1


def is_good(level, target_qty=1):
    """Return True if quality grade `level` meets or exceeds `target_qty` (default +1 nominal grade)."""
    return level >= target_qty


def qty_distance(level, target_qty=1):
    """Non-negative shortfall below `target_qty` (0 when `level >= target_qty`)."""
    return max(0, target_qty - level)


# Per-sublink signature net = ((L_1, R_1), ..., (L_n, R_n)) (Section III-A-b):
# subs = {sublink: (latency_ms, loss_rate)}; missing sublink report in a window indicates link outage.
NET_OUTAGE = "OUTAGE"
SUBLINK_ORDER = ("4G", "5G_NSA", "5G_SA")

# Operational per-sublink discretization bands (Section III-A-b & Section IV-B-3):
# The default "low" resolution uses latency bands {5, 10, 15} ms and reliability bands {0.97, 0.91, 0.85}.
_LOW_GRANULARITY = {
    "r_thresholds": [0.97, 0.91, 0.85],
    "l_thresholds": [5.0, 10.0, 15.0],
}
_MEDIUM_GRANULARITY = {
    "r_thresholds": [0.99, 0.97, 0.95, 0.93, 0.90, 0.85],
    "l_thresholds": [2.0, 4.0, 6.0, 8.0, 11.0, 15.0],
}
_HIGH_GRANULARITY = {
    "r_thresholds": [0.999, 0.995, 0.99, 0.98, 0.97, 0.96, 0.95, 0.93, 0.90, 0.85],
    "l_thresholds": [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0],
}
GRANULARITIES = {
    "low": _LOW_GRANULARITY,
    "medium": _MEDIUM_GRANULARITY,
    "high": _HIGH_GRANULARITY,
    # Backward-compatible aliases
    "baja": _LOW_GRANULARITY,
    "media": _MEDIUM_GRANULARITY,
    "alta": _HIGH_GRANULARITY,
}


def discretize_reliability(loss_rate, r_thresholds):
    if loss_rate is None or math.isnan(loss_rate) or loss_rate >= 1.0:
        return NET_OUTAGE
    rel = 1.0 - loss_rate
    for th in r_thresholds:
        if rel >= th:
            return f"R>={th}"
    return f"R<{r_thresholds[-1]}"


def discretize_latency(lat_ms, l_thresholds):
    if lat_ms is None or math.isnan(lat_ms) or lat_ms < 0:
        return NET_OUTAGE
    for th in l_thresholds:
        if lat_ms < th:
            return f"L<{th}"
    return f"L>={l_thresholds[-1]}"


def abstract_sublinks(subs, r_thresholds, l_thresholds):
    """Construct the per-sublink status tuple net = ((L_4G, R_4G), (L_5G_NSA, R_5G_NSA), (L_5G_SA, R_5G_SA))."""
    subs = subs or {}
    out = []
    for tech in SUBLINK_ORDER:
        if tech in subs:
            lat, loss = subs[tech]
            out.append((discretize_latency(lat, l_thresholds),
                        discretize_reliability(loss, r_thresholds)))
        else:
            out.append((NET_OUTAGE, NET_OUTAGE))
    return tuple(out)


# =====================================================================
# 1. TRAINING TRACES AND KNOWLEDGE BASE (Monitoring^MTIP, Section III-A-a)
# =====================================================================
class Trace:
    """
    Time-ordered sequence of monitoring window snapshots recorded during one MTIP execution.
    In offline training campaigns (Phase 1), `configs` remains constant across all windows of the trace;
    in online closed-loop sessions (Phase 2), `configs` records runtime reconfigurations.
    """

    def __init__(self, trace_id, source, scenario=None, rep=None, phase=None, first_window=0):
        self.trace_id = trace_id
        self.source = source            # "offline" (Phase 1 training) or "online" (Phase 2 deployment)
        self.scenario = scenario
        self.rep = rep
        self.phase = phase
        self.first_window = first_window
        self.configs = []
        self.loss = array("f")
        self.dup = array("f")
        self.dup_tx = array("f")
        self.sublinks = {}              # sublink key -> {"lat": array('f'), "loss": array('f')}

    def __len__(self):
        return len(self.loss)

    def append(self, config, loss_pct, dup_pct, dup_tx=float("nan"), sublinks=None):
        n = len(self.loss)
        self.configs.append(normalize_config(config))
        self.loss.append(float(loss_pct))
        self.dup.append(float(dup_pct))
        self.dup_tx.append(float(dup_tx))
        for sub_id, (lat_ms, loss_rate) in (sublinks or {}).items():
            series = self.sublinks.setdefault(str(sub_id), {"lat": array("f", [math.nan] * n),
                                                             "loss": array("f", [math.nan] * n)})
            series["lat"].append(float(lat_ms))
            series["loss"].append(float(loss_rate))
        for series in self.sublinks.values():
            while len(series["lat"]) < n + 1:
                series["lat"].append(math.nan)
                series["loss"].append(math.nan)

    def subs_at(self, i):
        """Return {sublink: (latency_ms, loss_rate)} observed at window index i."""
        out = {}
        for k, series in self.sublinks.items():
            lat, loss = series["lat"][i], series["loss"][i]
            if not (math.isnan(lat) or math.isnan(loss)):
                out[k] = (lat, loss)
        return out

    def __getstate__(self):
        state = self.__dict__.copy()
        # Run-length encode `configs` for compact storage of fixed-configuration training traces
        runs = []
        for cfg in self.configs:
            if runs and runs[-1][0] == cfg:
                runs[-1][1] += 1
            else:
                runs.append([cfg, 1])
        state["configs"] = [(cfg, n) for cfg, n in runs]
        return state

    def __setstate__(self, state):
        runs = state.pop("configs")
        self.__dict__.update(state)
        self.configs = [cfg for cfg, n in runs for _ in range(n)]


class MTIPKnowledge:
    """
    Target-independent cumulative dataset D_k (Section IV-B-2) storing raw window-level traces.
    Persisted in `models/A1_phase_1.pkl` through `models/A5_phases_1-5.pkl`.
    """

    def __init__(self, window_packets=WINDOW_PACKETS, description=""):
        self.format = KNOWLEDGE_FORMAT
        self.window_packets = window_packets
        self.description = description
        self.traces = []

    def add_trace(self, trace):
        if len(trace):
            self.traces.append(trace)

    def merge(self, other):
        if other.window_packets != self.window_packets:
            raise ValueError("Cannot merge knowledge bases built with different window sizes")
        known = {t.trace_id for t in self.traces}
        self.traces.extend(t for t in other.traces if t.trace_id not in known)

    def configs(self):
        return sorted({cfg for t in self.traces for cfg in set(t.configs)})

    def n_windows(self):
        return sum(len(t) for t in self.traces)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=4)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# =====================================================================
# 2. LEARNED FINITE-STATE AUTOMATON A_k (Learning^MTIP, Section III-A-b)
# =====================================================================
class _Moments:
    """Running observation weight and empirical mean loss-late / duplicateRx rates."""
    __slots__ = ("n", "loss", "dup")

    def __init__(self):
        self.n = 0.0
        self.loss = 0.0
        self.dup = 0.0

    def add(self, loss, dup, w=1.0):
        self.n += w
        self.loss += w * loss
        self.dup += w * dup

    def mean_loss(self):
        return self.loss / self.n if self.n else None

    def mean_dup(self):
        return self.dup / self.n if self.n else None


class MTIPAutomaton:
    """
    Learned finite-state automaton A = (S, T) with T = T_qd U T_cf, instantiated for an application
    QoS target pair (L, D) -> q_min (Section III-A-b & Section III-A-c):

      - Abstract state: s = <c, q, net> (or baseline <c, q> if granularity is None).
      - Quality-drift transitions (T_qd): stored in `self.dwell[s]` as empirical dwell episodes
        (consecutive windows in s, resulting quality grade q' or None if right-censored).
      - Configuration-change records (T_cf):
          * `self.cf_aligned[s][c']`: offline cross-configuration records populated by matching runs
            over equivalent scenario intervals after the cooldown offset `cf_offset_windows`.
          * `self.cf_real[s][c']`: runtime parameter changes directly observed in closed-loop traces.
      - Hierarchical lookup indices (Section III-A-c, Algorithm 1 lines 17-30):
          * Level 1 (Exact match, Src_1 = <c, q, net>)   -> `cf_aligned` / `cf_real`
          * Level 2 (Channel match, Src_2 = <*, q, net>) -> `by_channel[(q, net)]`
          * Level 3 (Symptom match, Src_3 = <*, q, *>)   -> `by_symptom[q]`
    """

    def __init__(self, knowledge, targets, stability_windows=2, cf_offset_windows=None,
                 granularity=os.environ.get("GRANULARITY", "low")):
        self.targets = targets
        self.target_qty = target_to_qty(targets)

        if granularity and str(granularity).lower() in GRANULARITIES:
            self.granularity = str(granularity).lower()
            self.r_thresholds = GRANULARITIES[self.granularity]["r_thresholds"]
            self.l_thresholds = GRANULARITIES[self.granularity]["l_thresholds"]
        else:
            self.granularity = None
            self.r_thresholds = None
            self.l_thresholds = None

        self.window_packets = knowledge.window_packets
        self.stability_windows = stability_windows
        # Steady-state post-switch quality is evaluated after T_cool = stability_windows (Section IV-B-1)
        self.cf_offset_windows = stability_windows if cf_offset_windows is None else cf_offset_windows

        self.states = defaultdict(_Moments)
        self.dwell = defaultdict(list)
        self.cf_real = defaultdict(lambda: defaultdict(Counter))
        self.cf_real_kpis = defaultdict(lambda: defaultdict(_Moments))
        self.cf_aligned = defaultdict(lambda: defaultdict(Counter))
        self.cf_aligned_kpis = defaultdict(lambda: defaultdict(_Moments))
        self.cf_aligned_support = defaultdict(Counter)
        self.stay = defaultdict(Counter)       # Pr(q' | s) when keeping active config c after T_cool windows

        self.by_channel = defaultdict(lambda: defaultdict(Counter))
        self.by_channel_kpis = defaultdict(lambda: defaultdict(_Moments))
        self.by_channel_support = defaultdict(Counter)

        self.by_symptom = defaultdict(lambda: defaultdict(Counter))
        self.by_symptom_kpis = defaultdict(lambda: defaultdict(_Moments))
        self.by_symptom_support = defaultdict(Counter)

        self._build(knowledge)

    def is_good(self, level):
        """Return True when quality level satisfies the application threshold (q >= q_min)."""
        return level >= self.target_qty

    # ----------------------------------------------------------------- Automaton construction
    def abstract(self, config, loss_pct, subs=None):
        """Map a monitoring snapshot to its abstract state s = <c, q, net> (Section III-A-b)."""
        cfg = normalize_config(config)
        level = qty(loss_pct, subs=subs)
        if self.granularity is not None:
            sbl_sig = abstract_sublinks(subs, self.r_thresholds, self.l_thresholds)
            return (cfg, level, sbl_sig)
        return (cfg, level)

    def _abstract_trace(self, trace):
        return [self.abstract(trace.configs[i], trace.loss[i], trace.subs_at(i))
                for i in range(len(trace))]

    def _build(self, knowledge):
        contexts = defaultdict(lambda: defaultdict(list))   # (scenario, window) -> config -> [(sig, q, loss, dup)]
        for trace in knowledge.traces:
            abstract = self._abstract_trace(trace)
            levels = [st[1] for st in abstract]
            n = len(levels)

            for i in range(n):
                self.states[abstract[i]].add(trace.loss[i], trace.dup[i])

            # 1. Quality-drift transitions T_qd (Section III-A-b): consecutive runs in the same state s
            #    under unchanged configuration c; right-censored (nxt=None) if trace ends or c changes
            start = 0
            for i in range(1, n + 1):
                if i < n and abstract[i] == abstract[start]:
                    continue
                nxt = levels[i] if i < n and trace.configs[i] == trace.configs[start] else None
                self.dwell[abstract[start]].append((i - start, nxt))
                start = i

            # 2. Retention baseline Pr(q' >= q_min | s): quality T_cool windows later if config c is kept
            off = self.cf_offset_windows
            for i in range(n - off):
                if trace.configs[i + off] == trace.configs[i]:
                    self.stay[abstract[i]][levels[i + off]] += 1

            # 3. Direct online configuration-change records (cf_real) from closed-loop traces
            for i in range(1, n):
                if trace.configs[i] != trace.configs[i - 1]:
                    j = i + self.cf_offset_windows
                    if j < n and all(trace.configs[k] == trace.configs[i] for k in range(i, j + 1)):
                        src = abstract[i - 1]
                        self.cf_real[src][trace.configs[i]][levels[j]] += 1
                        self.cf_real_kpis[src][trace.configs[i]].add(trace.loss[j], trace.dup[j])

            # Index fixed-configuration offline traces by (mobility scenario, logical packet window)
            if trace.source == "offline" and trace.scenario is not None and len(set(trace.configs)) == 1:
                cfg = trace.configs[0]
                for i in range(n):
                    contexts[(trace.scenario, trace.first_window + i)][cfg].append(
                        (abstract[i][1:], levels[i], trace.loss[i], trace.dup[i]))

        # 4. Comparative cross-configuration matching T_cf (Section IV-B-1):
        #    associate visited state s at window p with steady-state quality q' of c' at window p + T_cool
        off = self.cf_offset_windows
        for (scenario, window), by_cfg in contexts.items():
            later = contexts.get((scenario, window + off))
            if not later:
                continue
            for cfg_src, obs_src in by_cfg.items():
                src_sigs = Counter(sig for sig, _, _, _ in obs_src)
                for cfg_dst, obs_dst in later.items():
                    if cfg_dst == cfg_src:
                        continue
                    w_dst = 1.0 / len(obs_dst)
                    for sig, n_src in src_sigs.items():
                        src = (cfg_src,) + sig
                        self.cf_aligned_support[src][cfg_dst] += n_src
                        for _, q_dst, loss, dup in obs_dst:
                            self.cf_aligned[src][cfg_dst][q_dst] += n_src * w_dst
                            self.cf_aligned_kpis[src][cfg_dst].add(loss, dup, n_src * w_dst)

        # 5. Aggregate hierarchical lookup tables T_2 (Channel match) and T_3 (Symptom match)
        for src, by_dst in self.cf_aligned.items():
            chan = src[1:]  # (q, net)
            sym = src[1]    # q
            for cfg_dst, counts in by_dst.items():
                n = self.cf_aligned_support[src][cfg_dst]
                k = self.cf_aligned_kpis[src][cfg_dst]

                # Level 2 index: Src_2 = <*, q, net>
                self.by_channel_support[chan][cfg_dst] += n
                for q_dst, v in counts.items():
                    self.by_channel[chan][cfg_dst][q_dst] += v
                self.by_channel_kpis[chan][cfg_dst].add(k.mean_loss(), k.mean_dup(), n)

                # Level 3 index: Src_3 = <*, q, *>
                self.by_symptom_support[sym][cfg_dst] += n
                for q_dst, v in counts.items():
                    self.by_symptom[sym][cfg_dst][q_dst] += v
                self.by_symptom_kpis[sym][cfg_dst].add(k.mean_loss(), k.mean_dup(), n)

        self.states = dict(self.states)
        self.dwell = dict(self.dwell)
        self.cf_real = {k: dict(v) for k, v in self.cf_real.items()}
        self.cf_real_kpis = {k: dict(v) for k, v in self.cf_real_kpis.items()}
        self.cf_aligned = {k: dict(v) for k, v in self.cf_aligned.items()}
        self.cf_aligned_kpis = {k: dict(v) for k, v in self.cf_aligned_kpis.items()}
        self.cf_aligned_support = dict(self.cf_aligned_support)
        self.by_channel = {k: dict(v) for k, v in self.by_channel.items()}
        self.by_channel_kpis = {k: dict(v) for k, v in self.by_channel_kpis.items()}
        self.by_channel_support = dict(self.by_channel_support)
        self.by_symptom = {k: dict(v) for k, v in self.by_symptom.items()}
        self.by_symptom_kpis = {k: dict(v) for k, v in self.by_symptom_kpis.items()}
        self.by_symptom_support = dict(self.by_symptom_support)
        self.stay = dict(self.stay)

    # ----------------------------------------------------------------- Automaton queries
    def knows(self, state):
        return state in self.states

    def configs(self):
        return sorted({st[0] for st in self.states})

    def n_transitions(self):
        rd_episodes = sum(1 for eps in self.dwell.values() for _, nxt in eps if nxt is not None)
        cf_aligned = sum(len(v) for by_dst in self.cf_aligned.values() for v in by_dst.values())
        cf_real = sum(sum(v.values()) for by_dst in self.cf_real.values() for v in by_dst.values())
        return rd_episodes, cf_aligned, cf_real

    def n_unique_qd_transitions(self):
        """Return count of unique temporal quality-drift transitions (s -> q') reported in Table III."""
        return sum(len(set(nxt for _, nxt in eps if nxt is not None)) for eps in self.dwell.values())

    def rd_risk(self, state, elapsed, horizon):
        """
        Estimate imminent quality-drift probability within `horizon` windows given that `state` has
        already persisted for `elapsed` consecutive windows (Algorithm 1, lines 5-6).
        Right-censored dwell episodes are handled via life-table exposure counting.
        Returns (drift_probability, exposed_episodes).
        """
        episodes = self.dwell.get(state, [])
        at_risk = [(d, nxt) for d, nxt in episodes if d >= elapsed]
        if not at_risk:
            longest = max((d for d, _ in episodes), default=None)
            if longest is None:
                return 0.0, 0
            at_risk = [(d, nxt) for d, nxt in episodes if d == longest]
            elapsed = longest
        deviations = 0
        exposed = 0
        for d, nxt in at_risk:
            if d < elapsed + horizon:
                if nxt is None:
                    continue              # censored inside the lookahead horizon
                exposed += 1
                if not is_good(nxt):
                    deviations += 1
            else:
                exposed += 1              # remained in `state` past the lookahead horizon
        return (deviations / exposed if exposed else 0.0), exposed

    def cf_outcome(self, state, cfg_dst, prior_weight=5.0):
        """
        Evaluate empirical post-reconfiguration quality distribution for switching from `state` to
        `cfg_dst`, combining offline cross-configuration records with any directly observed online
        transitions.
        """
        real = self.cf_real.get(state, {}).get(cfg_dst)
        real_k = self.cf_real_kpis.get(state, {}).get(cfg_dst)
        aligned = self.cf_aligned.get(state, {}).get(cfg_dst)
        aligned_k = self.cf_aligned_kpis.get(state, {}).get(cfg_dst)
        n_real = sum(real.values()) if real else 0
        n_aligned = self.cf_aligned_support.get(state, {}).get(cfg_dst, 0)
        if not n_real and not n_aligned:
            return None

        levels = Counter()
        kpis = _Moments()
        if aligned:
            total = sum(aligned.values())
            w = prior_weight if n_real else 1.0
            for q, v in aligned.items():
                levels[q] += w * v / total
            kpis.add(aligned_k.mean_loss(), aligned_k.mean_dup(), w)
        if real:
            for q, v in real.items():
                levels[q] += v
            kpis.add(real_k.mean_loss(), real_k.mean_dup(), n_real)

        total = sum(levels.values())
        return {
            "p_good": sum(v for q, v in levels.items() if self.is_good(q)) / total,
            "levels": {q: v / total for q, v in levels.items()},
            "expected_qty": sum(q * v for q, v in levels.items()) / total if total else -3.0,
            "support": n_real + n_aligned,
            "support_real": n_real,
            "mean_loss": kpis.mean_loss(),
            "mean_dup": kpis.mean_dup(),
        }

    def stay_p_good(self, state):
        """Return Pr(q' >= q_min | s) if the current configuration is retained for T_cool windows."""
        counts = self.stay.get(state)
        if not counts:
            return 0.0
        return sum(v for q, v in counts.items() if self.is_good(q)) / sum(counts.values())

    def cf_candidates_exact(self, state, min_p_good=0.6, min_support=3, prior_weight=5.0, min_gain=0.0):
        """
        Level 1 lookup (Src_1 = <c, q, net>, Algorithm 1 lines 19-29 for l=1):
        Filter candidates by p_min (`min_p_good`), n_min (`min_support`), and Delta_min (`min_gain`),
        ranking qualifying configurations by highest P(q'' >= q_min), breaking ties by lowest waste.
        """
        p_stay = self.stay_p_good(state)
        cfg_src = state[0]
        dests = set(self.cf_aligned_support.get(state, {})) | set(self.cf_real.get(state, {}))
        ranked = []
        for cfg in dests:
            if cfg == cfg_src:
                continue
            out = self.cf_outcome(state, cfg, prior_weight)
            if out and out["p_good"] >= min_p_good and out["support"] >= min_support \
                    and out["p_good"] >= p_stay + min_gain:
                ranked.append((cfg, out))
        ranked.sort(key=lambda item: (-item[1]["p_good"], item[1]["mean_dup"], item[1]["mean_loss"]))
        return ranked

    cf_candidates = cf_candidates_exact

    def cf_candidates_channel(self, state, min_p_good=0.6, min_support=3, exclude=()):
        """
        Level 2 lookup (Src_2 = <*, q, net>, Algorithm 1 lines 19-29 for l=2):
        Channel match aggregated across configurations sharing quality q and sublink signature net.
        """
        chan = state[1:]
        cfg_src = state[0]
        ranked = []
        for cfg_dst, counts in self.by_channel.get(chan, {}).items():
            if cfg_dst == cfg_src or cfg_dst in exclude:
                continue
            total = sum(counts.values())
            if not total:
                continue
            p_good = sum(v for q, v in counts.items() if self.is_good(q)) / total
            sup = self.by_channel_support[chan].get(cfg_dst, 0)
            kpis = self.by_channel_kpis[chan][cfg_dst]
            if p_good >= min_p_good and sup >= min_support:
                ranked.append((cfg_dst, {"p_good": p_good, "support": sup, "support_real": 0,
                                         "mean_loss": kpis.mean_loss(), "mean_dup": kpis.mean_dup()}))
        ranked.sort(key=lambda item: (-item[1]["p_good"], item[1]["mean_dup"], item[1]["mean_loss"]))
        return ranked

    def cf_candidates_symptom(self, state, min_p_good=0.6, min_support=3, exclude=()):
        """
        Level 3 lookup (Src_3 = <*, q, *>, Algorithm 1 lines 19-29 for l=3):
        Symptom match aggregated across all states sharing quality grade q.
        """
        sym = state[1]
        cfg_src = state[0]
        ranked = []
        for cfg_dst, counts in self.by_symptom.get(sym, {}).items():
            if cfg_dst == cfg_src or cfg_dst in exclude:
                continue
            total = sum(counts.values())
            if not total:
                continue
            p_good = sum(v for q, v in counts.items() if self.is_good(q)) / total
            sup = self.by_symptom_support[sym].get(cfg_dst, 0)
            kpis = self.by_symptom_kpis[sym][cfg_dst]
            if p_good >= min_p_good and sup >= min_support:
                ranked.append((cfg_dst, {"p_good": p_good, "support": sup, "support_real": 0,
                                         "mean_loss": kpis.mean_loss(), "mean_dup": kpis.mean_dup()}))
        ranked.sort(key=lambda item: (-item[1]["p_good"], item[1]["mean_dup"], item[1]["mean_loss"]))
        return ranked

    def cf_candidates_from_level(self, state, min_p_good, min_support, exclude=()):
        """Query channel match (Level 2) first, falling back to symptom match (Level 3)."""
        c = self.cf_candidates_channel(state, min_p_good, min_support, exclude=exclude)
        if c:
            return c
        return self.cf_candidates_symptom(state, min_p_good, min_support, exclude=exclude)

    def best_effort_candidates(self, state, exclude=()):
        """
        Best-effort escape (Algorithm 1, lines 37-40):
        At the finest non-empty context level l* = min{l : T_l != empty}, select the configuration
        maximizing expected quality E[q'' | Src_{l*}, c'].
        """
        cfg_src = state[0]
        for pool_counts, pool_sup, pool_kpis, key in [
            (self.cf_aligned, self.cf_aligned_support, self.cf_aligned_kpis, state),
            (self.by_channel, self.by_channel_support, self.by_channel_kpis, state[1:]),
            (self.by_symptom, self.by_symptom_support, self.by_symptom_kpis, state[1]),
        ]:
            ranked = []
            for cfg_dst, counts in pool_counts.get(key, {}).items():
                if cfg_dst == cfg_src or cfg_dst in exclude:
                    continue
                total = sum(counts.values())
                if not total:
                    continue
                p_good = sum(v for q, v in counts.items() if self.is_good(q)) / total
                exp_qty = sum(q * v for q, v in counts.items()) / total
                sup = pool_sup[key].get(cfg_dst, 0)
                k = pool_kpis[key][cfg_dst]
                ranked.append((cfg_dst, {"p_good": p_good, "expected_qty": exp_qty,
                                         "support": sup, "support_real": 0,
                                         "mean_loss": k.mean_loss(), "mean_dup": k.mean_dup()}))
            if ranked:
                ranked.sort(key=lambda x: (-x[1]["expected_qty"], -x[1]["p_good"], x[1]["mean_loss"]))
                return ranked
        return []

    def duplicate_trend(self, min_abs_corr=0.1):
        """
        Compute empirical Spearman rank correlation between scheduling thresholds and duplicateRx
        to guide single-step ECO parameter adjustments when no historical low-waste config qualifies.
        """
        per_cfg = defaultdict(lambda: [0.0, 0.0])
        for st, m in self.states.items():
            per_cfg[st[0]][0] += m.n
            per_cfg[st[0]][1] += m.dup

        def ranks(values):
            order = sorted(range(len(values)), key=lambda i: values[i])
            r = [0.0] * len(values)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                    j += 1
                for k in range(i, j + 1):
                    r[order[k]] = (i + j) / 2.0
                i = j + 1
            return r

        def corr(xs, ys):
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            sxx = sum((x - mx) ** 2 for x in xs)
            syy = sum((y - my) ** 2 for y in ys)
            return sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0

        cfgs = [cfg for cfg, (n, _) in per_cfg.items() if n]
        if len(cfgs) < 3:
            return None
        dup_ranks = ranks([per_cfg[c][1] / per_cfg[c][0] for c in cfgs])
        best = None
        for idx in (0, 1):                      # 0: loss-late threshold, 1: duplicate threshold
            rho = corr(ranks([c[idx] for c in cfgs]), dup_ranks)
            if abs(rho) >= min_abs_corr and (best is None or abs(rho) > abs(best[2])):
                best = (idx, -1 if rho > 0 else 1, rho)
        return best[:2] if best else None

    def best_initial_config(self):
        """Select the known configuration with the highest empirical share of satisfactory windows (q >= q_min)."""
        per_cfg = defaultdict(lambda: [0.0, 0.0, 0.0])   # good windows, total windows, dup sum
        for st, m in self.states.items():
            per_cfg[st[0]][1] += m.n
            per_cfg[st[0]][2] += m.dup
            if self.is_good(st[1]):
                per_cfg[st[0]][0] += m.n
        if not per_cfg:
            return None
        return max(per_cfg, key=lambda c: (per_cfg[c][0] / per_cfg[c][1], -per_cfg[c][2] / per_cfg[c][1]))

    def summary(self):
        """Return structural metrics of the automaton matching Table III (Section IV-B-3)."""
        rd_episodes, cf_aligned, cf_real = self.n_transitions()
        qd_unique = self.n_unique_qd_transitions()
        n_states = len(self.states)
        n_configs = len(self.configs())
        possible_pairs = n_states * max(1, n_configs - 1)
        covered_pairs = sum(len(dsts) for dsts in self.cf_aligned.values())
        return {
            "targets": self.targets,
            "target_qty": self.target_qty,
            "granularity": self.granularity,
            "configs": n_configs,
            "states": n_states,
            "qd_unique_transitions": qd_unique,
            "rd_transitions": rd_episodes,
            "cf_aligned_edges": cf_aligned,
            "cf_real_transitions": cf_real,
            "action_coverage_pct": (100.0 * covered_pairs / possible_pairs) if possible_pairs else 0.0,
            "good_share": (sum(m.n for st, m in self.states.items() if self.is_good(st[1])) /
                           max(1.0, sum(m.n for m in self.states.values()))),
        }


# =====================================================================
# 3. PREDICTION ENGINE (Prediction^MTIP, Section III-A-c & Algorithm 1)
# =====================================================================
CONTINUE = "Continue"
RECONF = "Reconf"
RECONF_A1 = "Reconf_A1"
RECONF_A2 = "Reconf_A2"
RECONF_A3 = "Reconf_A3"
RECONF_B = "Reconf_B"
RECONF_C = "Reconf_C"
WARNING = "Warning"
UNKNOWN = "Unknown"


def predict(automaton, state, elapsed, horizon=3, risk_threshold=0.5, min_p_good=0.6, min_support=3,
            prior_weight=5.0, min_gain=0.0, fallback_configs=((0, 100, 50), (20, 100, 0))):
    """
    Execute one decision step of Algorithm 1 (AutomAdapt Prediction & Reconfiguration Loop):
      - Lines 1-3   : Flag Unknown signal when `state` is absent from `automaton.states` (`state_known=False`).
      - Lines 4-6   : When q >= q_min and empirical quality-drift risk within `horizon` is below
                      `risk_threshold`, return CONTINUE (line 14; ECO is evaluated in AdaptationEngine).
      - Lines 17-34 : Top-down hierarchical contextual lookup across l in {1, 2, 3}:
                        * l=1 Exact context match (<c, q, net>) -> RECONF_A1
                        * l=2 Channel match (<*, q, net>)       -> RECONF_A2
                        * l=3 Symptom match (<*, q, *>)         -> RECONF_A3
      - Lines 35-36 : If no candidate qualifies while q >= q_min still holds, return CONTINUE.
      - Lines 37-40 : Best-effort escape at finest non-empty context level -> RECONF_B + Warning.
      - Lines 41-45 : Predefined high-redundancy emergency fallback -> RECONF_C + Warning.
    """
    level = state[1]
    is_known = automaton.knows(state)
    info = {"state_known": is_known, "warning": False}

    # Algorithm 1, line 4: Current quality satisfies target threshold (q >= q_min)
    if automaton.is_good(level):
        # Algorithm 1, lines 5-6: Evaluate outgoing quality-drift (qd) risk over lookahead horizon
        risk, support = automaton.rd_risk(state, elapsed, horizon) if is_known else (0.0, 0)
        info["rd_risk"] = risk
        info["rd_support"] = support
        if risk < risk_threshold:
            return CONTINUE, [], info   # Algorithm 1, line 14

        # Imminent quality-drift anticipated while q >= q_min: hierarchical lookup (lines 17-34)
        if is_known:
            cands_a1 = automaton.cf_candidates_exact(state, min_p_good, min_support, prior_weight, min_gain)
            if cands_a1:
                return RECONF_A1, cands_a1, info

        cands_a2 = automaton.cf_candidates_channel(state, min_p_good, min_support)
        if cands_a2:
            return RECONF_A2, cands_a2, info

        cands_a3 = automaton.cf_candidates_symptom(state, min_p_good, min_support)
        if cands_a3:
            return RECONF_A3, cands_a3, info

        # Algorithm 1, lines 35-36: Retain active configuration while QoS still holds
        return CONTINUE, [], info

    # Undesirable quality (q < q_min): hierarchical contextual lookup (Algorithm 1, lines 17-34)
    # Level 1 (l = 1): Exact context match Src_1 = <c, q, net>
    if is_known:
        cands_a1 = automaton.cf_candidates_exact(state, min_p_good, min_support, prior_weight, min_gain)
        if cands_a1:
            return RECONF_A1, cands_a1, info

    # Level 2 (l = 2): Channel match Src_2 = <*, q, net>
    cands_a2 = automaton.cf_candidates_channel(state, min_p_good, min_support)
    if cands_a2:
        return RECONF_A2, cands_a2, info

    # Level 3 (l = 3): Symptom match Src_3 = <*, q, *>
    cands_a3 = automaton.cf_candidates_symptom(state, min_p_good, min_support)
    if cands_a3:
        return RECONF_A3, cands_a3, info

    # No high-confidence candidate met thresholds: emit Warning signal alongside fallback
    info["warning"] = True

    # Algorithm 1, lines 37-40: Best-effort escape at finest non-empty context level l*
    cands_b = automaton.best_effort_candidates(state)
    if cands_b:
        return RECONF_B, cands_b, info

    # Algorithm 1, lines 41-45: Emergency fallback toggling between (0, 100, 50) and (20, 100, 0)
    current_cfg = state[0]
    panic_cfg = fallback_configs[1] if current_cfg == fallback_configs[0] else fallback_configs[0]
    return RECONF_C, [(panic_cfg, {"p_good": 0.0, "expected_qty": -3.0, "support": 0, "reason": "emergency_fallback"})], info
