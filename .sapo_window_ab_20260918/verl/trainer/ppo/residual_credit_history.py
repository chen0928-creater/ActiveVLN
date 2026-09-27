"""CPU, lagged signed group contrasts. Bootstrap quantiles are not guarantees.

This is only an upper cap on a freshly fitted current-group coefficient;
history never supplies the transition labels or a standalone actor reward.
"""
import copy
import math
from collections import defaultdict

import numpy as np


HISTORY_SCHEMA = "activevln.residual_credit.history_cap.v1"
STATE_SCHEMA = "activevln.residual_credit.v2"
LEGACY_SCHEMA = "activevln.residual_credit.v1"
DEFAULTS = dict(capacity=32, min_groups=8, max_age_steps=20,
                bootstrap_samples=1000, lower_quantile=0.1, seed=2026)


def canonical_config(config):
    config = copy.deepcopy(dict(config))
    history = dict(config.pop("history_cap", {}) or {})
    if history.get("enable", False):
        unknown = set(history) - set(DEFAULTS) - {"enable"}
        if unknown:
            raise ValueError(f"unknown RCR history options: {sorted(unknown)}")
        config["history_cap"] = {**DEFAULTS, **history, "enable": True}
    return config  # disabled defaults must not invalidate legacy checkpoints


class ResidualCreditHistory:
    def __init__(self, config):
        self.config = canonical_config(config)["history_cap"]
        c = self.config
        for key in ("capacity", "min_groups", "max_age_steps", "bootstrap_samples", "seed"):
            if isinstance(c[key], bool) or not isinstance(c[key], int):
                raise ValueError(f"history {key} must be an integer")
        if not (2 <= c["min_groups"] <= c["capacity"] and c["max_age_steps"] >= 1
                and c["bootstrap_samples"] >= 100 and 0 < c["lower_quantile"] < .5):
            raise ValueError("invalid RCR history window/bootstrap settings")
        self.rng = np.random.default_rng(c["seed"])
        self.records = {}
        self.last_step = 0
        self.active_step = None
        self.frozen = {}
        self.pending = {}

    @staticmethod
    def key(kind, length_bin, is_rbs):
        if isinstance(length_bin, bool) or length_bin not in range(5):
            raise ValueError(f"history requires a valid source length bin, got {length_bin}")
        return f"{'rbs' if is_rbs else 'normal'}|B{int(length_bin)}|{kind}"

    def begin_step(self, step):
        if self.active_step is not None or step != self.last_step + 1:
            raise RuntimeError("history requires consecutive optimizer steps and no uncommitted batch")
        self.active_step = int(step)
        self.frozen = {}
        for key in sorted(self.records):
            rows = [r for r in self.records[key] if step - r["step"] <= self.config["max_age_steps"]]
            self.records[key] = rows
            values = np.array([r["beta"] for r in rows], dtype=np.float64)
            ready = len(rows) >= self.config["min_groups"]
            lower = None
            if ready:
                means = self.rng.choice(values, size=(self.config["bootstrap_samples"], len(values))).mean(axis=1)
                lower = float(np.quantile(means, self.config["lower_quantile"]))
            self.frozen[key] = dict(count=len(rows), ready=ready, lower=lower,
                                    cap=max(0., lower) if ready else 0.,
                                    mean=float(values.mean()) if len(values) else None,
                                    oldest_age=step - rows[0]["step"] if rows else None)

    def cap(self, key):
        if self.active_step is None:
            raise RuntimeError("history caps must be frozen before batch fitting")
        return copy.deepcopy(self.frozen.get(key, dict(count=0, ready=False, lower=None,
                                                       cap=0., mean=None, oldest_age=None)))

    def observe_group(self, uid, edges):
        if self.active_step is None or str(uid) in self.pending:
            raise RuntimeError("history group observed outside step or duplicate group uid")
        by_key = defaultdict(list)
        for e in edges:
            if e["mixed"] and e["supported"]:
                beta = float(e["beta_raw"])
                if not math.isfinite(beta):
                    raise ValueError("nonfinite signed historical beta")
                by_key[e["history_key"]].append(beta)
        # Repeated milestones of one type in one G4 are ONE statistical unit.
        self.pending[str(uid)] = {key: float(np.mean(v)) for key, v in by_key.items()}

    def commit(self, step):
        if step != self.active_step:
            raise RuntimeError("history commit does not match successful actor step")
        added = 0
        for uid, observations in self.pending.items():
            for key, beta in observations.items():
                rows = self.records.setdefault(key, [])
                rows.append(dict(step=int(step), uid=uid, beta=beta))
                del rows[:-self.config["capacity"]]
                added += 1
        self.last_step = int(step)
        self.active_step = None
        self.pending = {}
        self.frozen = {}
        return {"residual_credit/history_observations_committed": added,
                "residual_credit/history_records": sum(map(len, self.records.values()))}

    def state_dict(self):
        if self.active_step is not None:
            raise RuntimeError("cannot checkpoint history before actor update commits")
        return copy.deepcopy(dict(schema_version=HISTORY_SCHEMA, config=self.config,
                                  last_step=self.last_step, records=self.records,
                                  rng_state=self.rng.bit_generator.state))

    def load_state_dict(self, state, step):
        if (self.active_step is not None or state.get("schema_version") != HISTORY_SCHEMA
                or state.get("config") != self.config or state.get("last_step") != step):
            raise RuntimeError("history checkpoint config/optimizer step mismatch")
        records = copy.deepcopy(state["records"])
        for key, rows in records.items():
            if not isinstance(key, str) or len(rows) > self.config["capacity"]:
                raise ValueError("invalid history key/capacity")
            previous, seen = 0, set()
            for row in rows:
                identity = (row["step"], row["uid"])
                if (not previous <= row["step"] <= step or row["step"] <= 0
                        or identity in seen or not math.isfinite(row["beta"])):
                    raise ValueError("invalid historical group record")
                previous = row["step"]
                seen.add(identity)
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self.records, self.rng, self.last_step = records, rng, int(step)


def make_credit_checkpoint(config, step, history=None):
    config = canonical_config(config)
    enabled = "history_cap" in config
    if enabled != (history is not None):
        raise RuntimeError("RCR history config/controller mismatch")
    state = dict(schema_version=STATE_SCHEMA if enabled else LEGACY_SCHEMA,
                 diagnostic_only=not enabled, step=int(step), config=config)
    if enabled:
        if history.last_step != step:
            raise RuntimeError("RCR history not committed at checkpoint step")
        state["history"] = history.state_dict()
    return state


def restore_credit_checkpoint(state, config, step, history=None):
    config = canonical_config(config)
    enabled = "history_cap" in config
    if (enabled != (history is not None)
            or state.get("schema_version") != (STATE_SCHEMA if enabled else LEGACY_SCHEMA)
            or state.get("diagnostic_only") is not (not enabled)
            or state.get("step") != step or canonical_config(state.get("config", {})) != config):
        raise RuntimeError("RCR resume provenance/config does not match; refuse silent objective change")
    if enabled:
        history.load_state_dict(state["history"], step)
