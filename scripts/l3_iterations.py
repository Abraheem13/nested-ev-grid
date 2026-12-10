#!/usr/bin/env python3
"""Power flows used by the Level-3 correction, per activation.

Re-runs stored evaluations with the activation log of the environment switched
on and writes artifacts/l3_iterations.json: for each case the number of
activations and the distribution of power flows per activation (mean, 95th
percentile, maximum), the share of activations that needed the curtailment
fallback and the share that restored the voltage target. Every re-run is checked
against the stored evaluation, so the statistics describe exactly the
reported results. The iteration limits in configs/base.yaml are justified by
these numbers.

  python scripts/l3_iterations.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch.set_num_threads(1)
ART = ROOT / "artifacts"
SEED = 0
CASES = [("nested", "S3"), ("nested", "S5"), ("nested", "S7"), ("uncoordinated+L3", "S3"),
         ("uncoordinated+L3", "S7")]
CHECK = ["cost_eur", "violation_rate_pct", "min_voltage_pu", "curtailed_kwh", "service_quality"]


def main():
    from nflev.env.charging_env import ChargingEnv
    from nflev.env.episode import make_episode
    from nflev.eval.methods import build
    from nflev.eval.runner import run_policy_episode
    cfg = yaml.safe_load(open(ROOT / "configs" / "base.yaml"))
    ev, v = cfg["evaluation"], cfg["voltage"]
    out = {"max_correction_iters": v["max_correction_iters"], "max_fallback_iters": v["max_fallback_iters"],
           "train_seed": SEED, "cases": {}}
    for method, scenario in CASES:
        learned = method == "nested"
        ckpt = ART / "runs" / f"nested_residential_ieee33_none_s{SEED}" / "model.pt" if learned else None
        stored = pd.read_csv(ART / "eval" / f"main__{method}__{scenario}__residential__ieee33__test__"
                                            f"s{SEED if learned else -1}.csv").set_index("episode")
        scen = dict(ev["scenarios"][scenario])
        n_ev = scen.pop("n_ev")
        policy, q_on, env_cfg = build(method, cfg, cfg["aggregators"]["n"], ckpt)
        env = ChargingEnv(env_cfg, "ieee33", q_control=q_on)
        log = []
        for j in range(ev["episodes"]):
            spec = make_episode(env_cfg, "residential", "test", n_ev, seed=ev["seed_base"] + j,
                                scenario=dict(scen), eval_index=j)
            env.l3_log = log
            m = run_policy_episode(env, policy, spec)
            bad = [k for k in CHECK if abs(float(m[k]) - float(stored.loc[j, k])) > 1e-9]
            if bad:
                raise SystemExit(f"{method} {scenario} day {j}: re-run differs from the stored evaluation in {bad}")
        it = np.array([r["iterations"] for r in log])
        cur = np.array([r["curtailed"] for r in log])
        out["cases"][f"{method}__{scenario}"] = {
            "activations": int(len(it)), "mean": float(it.mean()), "median": float(np.median(it)),
            "p95": float(np.percentile(it, 95)), "max": int(it.max()),
            "max_q_only": int(it[~cur].max()) if (~cur).any() else 0,
            "share_q_only_within_4_pct": float(100 * (it[~cur] <= 4).mean()) if (~cur).any() else float("nan"),
            "curtailed_pct": float(100 * cur.mean()),
            "restored_pct": float(100 * np.mean([r["restored"] for r in log])),
            "exhausted_pct": float(100 * np.mean([r["exhausted"] for r in log]))}
        print(method, scenario, json.dumps(out["cases"][f"{method}__{scenario}"]), flush=True)
    (ART / "l3_iterations.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
