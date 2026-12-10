"""Network-specific view of the configuration.

The 33- and 69-bus feeders use the configuration as written. The larger feeder
named in `larger_system` is studied with more aggregators and a proportionally
larger fleet: `for_network` returns a copy in which the aggregator set is
replaced and every fleet size (scenarios and curriculum) is multiplied by
`fleet_factor`. Nothing else changes, so the controller, its hyper-parameters
and the scenario definitions are the same on every feeder.
"""
from __future__ import annotations

import copy


def for_network(cfg: dict, network: str) -> dict:
    ov = cfg.get("larger_system") or {}
    if network != ov.get("network"):
        return cfg
    c = copy.deepcopy(cfg)
    f = int(ov["fleet_factor"])
    c["aggregators"].update(ov["aggregators"])
    for sc in c["evaluation"]["scenarios"].values():
        sc["n_ev"] = int(sc["n_ev"]) * f
    for st in c["curriculum"]["stages"]:
        if "n_ev" in st:
            st["n_ev"] = int(st["n_ev"]) * f
        else:
            st["n_ev_range"] = [int(v) * f for v in st["n_ev_range"]]
    c["curriculum"]["curt_max_kwh"] = c["curriculum"]["curt_max_kwh"] * f
    return c
