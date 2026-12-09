import numpy as np

import build_structure as bs
from maneuvers import balance

NAME = "roll"


def validate(loads):
    cfg = loads.get(NAME)
    if cfg is None:
        return
    balance.normalize_surface(cfg, f"loads.{NAME}", bs.CONTROL_SURFACES)
    if not (isinstance(cfg.get("load_factors"), list) and cfg["load_factors"]):
        raise SystemExit("loads.roll.load_factors must be a non-empty list")
    sched = cfg.get("deflection_schedule")
    has_deg = isinstance(cfg.get("deflection_deg"), (int, float))
    has_sched = isinstance(sched, list) and len(sched) > 0 and all(
        isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(x, (int, float)) for x in pt) for pt in sched
    )
    if not (has_deg or has_sched):
        raise SystemExit("loads.roll requires numeric deflection_deg or non-empty [mach, deg] deflection_schedule")


def cases(conds, rcfg):
    cfg = rcfg.get(NAME)
    if not cfg:
        return []
    surf = cfg["surface"]
    sched = sorted(cfg["deflection_schedule"]) if cfg.get("deflection_schedule") else None
    sx, sy = ([p[0] for p in sched], [p[1] for p in sched]) if sched else (None, None)
    out = []
    for c in conds:
        da = round(float(np.interp(c["mach"], sx, sy)), 2) if sched else float(cfg["deflection_deg"])
        for n in cfg["load_factors"]:
            n = float(n)
            out.append(dict(c, name=balance.case_name(c, f"roll_n{n:+g}"),
                            maneuver=NAME, surface=surf, roll_deg=da, n_target=n))
    return out


def trim(aero, c, **_):
    return balance.trim(aero, c, ctrl=(c["surface"], "roll", c["roll_deg"]))
