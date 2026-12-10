import math

import numpy as np

from maneuvers import balance

NAME = "sideslip"
RHO0 = 1.225
BETA_MAX_DEFAULT = 15.0


def validate(loads):
    cfg = loads.get(NAME)
    if cfg is None:
        return
    lfs = cfg.get("load_factors", [1.0])
    if not (isinstance(lfs, list) and lfs and all(isinstance(x, (int, float)) for x in lfs)):
        raise SystemExit("loads.sideslip.load_factors must be a non-empty list of numbers")
    sched = cfg.get("beta_schedule")
    has_deg = isinstance(cfg.get("beta_deg"), (int, float))
    has_gust = isinstance(cfg.get("gust_eas_m_s"), (int, float))
    has_sched = isinstance(sched, list) and len(sched) > 0 and all(
        isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(x, (int, float)) for x in pt) for pt in sched
    )
    if not (has_deg or has_gust or has_sched):
        raise SystemExit("loads.sideslip requires beta_deg, gust_eas_m_s, or non-empty [mach, deg] beta_schedule")


def cases(conds, rcfg):
    cfg = rcfg.get(NAME)
    if not cfg:
        return []
    lfs = cfg.get("load_factors", [1.0])
    bmax = float(cfg.get("beta_max_deg", BETA_MAX_DEFAULT))
    gust = float(cfg["gust_eas_m_s"]) if "gust_eas_m_s" in cfg else None
    sched = sorted(cfg["beta_schedule"]) if cfg.get("beta_schedule") else None
    sx, sy = ([p[0] for p in sched], [p[1] for p in sched]) if sched else (None, None)
    out = []
    for c in conds:
        if gust is not None:
            v_eas = math.sqrt(max(2.0 * c["q"] / RHO0, 1e-6))
            beta = math.degrees(math.atan2(gust, v_eas))
            beta = round(float(np.clip(beta, -bmax, bmax)), 2)
        elif sched is not None:
            beta = round(float(np.interp(c["mach"], sx, sy)), 2)
        else:
            beta = round(float(cfg["beta_deg"]), 2)
        for n in lfs:
            n = float(n)
            out.append(dict(c, name=balance.case_name(c, f"yaw_n{n:+g}"),
                            maneuver=NAME, beta_deg=beta, n_target=n))
    return out


def trim(aero, c, **_):
    return balance.trim(aero, c, beta=c["beta_deg"])
