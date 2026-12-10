import numpy as np

import build_structure as bs
from maneuvers import balance

NAME = "roll"
PDOT_TOL = 0.5
DEFLECTION_MAX_DEFAULT = 25.0


def validate(loads):
    cfg = loads.get(NAME)
    if cfg is None:
        return
    balance.normalize_surface(cfg, f"loads.{NAME}", bs.CONTROL_SURFACES)
    if not (isinstance(cfg.get("load_factors"), list) and cfg["load_factors"]):
        raise SystemExit("loads.roll.load_factors must be a non-empty list")
    sched = cfg.get("deflection_schedule")
    has_pdot = isinstance(cfg.get("p_dot_rad_s2"), (int, float))
    has_deg = isinstance(cfg.get("deflection_deg"), (int, float))
    has_sched = isinstance(sched, list) and len(sched) > 0 and all(
        isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(x, (int, float)) for x in pt) for pt in sched
    )
    if not (has_pdot or has_deg or has_sched):
        raise SystemExit("loads.roll requires p_dot_rad_s2, deflection_deg, or non-empty [mach, deg] deflection_schedule")


def cases(conds, rcfg):
    cfg = rcfg.get(NAME)
    if not cfg:
        return []
    surf = cfg["surface"]
    pdot = float(cfg["p_dot_rad_s2"]) if "p_dot_rad_s2" in cfg else None
    dmax = float(cfg.get("deflection_max_deg", DEFLECTION_MAX_DEFAULT))
    sched = sorted(cfg["deflection_schedule"]) if cfg.get("deflection_schedule") else None
    sx, sy = ([p[0] for p in sched], [p[1] for p in sched]) if sched else (None, None)
    out = []
    for c in conds:
        da = None if pdot is not None else (round(float(np.interp(c["mach"], sx, sy)), 2) if sched else float(cfg["deflection_deg"]))
        for n in cfg["load_factors"]:
            n = float(n)
            out.append(dict(c, name=balance.case_name(c, f"roll_n{n:+g}"),
                            maneuver=NAME, surface=surf, roll_deg=da, p_dot_target=pdot,
                            deflection_max=dmax, n_target=n))
    return out


def _result(p, capped, surf, delta):
    return dict(p, capped=capped, delta_deg=delta, ctrl_key=balance.ctrl_tag((surf, "roll", delta)))


def trim(aero, c, ixx=None, **_):
    if c["p_dot_target"] is None:
        return balance.trim(aero, c, ctrl=(c["surface"], "roll", c["roll_deg"]))

    surf, dmax = c["surface"], c["deflection_max"]
    fz_t = c["n_target"] * aero.weight / c["q"]
    mx_t = ixx * c["p_dot_target"] / c["q"]
    a0, a1 = aero.alpha_start
    d1 = min(5.0, dmax)
    p0 = aero.point(c, a0, None)
    pa = aero.point(c, a1, None)
    pd = aero.point(c, a0, (surf, "roll", d1))
    J = np.array([
        [(pa["fz_unit_q"] - p0["fz_unit_q"]) / (a1 - a0), (pd["fz_unit_q"] - p0["fz_unit_q"]) / d1],
        [(pa["mx_unit_q"] - p0["mx_unit_q"]) / (a1 - a0), (pd["mx_unit_q"] - p0["mx_unit_q"]) / d1],
    ])

    a, d, p = a0, 0.0, p0
    p_tol = max(PDOT_TOL, 0.02 * abs(c["p_dot_target"]))
    seen = {(round(a0, 3), 0.0)}
    for _ in range(balance.MAX_TRIM_ITER):
        rhs = np.array([fz_t - p["fz_unit_q"], mx_t - p["mx_unit_q"]])
        try:
            da, dd = np.linalg.solve(J, rhs)
        except np.linalg.LinAlgError:
            da, dd = np.linalg.lstsq(J, rhs, rcond=None)[0]
        a_new = float(np.clip(a + da, -aero.alpha_max, aero.alpha_max))
        d_new = float(np.clip(d + dd, -dmax, dmax))
        if abs(d_new) == dmax and abs(a_new) < aero.alpha_max and abs(J[0, 0]) > 1e-12:
            a_new = float(np.clip(a + (rhs[0] - J[0, 1] * (d_new - d)) / J[0, 0], -aero.alpha_max, aero.alpha_max))
        elif abs(a_new) == aero.alpha_max and abs(d_new) < dmax and abs(J[1, 1]) > 1e-12:
            d_new = float(np.clip(d + (rhs[1] - J[1, 0] * (a_new - a)) / J[1, 1], -dmax, dmax))
        a_new, d_new = round(a_new, 3), round(d_new, 2)
        p_new = aero.point(c, a_new, (surf, "roll", d_new))
        ok_n = abs(p_new["fz_unit_q"] - fz_t) * c["q"] / aero.weight <= balance.N_TOL
        ok_p = abs(p_new["mx_unit_q"] * c["q"] / ixx - c["p_dot_target"]) <= p_tol
        if ok_n and ok_p:
            return _result(p_new, False, surf, d_new)

        a_pin = abs(a_new) == aero.alpha_max and (fz_t - p_new["fz_unit_q"]) * (J[0, 0] * np.sign(a_new)) > 0
        d_pin = abs(d_new) == dmax and (mx_t - p_new["mx_unit_q"]) * (J[1, 1] * np.sign(d_new)) > 0
        if (ok_n and d_pin) or (ok_p and a_pin) or (a_pin and d_pin) or (a_new, d_new) in seen:
            return _result(p_new, True, surf, d_new)
        seen.add((a_new, d_new))

        s = np.array([a_new - a, d_new - d])
        if s.dot(s) > 1e-10:
            y = np.array([p_new["fz_unit_q"] - p["fz_unit_q"], p_new["mx_unit_q"] - p["mx_unit_q"]])
            J = J + np.outer(y - J @ s, s) / s.dot(s)
        a, d, p = a_new, d_new, p_new

    if abs(a) == aero.alpha_max or abs(d) == dmax:
        return _result(p, True, surf, d)
    raise SystemExit(f"{c['name']}: no (alpha, delta) found for n {c['n_target']:+g}, p_dot {c['p_dot_target']:+g}")
