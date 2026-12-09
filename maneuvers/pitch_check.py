import numpy as np

import build_structure as bs
from maneuvers import balance

NAME = "pitch_check"
QDOT_TOL = 0.25
DEFLECTION_MAX_DEFAULT = 25.0


def validate(loads):
    cfg = loads.get(NAME)
    if cfg is None:
        return
    balance.normalize_surface(cfg, f"loads.{NAME}", bs.CONTROL_SURFACES)
    pcases = cfg.get("cases")
    if not (isinstance(pcases, list) and pcases):
        raise SystemExit("loads.pitch_check.cases must be a non-empty list")
    for i, pc in enumerate(pcases):
        if not isinstance(pc.get("n"), (int, float)):
            raise SystemExit(f"loads.pitch_check.cases[{i}] requires numeric 'n'")
        if not (isinstance(pc.get("q_dot_rad_s2"), (int, float)) or isinstance(pc.get("deflection_deg"), (int, float))):
            raise SystemExit(f"loads.pitch_check.cases[{i}] requires 'q_dot_rad_s2' or 'deflection_deg'")


def cases(conds, rcfg):
    pitch = rcfg.get(NAME)
    if not pitch:
        return []
    surf = pitch["surface"]
    dmax = float(pitch.get("deflection_max_deg", DEFLECTION_MAX_DEFAULT))
    out = []
    for pc in pitch["cases"]:
        n = float(pc["n"])
        tag = pc.get("name", f"pitch_n{n:+g}")
        qdot = float(pc["q_dot_rad_s2"]) if "q_dot_rad_s2" in pc else None
        pdeg = float(pc["deflection_deg"]) if "deflection_deg" in pc else None
        for c in conds:
            out.append(dict(c, name=balance.case_name(c, tag), maneuver=NAME,
                            surface=surf, n_target=n, q_dot_target=qdot, pitch_deg=pdeg, deflection_max=dmax))
    return out


def _result(p, capped, surf, delta):
    return dict(p, capped=capped, delta_deg=delta, ctrl_key=balance.ctrl_tag((surf, "pitch", delta)))


def trim(aero, c, iyy=None, **_):
    if c["pitch_deg"] is not None and c["q_dot_target"] is None:
        return balance.trim(aero, c, ctrl=(c["surface"], "pitch", c["pitch_deg"]))

    surf, dmax = c["surface"], c["deflection_max"]
    fz_t = c["n_target"] * aero.weight / c["q"]
    my_t = iyy * c["q_dot_target"] / c["q"]
    a0, a1 = aero.alpha_start
    d1 = min(5.0, dmax)
    p0 = aero.point(c, a0, None)
    pa = aero.point(c, a1, None)
    pd = aero.point(c, a0, (surf, "pitch", d1))
    J = np.array([
        [(pa["fz_unit_q"] - p0["fz_unit_q"]) / (a1 - a0), (pd["fz_unit_q"] - p0["fz_unit_q"]) / d1],
        [(pa["my_unit_q"] - p0["my_unit_q"]) / (a1 - a0), (pd["my_unit_q"] - p0["my_unit_q"]) / d1],
    ])

    a, d, p = a0, 0.0, p0
    q_tol = max(QDOT_TOL, 0.02 * abs(c["q_dot_target"]))
    seen = {(round(a0, 3), 0.0)}
    for _ in range(balance.MAX_TRIM_ITER):
        rhs = np.array([fz_t - p["fz_unit_q"], my_t - p["my_unit_q"]])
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
        p_new = aero.point(c, a_new, (surf, "pitch", d_new))
        ok_n = abs(p_new["fz_unit_q"] - fz_t) * c["q"] / aero.weight <= balance.N_TOL
        ok_q = abs(p_new["my_unit_q"] * c["q"] / iyy - c["q_dot_target"]) <= q_tol
        if ok_n and ok_q:
            return _result(p_new, False, surf, d_new)

        a_pin = abs(a_new) == aero.alpha_max and (fz_t - p_new["fz_unit_q"]) * (J[0, 0] * np.sign(a_new)) > 0
        d_pin = abs(d_new) == dmax and (my_t - p_new["my_unit_q"]) * (J[1, 1] * np.sign(d_new)) > 0
        if (ok_n and d_pin) or (ok_q and a_pin) or (a_pin and d_pin) or (a_new, d_new) in seen:
            return _result(p_new, True, surf, d_new)
        seen.add((a_new, d_new))

        s = np.array([a_new - a, d_new - d])
        if s.dot(s) > 1e-10:
            y = np.array([p_new["fz_unit_q"] - p["fz_unit_q"], p_new["my_unit_q"] - p["my_unit_q"]])
            J = J + np.outer(y - J @ s, s) / s.dot(s)
        a, d, p = a_new, d_new, p_new

    if abs(a) == aero.alpha_max or abs(d) == dmax:
        return _result(p, True, surf, d)
    raise SystemExit(f"{c['name']}: no (alpha, delta) found for n {c['n_target']:+g}, q_dot {c['q_dot_target']:+g}")
