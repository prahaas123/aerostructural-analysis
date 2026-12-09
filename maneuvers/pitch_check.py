import numpy as np

from maneuvers import balance

QDOT_TOL = 0.25
DEFLECTION_MAX_DEFAULT = 25.0
MAX_TRIM_ITER = 8


def cases(conds, rcfg):
    pitch = rcfg.get("pitch_check")
    if not pitch:
        return []
    surf = pitch["surface"].strip().lower()
    dmax = float(pitch.get("deflection_max_deg", DEFLECTION_MAX_DEFAULT))
    out = []
    for pc in pitch["cases"]:
        n = float(pc["n"])
        tag = pc.get("name", f"pitch_n{n:+g}")
        qdot = float(pc["q_dot_rad_s2"]) if "q_dot_rad_s2" in pc else None
        pdeg = float(pc["deflection_deg"]) if "deflection_deg" in pc else None
        for c in conds:
            out.append(dict(c, name=f"M{c['mach']:g}_{tag}_h{c['alt'] / 1000:g}", maneuver="pitch_check",
                            surface=surf, n_target=n, q_dot_target=qdot, pitch_deg=pdeg, deflection_max=dmax))
    return out


def trim(aero, c, iyy=None):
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
    for _ in range(MAX_TRIM_ITER):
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
        ctrl_key = f"{surf}_pitch{d_new:+g}"
        p_new = aero.point(c, a_new, (surf, "pitch", d_new))
        ok_n = abs(p_new["fz_unit_q"] - fz_t) * c["q"] / aero.weight <= balance.N_TOL
        ok_q = abs(p_new["my_unit_q"] * c["q"] / iyy - c["q_dot_target"]) <= q_tol
        if ok_n and ok_q:
            return dict(p_new, capped=False, delta_deg=d_new, ctrl_key=ctrl_key)

        a_pin = abs(a_new) == aero.alpha_max and (fz_t - p_new["fz_unit_q"]) * (J[0, 0] * np.sign(a_new)) > 0
        d_pin = abs(d_new) == dmax and (my_t - p_new["my_unit_q"]) * (J[1, 1] * np.sign(d_new)) > 0
        if (ok_n and d_pin) or (ok_q and a_pin) or (a_pin and d_pin):
            return dict(p_new, capped=True, delta_deg=d_new, ctrl_key=ctrl_key)
        if (a_new, d_new) in seen:
            return dict(p_new, capped=True, delta_deg=d_new, ctrl_key=ctrl_key)
        seen.add((a_new, d_new))

        s = np.array([a_new - a, d_new - d])
        if s.dot(s) > 1e-10:
            y = np.array([p_new["fz_unit_q"] - p["fz_unit_q"], p_new["my_unit_q"] - p["my_unit_q"]])
            J = J + np.outer(y - J @ s, s) / s.dot(s)
        a, d, p = a_new, d_new, p_new

    if abs(a) == aero.alpha_max or abs(d) == dmax:
        return dict(p, capped=True, delta_deg=d, ctrl_key=f"{surf}_pitch{d:+g}")
    raise SystemExit(f"{c['name']}: no (alpha, delta) found for n {c['n_target']:+g}, q_dot {c['q_dot_target']:+g}")
