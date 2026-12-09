import numpy as np

NAME = "balance"
N_TOL = 0.01
MAX_TRIM_ITER = 8


def case_name(c, tag):
    return f"M{c['mach']:g}_{tag}_h{c['alt'] / 1000:g}"


def ctrl_tag(ctrl):
    return "balance" if ctrl is None else f"{ctrl[0]}_{ctrl[1]}{float(ctrl[2]):+g}"


def normalize_surface(cfg, ctx, allowed):
    surf = str(cfg.get("surface", "")).strip().lower()
    if surf not in allowed:
        raise SystemExit(f"{ctx}.surface must be one of {sorted(allowed)}")
    cfg["surface"] = surf
    return surf


def cases(conds, rcfg):
    return [dict(c, name=case_name(c, f"n{float(n):+g}"), maneuver=NAME, n_target=float(n))
            for c in conds for n in rcfg["load_factors"]]


def trim(aero, c, ctrl=None, **_):
    target = c["n_target"] * aero.weight / c["q"]
    pts = [aero.point(c, a, ctrl) for a in aero.alpha_start]
    seen = {p["alpha"] for p in pts}
    delta = 0.0 if ctrl is None else float(ctrl[2])
    tag = ctrl_tag(ctrl)
    for _ in range(MAX_TRIM_ITER):
        p1, p2 = pts[-2], pts[-1]
        if p2["fz_unit_q"] == p1["fz_unit_q"]:
            break
        a = p2["alpha"] + (target - p2["fz_unit_q"]) * (p2["alpha"] - p1["alpha"]) / (p2["fz_unit_q"] - p1["fz_unit_q"])
        a = round(float(np.clip(a, -aero.alpha_max, aero.alpha_max)), 3)
        p = aero.point(c, a, ctrl)
        ok = abs(p["fz_unit_q"] - target) * c["q"] / aero.weight <= N_TOL
        if not ok and abs(a) == aero.alpha_max and (target - p["fz_unit_q"]) * np.sign(a) > 0:
            return dict(p, capped=True, delta_deg=delta, ctrl_key=tag)
        if ok or a in seen:
            return dict(p, capped=False, delta_deg=delta, ctrl_key=tag)
        seen.add(a)
        pts.append(p)
    raise SystemExit(f"{c['name']}: no alpha found for n {c['n_target']:+g}")
