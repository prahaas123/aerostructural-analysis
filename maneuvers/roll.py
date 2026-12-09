import numpy as np

from maneuvers import balance


def cases(conds, rcfg):
    roll = rcfg.get("roll")
    if not roll:
        return []
    surf = roll["surface"].strip().lower()
    sched = sorted(roll["deflection_schedule"]) if roll.get("deflection_schedule") else None
    sx = [p[0] for p in sched] if sched else None
    sy = [p[1] for p in sched] if sched else None
    out = []
    for c in conds:
        da = round(float(np.interp(c["mach"], sx, sy)), 2) if sched else float(roll["deflection_deg"])
        for n in roll["load_factors"]:
            n = float(n)
            out.append(dict(c, name=f"M{c['mach']:g}_roll_n{n:+g}_h{c['alt'] / 1000:g}",
                            maneuver="roll", surface=surf, roll_deg=da, n_target=n))
    return out


def trim(aero, c):
    return balance.trim(aero, c, ctrl=(c["surface"], "roll", c["roll_deg"]))
