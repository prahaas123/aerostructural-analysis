from maneuvers import balance, pitch_check, roll, sideslip
from maneuvers.balance import case_name, ctrl_tag

MANEUVERS = (balance, roll, pitch_check, sideslip)
MANEUVER_ORDER = {m.NAME: i for i, m in enumerate(MANEUVERS)}
_TRIMMERS = {m.NAME: m.trim for m in MANEUVERS}


def validate_loads(loads):
    for m in MANEUVERS:
        if hasattr(m, "validate"):
            m.validate(loads)


def all_cases(conds, rcfg):
    return [c for m in MANEUVERS for c in m.cases(conds, rcfg)]


def needs_inertia(cases):
    return any(
        (c["maneuver"] == pitch_check.NAME and c["q_dot_target"] is not None)
        or (c["maneuver"] == roll.NAME and c["p_dot_target"] is not None)
        for c in cases
    )


needs_iyy = needs_inertia


def req_surfaces(rcfg):
    return {rcfg[m.NAME]["surface"] for m in MANEUVERS if rcfg.get(m.NAME) and "surface" in rcfg[m.NAME]}


def trim(aero, case, **ctx):
    return _TRIMMERS[case["maneuver"]](aero, case, **ctx)
