import math

import build_structure as bs
import maneuvers
import structure_model as sm

G0 = 9.80665


def build_strength_table(mats_cfg):
    out = {}
    for name, m in mats_cfg.items():
        f = m.get("failure")
        if not f:
            continue
        crit = f.get("criterion", "von_mises")
        if crit == "tsai_wu":
            out[name] = dict(kind="ply", Xt=f["Xt_MPa"] * 1e6, Xc=f["Xc_MPa"] * 1e6,
                             Yt=f["Yt_MPa"] * 1e6, Yc=f["Yc_MPa"] * 1e6, S=f["S_MPa"] * 1e6)
        elif crit == "core":
            out[name] = dict(kind="core", Xt=f["Xt_MPa"] * 1e6, Xc=f["Xc_MPa"] * 1e6, S=f["S_MPa"] * 1e6)
        elif crit in ("von_mises", "axial"):
            sy = f.get("Sy_MPa")
            xt = f.get("Xt_MPa", sy)
            xc = f.get("Xc_MPa", sy if sy is not None else xt)
            if xt is None or xc is None:
                raise SystemExit(f"material '{name}' failure requires Xt_MPa/Xc_MPa or Sy_MPa")
            out[name] = dict(kind="iso", Xt=float(xt) * 1e6, Xc=float(xc) * 1e6)
        else:
            raise SystemExit(f"material '{name}' has unsupported failure criterion '{crit}'")
    return out


def compute_reference(vsp3, bodies, ref_cfg):
    ref_cfg = ref_cfg or {}
    s_ref, c_ref, b_ref = ref_cfg.get("S_ref_m2"), ref_cfg.get("c_ref_m"), ref_cfg.get("b_ref_m")
    if s_ref is not None and c_ref is not None and b_ref is not None:
        return float(s_ref), float(c_ref), float(b_ref)
    wing_info = next((info for info in bodies.values() if info["type"] == "wing"), None) or next(
        (info for info in bodies.values() if info["aero"]), None)
    if wing_info is None:
        raise SystemExit("cannot auto-compute aircraft.reference without a wing/aero body")
    v = sm.vsp()
    v.ClearVSPModel()
    v.ReadVSPFile(vsp3)
    gid = next((g for g in v.FindGeoms() if v.GetGeomName(g) == wing_info["geom"]), None)
    if gid is None:
        raise SystemExit(f"reference geom '{wing_info['geom']}' not found in {vsp3}")
    p = sm.parms(gid)
    return (float(p["TotalArea"]) if s_ref is None else float(s_ref),
            float(p["TotalChord"]) if c_ref is None else float(c_ref),
            float(p["TotalSpan"]) if b_ref is None else float(b_ref))


def load_run_config(cfg, vsp3_path, args):
    ac, ld = cfg.get("aircraft") or {}, cfg.get("loads") or {}
    if "mtow_kg" not in ac and args.mtow is None:
        raise SystemExit("inputs.json missing aircraft.mtow_kg")
    if "cg_x_m" not in ac and args.cg_x is None:
        raise SystemExit("inputs.json missing aircraft.cg_x_m")
    if not ld.get("load_factors"):
        raise SystemExit("inputs.json missing loads.load_factors")
    if "fos" not in ld and args.fos is None:
        raise SystemExit("inputs.json missing loads.fos")
    if "alpha_max_deg" not in ld:
        raise SystemExit("inputs.json missing loads.alpha_max_deg")
    if not cfg.get("flight_conditions"):
        raise SystemExit("inputs.json missing flight_conditions")
    maneuvers.validate_loads(ld)

    bodies = {k: dict(info, aero=bool(info.get("aero", info["type"] in ("wing", "htail", "canard"))))
              for k, info in bs.active_bodies(cfg).items()}
    aero_geoms = tuple(b["geom"] for b in bodies.values() if b["aero"])
    if not aero_geoms:
        raise SystemExit("at least one active body must have aero=true for VSPAERO")

    s_ref, c_ref, b_ref = compute_reference(vsp3_path, bodies, ac.get("reference"))
    return dict(
        mtow=float(args.mtow if args.mtow is not None else ac["mtow_kg"]),
        cg_x=float(args.cg_x if args.cg_x is not None else ac["cg_x_m"]),
        fos=float(args.fos if args.fos is not None else ld["fos"]),
        load_factors=[float(n) for n in ld["load_factors"]],
        alpha_max=float(ld["alpha_max_deg"]),
        alpha_start=tuple(float(a) for a in ld.get("alpha_start_deg", [0.0, 2.0])),
        s_ref=s_ref, c_ref=c_ref, b_ref=b_ref,
        bodies=bodies, aero_geoms=aero_geoms,
        roll=ld.get("roll"), pitch_check=ld.get("pitch_check"), sideslip=ld.get("sideslip"),
        strength=build_strength_table(cfg["materials"]),
        flight_conditions=cfg["flight_conditions"],
    )


def isa(h):
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        p = 101325.0 * (T / 288.15) ** 5.255877
    else:
        T = 216.65
        p = 22632.06 * math.exp(-G0 * (h - 11000.0) / (287.05287 * T))
    return T, p, p / (287.05287 * T)


def flight_conditions(rcfg):
    conds = {}
    for r in rcfg["flight_conditions"]:
        M, h = float(r["mach"]), float(r["altitude_m"])
        if (M, h) in conds:
            continue
        T, p, rho = isa(h)
        mu = 1.458e-6 * T ** 1.5 / (T + 110.4)
        conds[(M, h)] = dict(mach=M, alt=h, q=0.7 * p * M * M,
                             re=rho * M * math.sqrt(1.4 * 287.05287 * T) * rcfg["c_ref"] / mu)
    return sorted(conds.values(), key=lambda c: (c["mach"], c["alt"]))


def load_cases(conds, rcfg, selection):
    cases = maneuvers.all_cases(conds, rcfg)
    if selection == "all":
        return cases
    alias = {"sym": "balance", "pitch": "pitch_check", "yaw": "sideslip", "rudder": "sideslip", "beta": "sideslip"}
    keys = {alias.get(k, k) for k in selection.split(",")}
    out = [c for c in cases if c["name"] in keys or f"M{c['mach']:g}" in keys or c["maneuver"] in keys]
    if not out:
        raise SystemExit(f"no case matches {selection}; names look like {cases[0]['name']}")
    return out
