import argparse
import json
import math
import os
import re
import numpy as np

import structure_model as sm

DEFAULT_INPUTS = os.path.join(sm.HERE, "inputs", "inputs.json")
DEFAULT_OUT = os.path.join(sm.WORK, "model_structure.vsp3")

LIFTING_TYPES = {"wing", "htail", "vtail", "canard"}
BODY_TYPES = {"fuselage", "boom", "pod"}
STRUCT_NAMES = {
    "wing": "Wing_Structure",
    "fuselage": "Fuselage_Structure",
    "vtail": "VTail_Structure",
    "htail": "HTail_Structure",
    "canard": "Canard_Structure",
}


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())


def fmt_coord(val):
    s = f"{val:.3f}".rstrip("0").rstrip(".") if abs(val) >= 1e-6 else "0"
    if "." not in s and abs(val) > 0:
        s = f"{val:.3f}"
    return s.replace("-", "m")


def struct_name_for(body_key):
    return STRUCT_NAMES.get(body_key, f"{sanitize(body_key).capitalize()}_Structure")


def load_inputs(path=DEFAULT_INPUTS):
    path = os.path.abspath(path)
    with open(path) as f:
        cfg = json.load(f)
    validate_inputs(cfg)
    base_dir = os.path.dirname(path)
    model_path = cfg["model"]
    if not os.path.isabs(model_path):
        model_path = os.path.abspath(os.path.join(base_dir, model_path))
    cfg["_inputs_path"] = path
    cfg["_model_path"] = model_path
    return cfg


def validate_inputs(cfg):
    for key in ("model", "bodies", "materials", "sections", "structures"):
        if key not in cfg:
            raise SystemExit(f"inputs.json missing required top-level key '{key}'")

    bodies = {k: v for k, v in cfg["bodies"].items() if v is not None}
    if not bodies:
        raise SystemExit("inputs.json must define at least one non-null entry in 'bodies'")

    for b, info in bodies.items():
        if "geom" not in info or "type" not in info:
            raise SystemExit(f"body '{b}' requires 'geom' and 'type'")
        if info["type"] not in (LIFTING_TYPES | BODY_TYPES):
            raise SystemExit(f"body '{b}' has unknown type '{info['type']}'")
        parent = info.get("attach_to")
        if parent is not None and parent not in bodies:
            raise SystemExit(f"body '{b}' attach_to='{parent}' is not an active body")
        if b not in cfg["structures"] or cfg["structures"][b] is None:
            raise SystemExit(f"active body '{b}' is missing its entry in 'structures'")

    mats = cfg["materials"]
    for name, m in mats.items():
        mt = m.get("type")
        if mt not in ("isotropic", "orthotropic"):
            raise SystemExit(f"material '{name}' type must be 'isotropic' or 'orthotropic'")
        if m.get("rho_kg_m3", 0) <= 0:
            raise SystemExit(f"material '{name}' must have rho_kg_m3 > 0")
        if mt == "isotropic":
            for k in ("E_MPa", "nu"):
                if k not in m:
                    raise SystemExit(f"isotropic material '{name}' missing '{k}'")
        else:
            for k in ("E1_MPa", "E2_MPa", "G12_MPa", "nu12"):
                if k not in m:
                    raise SystemExit(f"orthotropic material '{name}' missing '{k}'")

    secs = cfg["sections"]
    for name, s in secs.items():
        kind = s.get("kind")
        if kind == "shell":
            if s.get("material") not in mats:
                raise SystemExit(f"shell section '{name}' references unknown material '{s.get('material')}'")
            if s.get("t_mm", 0) <= 0:
                raise SystemExit(f"shell section '{name}' must have t_mm > 0")
        elif kind == "laminate":
            plies = s.get("plies") or []
            if not plies:
                raise SystemExit(f"laminate section '{name}' must have at least one ply")
            for i, p in enumerate(plies):
                if p.get("material") not in mats:
                    raise SystemExit(f"laminate '{name}' ply {i} references unknown material '{p.get('material')}'")
                if p.get("t_mm", 0) <= 0:
                    raise SystemExit(f"laminate '{name}' ply {i} must have t_mm > 0")
        elif kind == "beam":
            if s.get("material") not in mats:
                raise SystemExit(f"beam section '{name}' references unknown material '{s.get('material')}'")
            shape = s.get("shape")
            if shape == "rect":
                if s.get("height_mm", 0) <= 0 or s.get("width_mm", 0) <= 0:
                    raise SystemExit(f"rect beam '{name}' requires positive height_mm and width_mm")
            elif shape == "circ":
                if s.get("radius_mm", 0) <= 0:
                    raise SystemExit(f"circ beam '{name}' requires positive radius_mm")
            elif shape == "pipe":
                r, w = s.get("outer_radius_mm", 0), s.get("wall_mm", 0)
                if r <= 0 or w <= 0 or w >= r:
                    raise SystemExit(f"pipe beam '{name}' requires 0 < wall_mm < outer_radius_mm")
            elif shape == "box":
                h, b = s.get("height_mm", 0), s.get("width_mm", 0)
                tf = s.get("t_flange_mm", s.get("wall_mm", 0))
                tw = s.get("t_web_mm", s.get("wall_mm", 0))
                if h <= 0 or b <= 0 or tf <= 0 or tw <= 0 or 2 * tf >= h or 2 * tw >= b:
                    raise SystemExit(f"box beam '{name}' has invalid dimensions")
            else:
                raise SystemExit(f"beam section '{name}' has unsupported shape '{shape}'")
        elif kind in ("i_beam", "c_channel"):
            web, cap = s.get("web"), s.get("cap")
            if web not in secs or secs[web]["kind"] not in ("shell", "laminate"):
                raise SystemExit(f"{kind} section '{name}' web '{web}' must be a shell or laminate section")
            if cap not in secs or secs[cap]["kind"] != "beam":
                raise SystemExit(f"{kind} section '{name}' cap '{cap}' must be a beam section")
        else:
            raise SystemExit(f"section '{name}' has unsupported kind '{kind}'")

    def check_sec(sec_name, ctx, allow_kinds=None):
        if sec_name not in secs:
            raise SystemExit(f"{ctx}: unknown section '{sec_name}'")
        if allow_kinds and secs[sec_name]["kind"] not in allow_kinds:
            raise SystemExit(f"{ctx}: section '{sec_name}' has kind '{secs[sec_name]['kind']}', expected one of {sorted(allow_kinds)}")

    for b, info in bodies.items():
        st = cfg["structures"][b]
        check_sec(st.get("skin"), f"{b}.skin", {"shell", "laminate"})
        if info["type"] in LIFTING_TYPES:
            for sp in st.get("spars") or []:
                check_sec(sp.get("section"), f"{b}.spars.{sp.get('name', '?')}")
                if sp.get("cap"):
                    check_sec(sp["cap"], f"{b}.spars.{sp.get('name', '?')}.cap", {"beam"})
            ribs = st.get("ribs")
            if ribs:
                if "section" in ribs:
                    check_sec(ribs["section"], f"{b}.ribs.section")
                if ribs.get("cap"):
                    check_sec(ribs["cap"], f"{b}.ribs.cap", {"beam"})
                for i, r in enumerate(ribs.get("stations") or []):
                    sec = r.get("section", ribs.get("section"))
                    check_sec(sec, f"{b}.ribs.stations[{i}]")
                    if r.get("cap"):
                        check_sec(r["cap"], f"{b}.ribs.stations[{i}].cap", {"beam"})
        else:
            for group in ("bulkheads", "frames"):
                grp = st.get(group)
                if not grp:
                    continue
                if "section" in grp:
                    check_sec(grp["section"], f"{b}.{group}.section")
                if grp.get("cap"):
                    check_sec(grp["cap"], f"{b}.{group}.cap", {"beam"})
                for i, item in enumerate(grp.get("stations") or []):
                    sec = item.get("section", grp.get("section"))
                    check_sec(sec, f"{b}.{group}.stations[{i}]")
                    if item.get("cap"):
                        check_sec(item["cap"], f"{b}.{group}.stations[{i}].cap", {"beam"})
            longs = st.get("longerons")
            if longs:
                check_sec(longs.get("section"), f"{b}.longerons.section")


def _p3(vec):
    return np.array([vec.x(), vec.y(), vec.z()], dtype=float)


class WingSpanMap:
    def __init__(self, geom_id, body_type):
        v = sm.vsp()
        self.geom_id = geom_id
        self.body_type = body_type
        u_grid = np.linspace(0.0, 1.0, 801)
        pts = np.array([_p3(v.CompPnt01(geom_id, 0, float(u), 0.25)) for u in u_grid])
        ptp_y = float(np.ptp(pts[:, 1]))
        ptp_z = float(np.ptp(pts[:, 2]))
        if body_type == "vtail":
            self.axis = 2 if ptp_z >= 0.5 * ptp_y else 1
        else:
            self.axis = 1 if ptp_y >= 0.5 * ptp_z else 2

        coord = pts[:, self.axis]
        self.s_root = float(coord[0])
        self.s_tip = float(coord[-1])
        self.sign = 1.0 if self.s_tip >= self.s_root else -1.0
        s = self.sign * (coord - self.s_root)
        self.span = float(s.max())
        if self.span <= 1e-9:
            raise SystemExit(f"lifting surface geom '{v.GetGeomName(geom_id)}' has zero span")

        tol = 1e-5 * self.span
        above = np.where(s > tol)[0]
        at_tip = np.where(s >= self.span - tol)[0]
        i0 = max(0, int(above[0]) - 1) if len(above) else 0
        i1 = int(at_tip[0]) if len(at_tip) else len(u_grid) - 1
        self.u_root = float(u_grid[i0])
        self.u_tip = float(u_grid[i1])

        # Refine u_root and u_tip against exact panel count when standard caps are present
        xs = v.GetXSecSurf(geom_id, 0)
        n_panels = max(1, v.GetNumXSec(xs) - 1)
        self.break_etas = []
        if n_panels > 1:
            for k in range(1, n_panels):
                ub = self.u_root + k * (self.u_tip - self.u_root) / n_panels
                sb = self._s_at_u(ub)
                eta_b = sb / self.span
                if 0.01 < eta_b < 0.99:
                    self.break_etas.append(float(eta_b))

    def _s_at_u(self, u):
        p = _p3(sm.vsp().CompPnt01(self.geom_id, 0, float(u), 0.25))
        return self.sign * (p[self.axis] - self.s_root)

    def u_from_eta(self, eta):
        eta = float(np.clip(eta, 0.0, 1.0))
        if eta <= 0.0:
            return self.u_root
        if eta >= 1.0:
            return self.u_tip
        target = eta * self.span
        lo, hi = self.u_root, self.u_tip
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self._s_at_u(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def u_from_pos(self, pos_m):
        return self.u_from_eta(pos_m / self.span)

    def eta_from_pos(self, pos_m):
        return float(np.clip(pos_m / self.span, 0.0, 1.0))

    def pos_from_eta(self, eta):
        return float(eta) * self.span

    def is_curved_between(self, eta0, eta1, xoc0, xoc1):
        v = sm.vsp()
        def spar_pt(eta, xoc):
            u = self.u_from_eta(eta)
            p_le = _p3(v.CompPnt01(self.geom_id, 0, u, 0.5))
            p_te = _p3(v.CompPnt01(self.geom_id, 0, u, 0.0))
            return p_le + xoc * (p_te - p_le)
        p0 = spar_pt(eta0, xoc0)
        p1 = spar_pt(eta1, xoc1)
        pm = spar_pt(0.5 * (eta0 + eta1), 0.5 * (xoc0 + xoc1))
        d = p1 - p0
        l2 = float(d.dot(d))
        if l2 < 1e-12:
            return False
        t = np.clip((pm - p0).dot(d) / l2, 0.0, 1.0)
        dev = float(np.linalg.norm(pm - (p0 + t * d)))
        return dev > 2e-4 * max(self.span, 1e-3)

    @property
    def axis_char(self):
        return "z" if self.axis == 2 else "y"


def compute_auto_root_trim(child_gid, span_map, parent_gid):
    v = sm.vsp()
    root_pts = np.array([_p3(v.CompPnt01(child_gid, 0, span_map.u_root, float(w))) for w in np.linspace(0.0, 1.0, 25)])
    x_lo, x_hi = float(root_pts[:, 0].min()), float(root_pts[:, 0].max())
    dx = max(0.02, 0.05 * (x_hi - x_lo))

    us = np.linspace(0.0, 1.0, 61)
    ws = np.linspace(0.0, 1.0, 37)
    p_pts = np.array([_p3(v.CompPnt01(parent_gid, 0, float(u), float(w))) for u in us for w in ws])
    in_x = (p_pts[:, 0] >= x_lo - dx) & (p_pts[:, 0] <= x_hi + dx)
    cand = p_pts[in_x] if in_x.any() else p_pts

    other_axis = 2 if span_map.axis == 1 else 1
    o_lo, o_hi = float(root_pts[:, other_axis].min()), float(root_pts[:, other_axis].max())
    o_mid = 0.5 * (o_lo + o_hi)
    o_band = max(0.015, 0.5 * (o_hi - o_lo) + 0.01)
    near_o = np.abs(cand[:, other_axis] - o_mid) <= o_band
    if near_o.any():
        cand = cand[near_o]

    if span_map.axis == 1:
        exit_coord = float(np.abs(cand[:, 1]).max())
        pos_m = exit_coord - abs(span_map.s_root)
    else:
        if span_map.sign > 0:
            exit_coord = float(cand[:, 2].max())
            pos_m = exit_coord - span_map.s_root
        else:
            exit_coord = float(cand[:, 2].min())
            pos_m = span_map.s_root - exit_coord

    if pos_m <= 1e-4 or pos_m >= 0.95 * span_map.span:
        return None
    return span_map.eta_from_pos(pos_m)


def clear_existing_fea(default_mat_names):
    v = sm.vsp()
    for g in v.FindGeoms():
        for sid in reversed(list(v.GetFeaStructIDVecByGeom(g))):
            v.DeleteFeaStruct(g, v.GetFeaStructIndex(sid))
    for p in reversed(list(v.GetFeaPropertyIDVec())):
        v.DeleteFeaProperty(p)
    for m in reversed(list(v.GetFeaMaterialIDVec())):
        if v.GetContainerName(m) not in default_mat_names:
            v.DeleteFeaMaterial(m)


def build_materials(mats_cfg):
    v = sm.vsp()
    mat_ids = {}
    for name, m in mats_cfg.items():
        mid = v.AddFeaMaterial()
        v.SetContainerName(mid, name)
        sm.set_parm(mid, "LengthUnit", v.LEN_M)
        sm.set_parm(mid, "DensityUnit", v.RHO_UNIT_KG_M3)
        sm.set_parm(mid, "ModulusUnit", v.PRES_UNIT_PA)
        sm.set_parm(mid, "TemperatureUnit", v.TEMP_UNIT_K)
        if m["type"] == "isotropic":
            sm.set_parm(mid, "FeaMaterialType", v.FEA_ISOTROPIC)
            sm.set_parm(mid, "MassDensity", float(m["rho_kg_m3"]))
            sm.set_parm(mid, "ElasticModulus", float(m["E_MPa"]) * 1e6)
            sm.set_parm(mid, "PoissonRatio", float(m["nu"]))
        else:
            sm.set_parm(mid, "FeaMaterialType", v.FEA_ENG_ORTHO)
            sm.set_parm(mid, "MassDensity", float(m["rho_kg_m3"]))
            e1 = float(m["E1_MPa"]) * 1e6
            e2 = float(m["E2_MPa"]) * 1e6
            e3 = float(m.get("E3_MPa", m["E2_MPa"])) * 1e6
            g12 = float(m["G12_MPa"]) * 1e6
            g13 = float(m.get("G13_MPa", m["G12_MPa"])) * 1e6
            g23 = float(m.get("G23_MPa", m.get("G13_MPa", m["G12_MPa"]))) * 1e6
            nu12 = float(m["nu12"])
            nu13 = float(m.get("nu13", nu12))
            nu23 = float(m.get("nu23", nu12))
            for k, val in dict(E1=e1, E2=e2, E3=e3, G12=g12, G13=g13, G23=g23,
                               nu12=nu12, nu13=nu13, nu23=nu23,
                               ElasticModulus=e1, PoissonRatio=nu12).items():
                sm.set_parm(mid, k, val)
        mat_ids[name] = mid
    return mat_ids


def build_sections(secs_cfg, mat_ids):
    v = sm.vsp()
    prop_ids = {}
    for name, s in secs_cfg.items():
        kind = s["kind"]
        if kind == "shell":
            pid = v.AddFeaProperty(v.FEA_SHELL)
            v.SetContainerName(pid, name)
            sm.set_parm(pid, "LengthUnit", v.LEN_M)
            v.SetFeaPropertyMaterialID(pid, mat_ids[s["material"]])
            sm.set_parm(pid, "Thickness", float(s["t_mm"]) * 1e-3)
            prop_ids[name] = pid
        elif kind == "laminate":
            lm = v.AddFeaMaterial()
            v.SetContainerName(lm, name)
            sm.set_parm(lm, "FeaMaterialType", v.FEA_LAMINATE)
            sm.set_parm(lm, "LengthUnit", v.LEN_M)
            for ply in s["plies"]:
                lid = v.AddFeaLayer(lm)
                v.SetFeaLayerMaterialID(lid, mat_ids[ply["material"]])
                sm.set_parm(lid, "Thickness", float(ply["t_mm"]) * 1e-3)
                sm.set_parm(lid, "Theta", float(ply.get("angle_deg", 0.0)))
            pid = v.AddFeaProperty(v.FEA_SHELL)
            v.SetContainerName(pid, name)
            sm.set_parm(pid, "LengthUnit", v.LEN_M)
            v.SetFeaPropertyMaterialID(pid, lm)
            prop_ids[name] = pid
        elif kind == "beam":
            pid = v.AddFeaProperty(v.FEA_BEAM)
            v.SetContainerName(pid, name)
            sm.set_parm(pid, "LengthUnit", v.LEN_M)
            v.SetFeaPropertyMaterialID(pid, mat_ids[s["material"]])
            shape = s["shape"]
            if shape == "rect":
                sm.set_parm(pid, "CrossSectType", v.FEA_XSEC_RECT)
                sm.set_parm(pid, "Dim1", float(s["height_mm"]) * 1e-3)
                sm.set_parm(pid, "Dim2", float(s["width_mm"]) * 1e-3)
            elif shape == "circ":
                sm.set_parm(pid, "CrossSectType", v.FEA_XSEC_CIRC)
                sm.set_parm(pid, "Dim1", float(s["radius_mm"]) * 1e-3)
            elif shape == "pipe":
                r_out = float(s["outer_radius_mm"]) * 1e-3
                wall = float(s["wall_mm"]) * 1e-3
                sm.set_parm(pid, "CrossSectType", v.FEA_XSEC_PIPE)
                sm.set_parm(pid, "Dim1", r_out)
                sm.set_parm(pid, "Dim2", r_out - wall)
            elif shape == "box":
                h = float(s["height_mm"]) * 1e-3
                b = float(s["width_mm"]) * 1e-3
                tf = float(s.get("t_flange_mm", s.get("wall_mm"))) * 1e-3
                tw = float(s.get("t_web_mm", s.get("wall_mm"))) * 1e-3
                sm.set_parm(pid, "CrossSectType", v.FEA_XSEC_BOX)
                sm.set_parm(pid, "Dim1", h)
                sm.set_parm(pid, "Dim2", b)
                sm.set_parm(pid, "Dim3", tw)
                sm.set_parm(pid, "Dim4", tf)
                sm.set_parm(pid, "Dim5", tf)
                sm.set_parm(pid, "Dim6", tw)
            prop_ids[name] = pid
        elif kind in ("i_beam", "c_channel"):
            continue
    return prop_ids


def assign_section(part_id, sec_name, secs_cfg, prop_ids, skin_prop_id, cap_override=None):
    v = sm.vsp()
    sec = secs_cfg[sec_name]
    kind = sec["kind"]
    if kind in ("shell", "laminate"):
        v.SetFeaPartPropertyID(part_id, prop_ids[sec_name])
        if cap_override:
            sm.set_parm(part_id, "CreateBeamElements", 1)
            sm.set_parm(part_id, "MarkDelShellElements", 0)
            v.SetFeaPartCapPropertyID(part_id, prop_ids[cap_override])
        else:
            sm.set_parm(part_id, "CreateBeamElements", 0)
            sm.set_parm(part_id, "MarkDelShellElements", 0)
    elif kind in ("i_beam", "c_channel"):
        sm.set_parm(part_id, "CreateBeamElements", 1)
        sm.set_parm(part_id, "MarkDelShellElements", 0)
        v.SetFeaPartPropertyID(part_id, prop_ids[sec["web"]])
        v.SetFeaPartCapPropertyID(part_id, prop_ids[cap_override or sec["cap"]])
    elif kind == "beam":
        sm.set_parm(part_id, "CreateBeamElements", 1)
        sm.set_parm(part_id, "MarkDelShellElements", 1)
        v.SetFeaPartPropertyID(part_id, skin_prop_id)
        v.SetFeaPartCapPropertyID(part_id, prop_ids[sec_name])


def apply_mesh_settings(sid, geom_id, mesh_cfg):
    v = sm.vsp()
    bmin, bmax = _p3(v.GetGeomBBoxMin(geom_id)), _p3(v.GetGeomBBoxMax(geom_id))
    char_len = float(np.linalg.norm(bmax - bmin))
    m = mesh_cfg or {}
    base_len = float(m.get("base_len_m", max(0.01, round(0.025 * char_len, 4))))
    min_len = float(m.get("min_len_m", max(0.002, round(0.15 * base_len, 4))))
    max_gap = float(m.get("max_gap_m", max(0.0005, round(0.05 * base_len, 4))))
    grow = float(m.get("grow_ratio", 1.3))

    sm.set_parm(sid, "BaseAbsRel", 0)
    sm.set_parm(sid, "MinAbsRel", 0)
    sm.set_parm(sid, "MaxGapAbsRel", 0)
    sm.set_parm(sid, "BaseLen", base_len)
    sm.set_parm(sid, "MinLen", min_len)
    sm.set_parm(sid, "MaxGap", max_gap)
    sm.set_parm(sid, "GrowRatio", grow)
    sm.set_parm(sid, "HighOrderElementFlag", 1)
    sm.set_parm(sid, "ConvertToQuadsFlag", 0)


def unique_name(base, used):
    name = sanitize(base)
    if name not in used:
        used.add(name)
        return name
    k = 2
    while f"{name}_{k}" in used:
        k += 1
    out = f"{name}_{k}"
    used.add(out)
    return out


def build_lifting_surface(body_key, body_info, st_cfg, geom_id, parent_gid, secs_cfg, prop_ids):
    v = sm.vsp()
    smap = WingSpanMap(geom_id, body_info["type"])
    ws = v.AddFeaStruct(geom_id)
    sid = v.GetFeaStructID(geom_id, ws)
    sname = struct_name_for(body_key)
    v.SetFeaStructName(geom_id, ws, sname)
    apply_mesh_settings(sid, geom_id, st_cfg.get("mesh"))

    skin_prop_id = prop_ids[st_cfg["skin"]]
    skin_pid = v.GetFeaPartIDVec(sid)[0]
    v.SetFeaPartPropertyID(skin_pid, skin_prop_id)
    sm.set_parm(skin_pid, "RemoveRootCapFlag", 1 if st_cfg.get("remove_root_cap", False) else 0)
    sm.set_parm(skin_pid, "RemoveTipCapFlag", 1 if st_cfg.get("remove_tip_cap", False) else 0)

    # Root trim (Fuselage_Cut)
    trim_eta = None
    rt = st_cfg.get("root_trim")
    if rt == "auto":
        if parent_gid is not None:
            trim_eta = compute_auto_root_trim(geom_id, smap, parent_gid)
    elif isinstance(rt, dict):
        if "pos_m" in rt:
            trim_eta = smap.eta_from_pos(float(rt["pos_m"]))
        elif "eta" in rt:
            trim_eta = float(rt["eta"])

    if trim_eta is not None and trim_eta > 1e-4:
        u_cut = smap.u_from_eta(trim_eta)
        eps_u = min(1e-4, 0.001 * (smap.u_tip - smap.u_root))
        u_cut = max(smap.u_root + 1e-5, u_cut - eps_u)
        ss = v.AddFeaSubSurf(geom_id, ws, v.SS_LINE)
        v.SetFeaSubSurfName(ss, "Fuselage_Cut")
        sm.set_parm(ss, "Const_Line_Type", v.CONST_U)
        sm.set_parm(ss, "Const_Line_Value", u_cut)
        sm.set_parm(ss, "Test_Type", v.SS_LINE_TEST_LESS)
        sm.set_parm(ss, "KeepDelShellElements", v.FEA_DELETE)
        sm.set_parm(ss, "IncludeFlag", 0)

    # Control-surface cutouts
    for idx, co in enumerate(st_cfg.get("cutouts") or []):
        ss = v.AddFeaSubSurf(geom_id, ws, v.SS_CONTROL)
        v.SetFeaSubSurfName(ss, sanitize(co.get("name", f"Cutout_{idx + 1}")))
        sm.set_parm(ss, "EtaFlag", 1)
        sm.set_parm(ss, "EtaStart", float(co["eta_start"]))
        sm.set_parm(ss, "EtaEnd", float(co["eta_end"]))
        sm.set_parm(ss, "Abs_Rel_Flag", 1)
        c_start = float(co.get("chord_frac_start", co.get("chord_frac")))
        c_end = float(co.get("chord_frac_end", co.get("chord_frac")))
        sm.set_parm(ss, "Length_C_Start", c_start)
        sm.set_parm(ss, "Length_C_End", c_end)
        sm.set_parm(ss, "LE_Flag", 1 if co.get("edge", "trailing") == "leading" else 0)
        sm.set_parm(ss, "KeepDelShellElements", v.FEA_DELETE)
        sm.set_parm(ss, "IncludeFlag", 0)

    used_names = {"Skin"}
    n_spars = 0
    for idx, sp in enumerate(st_cfg.get("spars") or []):
        if "points" in sp:
            pts_ec = [(float(e), float(c)) for e, c in sp["points"]]
            default_name = f"Spar_{idx + 1}"
        else:
            e0 = float(sp.get("eta_start", trim_eta if trim_eta is not None else 0.0))
            e1 = float(sp.get("eta_end", 1.0))
            c0 = float(sp.get("x_over_c_start", sp.get("x_over_c")))
            c1 = float(sp.get("x_over_c_end", sp.get("x_over_c")))
            span_e = max(e1 - e0, 1e-12)
            xoc_at = lambda e: c0 + (c1 - c0) * (e - e0) / span_e
            knots = [e0] + [eb for eb in smap.break_etas if e0 + 1e-4 < eb < e1 - 1e-4] + [e1]
            etas = [knots[0]]
            for a, b in zip(knots[:-1], knots[1:]):
                if smap.is_curved_between(a, b, xoc_at(a), xoc_at(b)):
                    n_seg = max(2, min(14, int(math.ceil((b - a) / 0.04))))
                    etas.extend(float(x) for x in np.linspace(a, b, n_seg + 1)[1:])
                else:
                    etas.append(b)
            pts_ec = [(e, xoc_at(e)) for e in etas]
            default_name = f"Spar_c{c0:.2f}"

        pname = unique_name(sp.get("name", default_name), used_names)
        pid = v.AddFeaPart(geom_id, ws, v.FEA_POLY_SPAR)
        v.SetFeaPartName(pid, pname)
        assign_section(pid, sp["section"], secs_cfg, prop_ids, skin_prop_id, sp.get("cap"))
        v.DelAllFeaPolySparPt(pid)
        for eta, xoc in pts_ec:
            pt = v.AddFeaPolySparPt(pid)
            sm.set_parm(pt, "SpanMode", v.POLY_SPAR_POINT_ETA)
            sm.set_parm(pt, "Eta", float(eta))
            sm.set_parm(pt, "XoC", float(xoc))
        n_spars += 1

    # Ribs (uniform and/or explicit stations)
    ribs_cfg = st_cfg.get("ribs") or {}
    rib_items = []
    if ribs_cfg.get("count"):
        cnt = int(ribs_cfg["count"])
        if "pos_start_m" in ribs_cfg:
            e0 = smap.eta_from_pos(float(ribs_cfg["pos_start_m"]))
        else:
            e0 = float(ribs_cfg.get("eta_start", trim_eta if trim_eta is not None else 0.05))
        if "pos_end_m" in ribs_cfg:
            e1 = smap.eta_from_pos(float(ribs_cfg["pos_end_m"]))
        else:
            e1 = float(ribs_cfg.get("eta_end", 0.95))
        etas = [0.5 * (e0 + e1)] if cnt == 1 else list(np.linspace(e0, e1, cnt))
        for e in etas:
            item = {"eta": float(e)}
            for k in ("x_over_c_start", "x_over_c_end", "angle_deg"):
                if k in ribs_cfg:
                    item[k] = ribs_cfg[k]
            rib_items.append(item)
    for item in ribs_cfg.get("stations") or []:
        rib_items.append(dict(item))

    n_ribs = 0
    for item in rib_items:
        has_pos = "pos_m" in item
        if has_pos:
            pos_m = float(item["pos_m"])
            eta = smap.eta_from_pos(pos_m)
        elif "eta" in item:
            eta = float(item["eta"])
            pos_m = smap.pos_from_eta(eta)
        else:
            raise SystemExit(f"{body_key}.ribs station must specify 'pos_m' or 'eta'")

        sec = item.get("section", ribs_cfg.get("section"))
        cap = item.get("cap", ribs_cfg.get("cap"))
        default_rname = f"Rib_{smap.axis_char}{pos_m:.3f}"
        pname = unique_name(item.get("name", default_rname), used_names)

        if "x_over_c_start" in item or "x_over_c_end" in item:
            c0 = float(item.get("x_over_c_start", 0.0))
            c1 = float(item.get("x_over_c_end", 1.0))
            pid = v.AddFeaPart(geom_id, ws, v.FEA_POLY_SPAR)
            v.SetFeaPartName(pid, pname)
            v.DelAllFeaPolySparPt(pid)
            for xoc in (c0, c1):
                pt = v.AddFeaPolySparPt(pid)
                sm.set_parm(pt, "SpanMode", v.POLY_SPAR_POINT_ETA)
                sm.set_parm(pt, "Eta", float(eta))
                sm.set_parm(pt, "XoC", float(xoc))
        else:
            pid = v.AddFeaPart(geom_id, ws, v.FEA_RIB)
            v.SetFeaPartName(pid, pname)
            if has_pos:
                sm.set_parm(pid, "AbsRelParmFlag", v.ABS)
                sm.set_parm(pid, "AbsCenterLocation", pos_m)
            else:
                sm.set_parm(pid, "AbsRelParmFlag", v.REL)
                sm.set_parm(pid, "RelCenterLocation", eta)
            sm.set_parm(pid, "Theta", float(item.get("angle_deg", 0.0)))
            sm.set_parm(pid, "MatchDihedralFlag", 1)
            sm.set_parm(pid, "BndBoxTrimFlag", 1)

        assign_section(pid, sec, secs_cfg, prop_ids, skin_prop_id, cap)
        n_ribs += 1

    trim_str = f", root_trim eta={trim_eta:.3f}" if trim_eta is not None else ""
    print(f"  built {sname} on '{body_info['geom']}': {n_spars} spars, {n_ribs} ribs{trim_str}", flush=True)


def build_body_structure(body_key, body_info, st_cfg, geom_id, secs_cfg, prop_ids):
    v = sm.vsp()
    fs = v.AddFeaStruct(geom_id)
    sid = v.GetFeaStructID(geom_id, fs)
    sname = struct_name_for(body_key)
    v.SetFeaStructName(geom_id, fs, sname)
    apply_mesh_settings(sid, geom_id, st_cfg.get("mesh"))

    skin_prop_id = prop_ids[st_cfg["skin"]]
    skin_pid = v.GetFeaPartIDVec(sid)[0]
    v.SetFeaPartPropertyID(skin_pid, skin_prop_id)
    sm.set_parm(skin_pid, "RemoveRootCapFlag", 1 if st_cfg.get("remove_nose_cap", False) else 0)
    sm.set_parm(skin_pid, "RemoveTipCapFlag", 1 if st_cfg.get("remove_tail_cap", False) else 0)

    bmin, bmax = _p3(v.GetGeomBBoxMin(geom_id)), _p3(v.GetGeomBBoxMax(geom_id))
    x_min, length = float(bmin[0]), float(bmax[0] - bmin[0])
    used_names = {"Skin"}

    def add_slices(cfg, prefix):
        if not cfg:
            return 0
        items = []
        if cfg.get("count"):
            cnt = int(cfg["count"])
            if "x_start_m" in cfg:
                f0 = (float(cfg["x_start_m"]) - x_min) / length
            else:
                f0 = float(cfg.get("x_frac_start", 0.1))
            if "x_end_m" in cfg:
                f1 = (float(cfg["x_end_m"]) - x_min) / length
            else:
                f1 = float(cfg.get("x_frac_end", 0.9))
            fracs = [0.5 * (f0 + f1)] if cnt == 1 else list(np.linspace(f0, f1, cnt))
            items.extend({"x_frac": float(fr)} for fr in fracs)
        for st in cfg.get("stations") or []:
            items.append(dict(st))

        count = 0
        for item in items:
            if "x_m" in item:
                x_m = float(item["x_m"])
                abs_x = x_m - x_min
            elif "x_frac" in item:
                abs_x = float(item["x_frac"]) * length
                x_m = x_min + abs_x
            else:
                raise SystemExit(f"{body_key}.{prefix.lower()}s station must specify 'x_m' or 'x_frac'")

            if not (0.0 < abs_x < length):
                raise SystemExit(f"{body_key} {prefix} at x={x_m:.4f} m lies outside fuselage [{x_min:.4f}, {x_min + length:.4f}] m")

            sec = item.get("section", cfg.get("section"))
            cap = item.get("cap", cfg.get("cap"))
            pname = unique_name(item.get("name", f"{prefix}_x{fmt_coord(x_m)}"), used_names)
            pid = v.AddFeaPart(geom_id, fs, v.FEA_SLICE)
            v.SetFeaPartName(pid, pname)
            sm.set_parm(pid, "OrientationPlane", v.YZ_ABS)
            sm.set_parm(pid, "AbsRelParmFlag", v.ABS)
            sm.set_parm(pid, "AbsCenterLocation", abs_x)
            assign_section(pid, sec, secs_cfg, prop_ids, skin_prop_id, cap)
            count += 1
        return count

    n_bh = add_slices(st_cfg.get("bulkheads"), "Bulkhead")
    n_fr = add_slices(st_cfg.get("frames"), "Frame")

    n_lg = 0
    longs = st_cfg.get("longerons")
    if longs:
        if "angles_deg" in longs:
            angles = [float(a) for a in longs["angles_deg"]]
        elif "count" in longs:
            cnt = int(longs["count"])
            if cnt < 2 or cnt % 2 != 0:
                raise SystemExit(f"{body_key}.longerons.count must be a positive even integer (got {cnt})")
            n_planes = cnt // 2
            angles = [i * 180.0 / n_planes for i in range(n_planes)]
        else:
            angles = []

        half_y = 0.5 * float(bmax[1] - bmin[1])
        half_z = 0.5 * float(bmax[2] - bmin[2])
        min_half = min(half_y, half_z)
        offset = longs.get("center_offset_m")
        if offset is None:
            offset = min(0.1 * min_half, max(1e-3, 0.02 * min_half)) if min_half > 0 else 0.0
        else:
            offset = float(offset)
        yc = half_y + offset
        zc = half_z + offset

        for ang in angles:
            ang_mod = ang % 180.0
            pname = unique_name(f"Longerons_{ang:g}deg", used_names)
            pid = v.AddFeaPart(geom_id, fs, v.FEA_SLICE)
            v.SetFeaPartName(pid, pname)
            sm.set_parm(pid, "AbsRelParmFlag", v.ABS)
            if abs(ang_mod - 90.0) < 1e-6:
                sm.set_parm(pid, "OrientationPlane", v.XY_ABS)
                sm.set_parm(pid, "AbsCenterLocation", zc)
                sm.set_parm(pid, "XRot", 0.0)
            else:
                sm.set_parm(pid, "OrientationPlane", v.XZ_ABS)
                sm.set_parm(pid, "AbsCenterLocation", yc)
                rot = ang_mod if ang_mod <= 90.0 else ang_mod - 180.0
                sm.set_parm(pid, "XRot", float(rot))
            assign_section(pid, longs["section"], secs_cfg, prop_ids, skin_prop_id, longs.get("cap"))
            n_lg += 1

    print(f"  built {sname} on '{body_info['geom']}': {n_bh} bulkheads, {n_fr} frames, {n_lg} longeron planes", flush=True)


def build(inputs_path=DEFAULT_INPUTS, out_path=DEFAULT_OUT, model_override=None):
    cfg = load_inputs(inputs_path)
    model_path = os.path.abspath(model_override) if model_override else cfg["_model_path"]
    if not os.path.isfile(model_path):
        raise SystemExit(f"OML model file not found: {model_path}")

    v = sm.vsp()
    v.ClearVSPModel()
    default_mat_names = {v.GetContainerName(m) for m in v.GetFeaMaterialIDVec()}

    v.ReadVSPFile(model_path)
    clear_existing_fea(default_mat_names)

    veh = v.FindContainer("Vehicle", 0)
    sm.set_parm(veh, "StructModelUnit", v.LEN_M)
    sm.set_parm(veh, "StructUnit", v.SI_UNIT)

    geom_map = {v.GetGeomName(g): g for g in v.FindGeoms()}
    bodies = {k: info for k, info in cfg["bodies"].items() if info is not None}
    for b, info in bodies.items():
        if info["geom"] not in geom_map:
            avail = ", ".join(sorted(geom_map))
            raise SystemExit(f"body '{b}' geom '{info['geom']}' not found in {model_path} (available: {avail})")

    print(f"Building FEA structures from {os.path.basename(model_path)} + {os.path.basename(inputs_path)} ...", flush=True)
    mat_ids = build_materials(cfg["materials"])
    prop_ids = build_sections(cfg["sections"], mat_ids)
    v.Update()

    for b, info in bodies.items():
        gid = geom_map[info["geom"]]
        st_cfg = cfg["structures"][b]
        if info["type"] in LIFTING_TYPES:
            parent_key = info.get("attach_to")
            parent_gid = geom_map[bodies[parent_key]["geom"]] if parent_key else None
            build_lifting_surface(b, info, st_cfg, gid, parent_gid, cfg["sections"], prop_ids)
        else:
            build_body_structure(b, info, st_cfg, gid, cfg["sections"], prop_ids)

    v.Update()
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    v.WriteVSPFile(out_path, v.SET_ALL)
    print(f"Wrote {out_path}", flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Build OpenVSP FEA structures from an OML vsp3 and inputs/inputs.json")
    ap.add_argument("--inputs", default=DEFAULT_INPUTS, help="Path to inputs JSON (default: inputs/inputs.json)")
    ap.add_argument("--model", default=None, help="Optional override for OML .vsp3 path")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output structural .vsp3 path")
    args = ap.parse_args()
    build(args.inputs, args.out, args.model)


if __name__ == "__main__":
    main()
