import argparse
import math
import os
import re
import numpy as np

import structure_model as sm

LIFTING_TYPES = {"wing", "htail", "vtail", "canard"}
BODY_TYPES = {"fuselage", "boom", "pod"}
CONTROL_SURFACES = {"elevon", "aileron", "elevator", "rudder"}
STRUCT_NAMES = {
    "wing": "Wing_Structure",
    "fuselage": "Fuselage_Structure",
    "vtail": "VTail_Structure",
    "htail": "HTail_Structure",
    "canard": "Canard_Structure",
}


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())


def struct_name_for(body_key):
    return STRUCT_NAMES.get(body_key, f"{sanitize(body_key).capitalize()}_Structure")


def load_inputs(path=sm.DEFAULT_INPUTS):
    path = os.path.abspath(path)
    cfg = sm.read_json(path)
    validate_inputs(cfg)
    model_path = cfg["model"]
    if not os.path.isabs(model_path):
        model_path = os.path.abspath(os.path.join(os.path.dirname(path), model_path))
    cfg["_model_path"] = model_path
    return cfg


def validate_inputs(cfg):
    def req(cond, msg):
        if not cond:
            raise SystemExit(msg)

    for key in ("model", "bodies", "materials", "sections", "structures"):
        req(key in cfg, f"inputs.json missing required top-level key '{key}'")

    bodies = {k: v for k, v in cfg["bodies"].items() if v is not None}
    req(bodies, "inputs.json must define at least one non-null entry in 'bodies'")

    for b, info in bodies.items():
        req("geom" in info and "type" in info, f"body '{b}' requires 'geom' and 'type'")
        req(info["type"] in (LIFTING_TYPES | BODY_TYPES), f"body '{b}' has unknown type '{info['type']}'")
        parent = info.get("attach_to")
        req(parent is None or parent in bodies, f"body '{b}' attach_to='{parent}' is not an active body")
        req(cfg["structures"].get(b) is not None, f"active body '{b}' is missing its entry in 'structures'")

    mats = cfg["materials"]
    mat_keys = {"isotropic": ("E_MPa", "nu"), "orthotropic": ("E1_MPa", "E2_MPa", "G12_MPa", "nu12")}
    for name, m in mats.items():
        mt = m.get("type")
        req(mt in mat_keys, f"material '{name}' type must be 'isotropic' or 'orthotropic'")
        req(m.get("rho_kg_m3", 0) > 0, f"material '{name}' must have rho_kg_m3 > 0")
        for k in mat_keys[mt]:
            req(k in m, f"{mt} material '{name}' missing '{k}'")

    secs = cfg["sections"]
    for name, s in secs.items():
        kind = s.get("kind")
        if kind == "shell":
            req(s.get("material") in mats, f"shell section '{name}' references unknown material '{s.get('material')}'")
            req(s.get("t_mm", 0) > 0, f"shell section '{name}' must have t_mm > 0")
        elif kind == "laminate":
            plies = s.get("plies") or []
            req(plies, f"laminate section '{name}' must have at least one ply")
            for i, p in enumerate(plies):
                req(p.get("material") in mats, f"laminate '{name}' ply {i} references unknown material '{p.get('material')}'")
                req(p.get("t_mm", 0) > 0, f"laminate '{name}' ply {i} must have t_mm > 0")
        elif kind == "beam":
            req(s.get("material") in mats, f"beam section '{name}' references unknown material '{s.get('material')}'")
            shape = s.get("shape")
            if shape == "rect":
                req(s.get("height_mm", 0) > 0 and s.get("width_mm", 0) > 0, f"rect beam '{name}' requires positive height_mm and width_mm")
            elif shape == "circ":
                req(s.get("radius_mm", 0) > 0, f"circ beam '{name}' requires positive radius_mm")
            elif shape == "pipe":
                r, w = s.get("outer_radius_mm", 0), s.get("wall_mm", 0)
                req(r > 0 and 0 < w < r, f"pipe beam '{name}' requires 0 < wall_mm < outer_radius_mm")
            elif shape == "box":
                h, b = s.get("height_mm", 0), s.get("width_mm", 0)
                tf, tw = s.get("t_flange_mm", s.get("wall_mm", 0)), s.get("t_web_mm", s.get("wall_mm", 0))
                req(h > 0 and b > 0 and tf > 0 and tw > 0 and 2 * tf < h and 2 * tw < b, f"box beam '{name}' has invalid dimensions")
            else:
                raise SystemExit(f"beam section '{name}' has unsupported shape '{shape}'")
        elif kind in ("i_beam", "c_channel"):
            web, cap = s.get("web"), s.get("cap")
            req(web in secs and secs[web]["kind"] in ("shell", "laminate"), f"{kind} section '{name}' web '{web}' must be a shell or laminate section")
            req(cap in secs and secs[cap]["kind"] == "beam", f"{kind} section '{name}' cap '{cap}' must be a beam section")
        else:
            raise SystemExit(f"section '{name}' has unsupported kind '{kind}'")

    def check_sec(sec_name, ctx, allow_kinds=None):
        req(sec_name in secs, f"{ctx}: unknown section '{sec_name}'")
        if allow_kinds:
            req(secs[sec_name]["kind"] in allow_kinds,
                f"{ctx}: section '{sec_name}' has kind '{secs[sec_name]['kind']}', expected one of {sorted(allow_kinds)}")

    def check_group(grp, ctx):
        if not grp:
            return
        if "section" in grp or grp.get("count"):
            check_sec(grp.get("section"), f"{ctx}.section")
        if grp.get("cap"):
            check_sec(grp["cap"], f"{ctx}.cap", {"beam"})
        for i, item in enumerate(grp.get("stations") or []):
            check_sec(item.get("section", grp.get("section")), f"{ctx}.stations[{i}]")
            if item.get("cap"):
                check_sec(item["cap"], f"{ctx}.stations[{i}].cap", {"beam"})

    for b, info in bodies.items():
        st = cfg["structures"][b]
        check_sec(st.get("skin"), f"{b}.skin", {"shell", "laminate"})
        if info["type"] in LIFTING_TYPES:
            for sp in st.get("spars") or []:
                sctx = f"{b}.spars.{sp.get('name', '?')}"
                check_sec(sp.get("section"), sctx)
                if sp.get("cap"):
                    check_sec(sp["cap"], f"{sctx}.cap", {"beam"})
            check_group(st.get("ribs"), f"{b}.ribs")
        else:
            for group in ("bulkheads", "frames"):
                check_group(st.get(group), f"{b}.{group}")
            longs = st.get("longerons")
            if longs:
                check_sec(longs.get("section"), f"{b}.longerons.section")
                if longs.get("cap"):
                    check_sec(longs["cap"], f"{b}.longerons.cap", {"beam"})

    loads = cfg.get("loads") or {}
    roll_cfg = loads.get("roll")
    if roll_cfg is not None:
        surf = str(roll_cfg.get("surface", "")).strip().lower()
        req(surf in CONTROL_SURFACES, f"loads.roll.surface must be one of {sorted(CONTROL_SURFACES)}")
        req(isinstance(roll_cfg.get("load_factors"), list) and len(roll_cfg["load_factors"]) > 0,
            "loads.roll.load_factors must be a non-empty list")
        sched = roll_cfg.get("deflection_schedule")
        has_deg = isinstance(roll_cfg.get("deflection_deg"), (int, float))
        has_sched = isinstance(sched, list) and len(sched) > 0 and all(
            isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(x, (int, float)) for x in pt) for pt in sched
        )
        req(has_deg or has_sched, "loads.roll requires numeric deflection_deg or non-empty [mach, deg] deflection_schedule")

    pitch_cfg = loads.get("pitch_check")
    if pitch_cfg is not None:
        surf = str(pitch_cfg.get("surface", "")).strip().lower()
        req(surf in CONTROL_SURFACES, f"loads.pitch_check.surface must be one of {sorted(CONTROL_SURFACES)}")
        pcases = pitch_cfg.get("cases")
        req(isinstance(pcases, list) and len(pcases) > 0, "loads.pitch_check.cases must be a non-empty list")
        for i, pc in enumerate(pcases):
            req(isinstance(pc.get("n"), (int, float)), f"loads.pitch_check.cases[{i}] requires numeric 'n'")
            req(isinstance(pc.get("q_dot_rad_s2"), (int, float)) or isinstance(pc.get("deflection_deg"), (int, float)),
                f"loads.pitch_check.cases[{i}] requires 'q_dot_rad_s2' or 'deflection_deg'")


def _p3(vec):
    return np.array([vec.x(), vec.y(), vec.z()], dtype=float)


def _pts(geom_id, u_vec, w_vec):
    return np.array([[p.x(), p.y(), p.z()] for p in sm.vsp().CompVecPnt01(geom_id, 0, u_vec, w_vec)], dtype=float)


class WingSpanMap:
    def __init__(self, geom_id, body_type):
        v = sm.vsp()
        self.geom_id = geom_id
        u_grid = np.linspace(0.0, 1.0, 801)
        pts = _pts(geom_id, u_grid.tolist(), [0.25] * len(u_grid))
        ptp_y, ptp_z = float(np.ptp(pts[:, 1])), float(np.ptp(pts[:, 2]))
        if body_type == "vtail":
            self.axis = 2 if ptp_z >= 0.5 * ptp_y else 1
        else:
            self.axis = 1 if ptp_y >= 0.5 * ptp_z else 2
        self.axis_char = "z" if self.axis == 2 else "y"

        coord = pts[:, self.axis]
        self.s_root = float(coord[0])
        self.sign = 1.0 if float(coord[-1]) >= self.s_root else -1.0
        s = self.sign * (coord - self.s_root)
        self.span = float(s.max())
        if self.span <= 1e-9:
            raise SystemExit(f"lifting surface geom '{v.GetGeomName(geom_id)}' has zero span")

        tol = 1e-5 * self.span
        above = np.where(s > tol)[0]
        at_tip = np.where(s >= self.span - tol)[0]
        i0 = max(0, int(above[0]) - 1) if len(above) else 0
        i1 = int(at_tip[0]) if len(at_tip) else len(u_grid) - 1
        self.u_root, self.u_tip = float(u_grid[i0]), float(u_grid[i1])
        self._u, self._s = u_grid[i0:i1 + 1], s[i0:i1 + 1]

        xs = v.GetXSecSurf(geom_id, 0)
        n_panels = max(1, v.GetNumXSec(xs) - 1)
        self.break_etas = []
        for k in range(1, n_panels):
            eta_b = self._s_at_u(self.u_root + k * (self.u_tip - self.u_root) / n_panels) / self.span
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
        idx = int(np.searchsorted(self._s, target))
        lo = float(self._u[max(0, idx - 1)])
        hi = float(self._u[min(len(self._u) - 1, idx)])
        n_iter = 14
        if not (self._s_at_u(lo) <= target <= self._s_at_u(hi)):
            lo, hi, n_iter = self.u_root, self.u_tip, 40
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            if self._s_at_u(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def eta_from_pos(self, pos_m):
        return float(np.clip(pos_m / self.span, 0.0, 1.0))

    def is_curved_between(self, eta0, eta1, xoc0, xoc1):
        us = [self.u_from_eta(eta0), self.u_from_eta(eta1), self.u_from_eta(0.5 * (eta0 + eta1))]
        pts = _pts(self.geom_id, us + us, [0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
        le, te = pts[:3], pts[3:]
        xocs = np.array([xoc0, xoc1, 0.5 * (xoc0 + xoc1)])[:, None]
        p0, p1, pm = le + xocs * (te - le)
        d = p1 - p0
        l2 = float(d.dot(d))
        if l2 < 1e-12:
            return False
        t = np.clip((pm - p0).dot(d) / l2, 0.0, 1.0)
        return float(np.linalg.norm(pm - (p0 + t * d))) > 2e-4 * max(self.span, 1e-3)


def compute_auto_root_trim(child_gid, span_map, parent_gid, parent_cache):
    ws_root = np.linspace(0.0, 1.0, 25).tolist()
    root_pts = _pts(child_gid, [span_map.u_root] * 25, ws_root)
    x_lo, x_hi = float(root_pts[:, 0].min()), float(root_pts[:, 0].max())
    dx = max(0.02, 0.05 * (x_hi - x_lo))

    if parent_gid not in parent_cache:
        uu, ww = np.meshgrid(np.linspace(0.0, 1.0, 61), np.linspace(0.0, 1.0, 37), indexing="ij")
        parent_cache[parent_gid] = _pts(parent_gid, uu.ravel().tolist(), ww.ravel().tolist())
    p_pts = parent_cache[parent_gid]
    in_x = (p_pts[:, 0] >= x_lo - dx) & (p_pts[:, 0] <= x_hi + dx)
    cand = p_pts[in_x] if in_x.any() else p_pts

    other_axis = 2 if span_map.axis == 1 else 1
    o_lo, o_hi = float(root_pts[:, other_axis].min()), float(root_pts[:, other_axis].max())
    near_o = np.abs(cand[:, other_axis] - 0.5 * (o_lo + o_hi)) <= max(0.015, 0.5 * (o_hi - o_lo) + 0.01)
    if near_o.any():
        cand = cand[near_o]

    if span_map.axis == 1:
        pos_m = float(np.abs(cand[:, 1]).max()) - abs(span_map.s_root)
    elif span_map.sign > 0:
        pos_m = float(cand[:, 2].max()) - span_map.s_root
    else:
        pos_m = span_map.s_root - float(cand[:, 2].min())

    return None if pos_m <= 1e-4 or pos_m >= 0.95 * span_map.span else span_map.eta_from_pos(pos_m)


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
        common = dict(LengthUnit=v.LEN_M, DensityUnit=v.RHO_UNIT_KG_M3, ModulusUnit=v.PRES_UNIT_PA,
                      TemperatureUnit=v.TEMP_UNIT_K, MassDensity=float(m["rho_kg_m3"]))
        if m["type"] == "isotropic":
            sm.set_parms(mid, **common, FeaMaterialType=v.FEA_ISOTROPIC,
                         ElasticModulus=float(m["E_MPa"]) * 1e6, PoissonRatio=float(m["nu"]))
        else:
            e1, e2 = float(m["E1_MPa"]) * 1e6, float(m["E2_MPa"]) * 1e6
            e3 = float(m.get("E3_MPa", m["E2_MPa"])) * 1e6
            g12 = float(m["G12_MPa"]) * 1e6
            g13 = float(m.get("G13_MPa", m["G12_MPa"])) * 1e6
            g23 = float(m.get("G23_MPa", m.get("G13_MPa", m["G12_MPa"]))) * 1e6
            nu12 = float(m["nu12"])
            sm.set_parms(mid, **common, FeaMaterialType=v.FEA_ENG_ORTHO,
                         E1=e1, E2=e2, E3=e3, G12=g12, G13=g13, G23=g23,
                         nu12=nu12, nu13=float(m.get("nu13", nu12)), nu23=float(m.get("nu23", nu12)),
                         ElasticModulus=e1, PoissonRatio=nu12)
        mat_ids[name] = mid
    return mat_ids


def build_sections(secs_cfg, mat_ids):
    v = sm.vsp()
    prop_ids = {}

    def add_prop(ptype, name, mat_id, **kw):
        pid = v.AddFeaProperty(ptype)
        v.SetContainerName(pid, name)
        v.SetFeaPropertyMaterialID(pid, mat_id)
        sm.set_parms(pid, LengthUnit=v.LEN_M, **kw)
        prop_ids[name] = pid

    for name, s in secs_cfg.items():
        kind = s["kind"]
        if kind == "shell":
            add_prop(v.FEA_SHELL, name, mat_ids[s["material"]], Thickness=float(s["t_mm"]) * 1e-3)
        elif kind == "laminate":
            lm = v.AddFeaMaterial()
            v.SetContainerName(lm, name)
            sm.set_parms(lm, FeaMaterialType=v.FEA_LAMINATE, LengthUnit=v.LEN_M)
            for ply in s["plies"]:
                lid = v.AddFeaLayer(lm)
                v.SetFeaLayerMaterialID(lid, mat_ids[ply["material"]])
                sm.set_parms(lid, Thickness=float(ply["t_mm"]) * 1e-3, Theta=float(ply.get("angle_deg", 0.0)))
            add_prop(v.FEA_SHELL, name, lm)
        elif kind == "beam":
            shape = s["shape"]
            if shape == "rect":
                kw = dict(CrossSectType=v.FEA_XSEC_RECT, Dim1=float(s["height_mm"]) * 1e-3, Dim2=float(s["width_mm"]) * 1e-3)
            elif shape == "circ":
                kw = dict(CrossSectType=v.FEA_XSEC_CIRC, Dim1=float(s["radius_mm"]) * 1e-3)
            elif shape == "pipe":
                r_out, wall = float(s["outer_radius_mm"]) * 1e-3, float(s["wall_mm"]) * 1e-3
                kw = dict(CrossSectType=v.FEA_XSEC_PIPE, Dim1=r_out, Dim2=r_out - wall)
            elif shape == "box":
                h, b = float(s["height_mm"]) * 1e-3, float(s["width_mm"]) * 1e-3
                tf = float(s.get("t_flange_mm", s.get("wall_mm"))) * 1e-3
                tw = float(s.get("t_web_mm", s.get("wall_mm"))) * 1e-3
                kw = dict(CrossSectType=v.FEA_XSEC_BOX, Dim1=h, Dim2=b, Dim3=tw, Dim4=tf, Dim5=tf, Dim6=tw)
            add_prop(v.FEA_BEAM, name, mat_ids[s["material"]], **kw)
    return prop_ids


def assign_section(part_id, sec_name, secs_cfg, prop_ids, skin_prop_id, cap_override=None):
    v = sm.vsp()
    sec = secs_cfg[sec_name]
    kind = sec["kind"]
    if kind in ("shell", "laminate"):
        web_id, cap_id, del_shell = prop_ids[sec_name], prop_ids[cap_override] if cap_override else None, 0
    elif kind in ("i_beam", "c_channel"):
        web_id, cap_id, del_shell = prop_ids[sec["web"]], prop_ids[cap_override or sec["cap"]], 0
    else:
        web_id, cap_id, del_shell = skin_prop_id, prop_ids[sec_name], 1
    v.SetFeaPartPropertyID(part_id, web_id)
    if cap_id is not None:
        v.SetFeaPartCapPropertyID(part_id, cap_id)
    sm.set_parms(part_id, CreateBeamElements=1 if cap_id is not None else 0, MarkDelShellElements=del_shell)


def _init_struct(body_key, st_cfg, geom_id, prop_ids, cap_keys):
    v = sm.vsp()
    sidx = v.AddFeaStruct(geom_id)
    sid = v.GetFeaStructID(geom_id, sidx)
    sname = struct_name_for(body_key)
    v.SetFeaStructName(geom_id, sidx, sname)

    bmin, bmax = _p3(v.GetGeomBBoxMin(geom_id)), _p3(v.GetGeomBBoxMax(geom_id))
    char_len = float(np.linalg.norm(bmax - bmin))
    m = st_cfg.get("mesh") or {}
    base_len = float(m.get("base_len_m", max(0.01, round(0.025 * char_len, 4))))
    sm.set_parms(sid, BaseAbsRel=0, MinAbsRel=0, MaxGapAbsRel=0, BaseLen=base_len,
                 MinLen=float(m.get("min_len_m", max(0.002, round(0.15 * base_len, 4)))),
                 MaxGap=float(m.get("max_gap_m", max(0.0005, round(0.05 * base_len, 4)))),
                 GrowRatio=float(m.get("grow_ratio", 1.3)), HighOrderElementFlag=1, ConvertToQuadsFlag=0)

    skin_prop_id = prop_ids[st_cfg["skin"]]
    skin_pid = v.GetFeaPartIDVec(sid)[0]
    v.SetFeaPartPropertyID(skin_pid, skin_prop_id)
    sm.set_parms(skin_pid, RemoveRootCapFlag=int(bool(st_cfg.get(cap_keys[0], False))),
                 RemoveTipCapFlag=int(bool(st_cfg.get(cap_keys[1], False))))
    return sidx, sname, skin_prop_id, bmin, bmax


def _uniform_range(count, a, b):
    return [0.5 * (a + b)] if count == 1 else list(np.linspace(a, b, count))


def _add_poly_spar(geom_id, struct_idx, name, pts_ec):
    v = sm.vsp()
    pid = v.AddFeaPart(geom_id, struct_idx, v.FEA_POLY_SPAR)
    v.SetFeaPartName(pid, name)
    v.DelAllFeaPolySparPt(pid)
    for eta, xoc in pts_ec:
        pt = v.AddFeaPolySparPt(pid)
        sm.set_parms(pt, SpanMode=v.POLY_SPAR_POINT_ETA, Eta=float(eta), XoC=float(xoc))
    return pid


def unique_name(base, used):
    name = sanitize(base)
    if name in used:
        k = 2
        while f"{name}_{k}" in used:
            k += 1
        name = f"{name}_{k}"
    used.add(name)
    return name


def build_lifting_surface(body_key, body_info, st_cfg, geom_id, parent_gid, secs_cfg, prop_ids, parent_cache):
    v = sm.vsp()
    smap = WingSpanMap(geom_id, body_info["type"])
    ws, sname, skin_prop_id, _, _ = _init_struct(body_key, st_cfg, geom_id, prop_ids, ("remove_root_cap", "remove_tip_cap"))

    trim_eta = None
    rt = st_cfg.get("root_trim")
    if rt == "auto" and parent_gid is not None:
        trim_eta = compute_auto_root_trim(geom_id, smap, parent_gid, parent_cache)
    elif isinstance(rt, dict):
        trim_eta = smap.eta_from_pos(float(rt["pos_m"])) if "pos_m" in rt else (float(rt["eta"]) if "eta" in rt else None)

    if trim_eta is not None and trim_eta > 1e-4:
        eps_u = min(1e-4, 0.001 * (smap.u_tip - smap.u_root))
        u_cut = max(smap.u_root + 1e-5, smap.u_from_eta(trim_eta) - eps_u)
        ss = v.AddFeaSubSurf(geom_id, ws, v.SS_LINE)
        v.SetFeaSubSurfName(ss, "Fuselage_Cut")
        sm.set_parms(ss, Const_Line_Type=v.CONST_U, Const_Line_Value=u_cut, Test_Type=v.SS_LINE_TEST_LESS,
                     KeepDelShellElements=v.FEA_DELETE, IncludeFlag=0)

    for idx, co in enumerate(st_cfg.get("cutouts") or []):
        ss = v.AddFeaSubSurf(geom_id, ws, v.SS_CONTROL)
        v.SetFeaSubSurfName(ss, sanitize(co.get("name", f"Cutout_{idx + 1}")))
        sm.set_parms(ss, EtaFlag=1, EtaStart=float(co["eta_start"]), EtaEnd=float(co["eta_end"]), Abs_Rel_Flag=1,
                     Length_C_Start=float(co.get("chord_frac_start", co.get("chord_frac"))),
                     Length_C_End=float(co.get("chord_frac_end", co.get("chord_frac"))),
                     LE_Flag=int(co.get("edge", "trailing") == "leading"),
                     KeepDelShellElements=v.FEA_DELETE, IncludeFlag=0)

    used_names = {"Skin"}
    spars = st_cfg.get("spars") or []
    for idx, sp in enumerate(spars):
        if "points" in sp:
            pts_ec = [(float(e), float(c)) for e, c in sp["points"]]
            default_name = f"Spar_{idx + 1}"
        else:
            e0 = float(sp.get("eta_start", trim_eta if trim_eta is not None else 0.0))
            e1 = float(sp.get("eta_end", 1.0))
            c0, c1 = float(sp.get("x_over_c_start", sp.get("x_over_c"))), float(sp.get("x_over_c_end", sp.get("x_over_c")))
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
        pid = _add_poly_spar(geom_id, ws, unique_name(sp.get("name", default_name), used_names), pts_ec)
        assign_section(pid, sp["section"], secs_cfg, prop_ids, skin_prop_id, sp.get("cap"))

    ribs_cfg = st_cfg.get("ribs") or {}
    rib_items = []
    if ribs_cfg.get("count"):
        e0 = smap.eta_from_pos(float(ribs_cfg["pos_start_m"])) if "pos_start_m" in ribs_cfg else float(
            ribs_cfg.get("eta_start", trim_eta if trim_eta is not None else 0.05))
        e1 = smap.eta_from_pos(float(ribs_cfg["pos_end_m"])) if "pos_end_m" in ribs_cfg else float(ribs_cfg.get("eta_end", 0.95))
        extra = {k: ribs_cfg[k] for k in ("x_over_c_start", "x_over_c_end", "angle_deg") if k in ribs_cfg}
        rib_items.extend({"eta": float(e), **extra} for e in _uniform_range(int(ribs_cfg["count"]), e0, e1))
    rib_items.extend(dict(item) for item in ribs_cfg.get("stations") or [])

    for item in rib_items:
        has_pos = "pos_m" in item
        if has_pos:
            pos_m = float(item["pos_m"])
            eta = smap.eta_from_pos(pos_m)
        elif "eta" in item:
            eta = float(item["eta"])
            pos_m = eta * smap.span
        else:
            raise SystemExit(f"{body_key}.ribs station must specify 'pos_m' or 'eta'")

        pname = unique_name(item.get("name", f"Rib_{smap.axis_char}" + f"{pos_m:.3f}".replace("-", "m")), used_names)
        if "x_over_c_start" in item or "x_over_c_end" in item:
            pid = _add_poly_spar(geom_id, ws, pname,
                                 [(eta, float(item.get("x_over_c_start", 0.0))), (eta, float(item.get("x_over_c_end", 1.0)))])
        else:
            pid = v.AddFeaPart(geom_id, ws, v.FEA_RIB)
            v.SetFeaPartName(pid, pname)
            loc = dict(AbsRelParmFlag=v.ABS, AbsCenterLocation=pos_m) if has_pos else dict(AbsRelParmFlag=v.REL, RelCenterLocation=eta)
            sm.set_parms(pid, **loc, Theta=float(item.get("angle_deg", 0.0)), MatchDihedralFlag=1, BndBoxTrimFlag=1)
        assign_section(pid, item.get("section", ribs_cfg.get("section")), secs_cfg, prop_ids, skin_prop_id,
                       item.get("cap", ribs_cfg.get("cap")))

    trim_str = f", root_trim eta={trim_eta:.3f}" if trim_eta is not None else ""
    print(f"  built {sname} on '{body_info['geom']}': {len(spars)} spars, {len(rib_items)} ribs{trim_str}", flush=True)


def build_body_structure(body_key, body_info, st_cfg, geom_id, secs_cfg, prop_ids):
    v = sm.vsp()
    fs, sname, skin_prop_id, bmin, bmax = _init_struct(body_key, st_cfg, geom_id, prop_ids, ("remove_nose_cap", "remove_tail_cap"))
    x_min, length = float(bmin[0]), float(bmax[0] - bmin[0])
    used_names = {"Skin"}

    def add_slices(cfg, prefix):
        if not cfg:
            return 0
        items = []
        if cfg.get("count"):
            f0 = (float(cfg["x_start_m"]) - x_min) / length if "x_start_m" in cfg else float(cfg.get("x_frac_start", 0.1))
            f1 = (float(cfg["x_end_m"]) - x_min) / length if "x_end_m" in cfg else float(cfg.get("x_frac_end", 0.9))
            items.extend({"x_frac": float(fr)} for fr in _uniform_range(int(cfg["count"]), f0, f1))
        items.extend(dict(st) for st in cfg.get("stations") or [])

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

            pname = unique_name(item.get("name", f"{prefix}_x" + f"{x_m:.3f}".replace("-", "m")), used_names)
            pid = v.AddFeaPart(geom_id, fs, v.FEA_SLICE)
            v.SetFeaPartName(pid, pname)
            sm.set_parms(pid, OrientationPlane=v.YZ_ABS, AbsRelParmFlag=v.ABS, AbsCenterLocation=abs_x)
            assign_section(pid, item.get("section", cfg.get("section")), secs_cfg, prop_ids, skin_prop_id,
                           item.get("cap", cfg.get("cap")))
        return len(items)

    n_bh = add_slices(st_cfg.get("bulkheads"), "Bulkhead")
    n_fr = add_slices(st_cfg.get("frames"), "Frame")

    longs = st_cfg.get("longerons")
    angles = []
    if longs:
        if "angles_deg" in longs:
            angles = [float(a) for a in longs["angles_deg"]]
        elif "count" in longs:
            cnt = int(longs["count"])
            if cnt < 2 or cnt % 2 != 0:
                raise SystemExit(f"{body_key}.longerons.count must be a positive even integer (got {cnt})")
            angles = [i * 180.0 / (cnt // 2) for i in range(cnt // 2)]

        half_y, half_z = 0.5 * float(bmax[1] - bmin[1]), 0.5 * float(bmax[2] - bmin[2])
        min_half = min(half_y, half_z)
        offset = longs.get("center_offset_m")
        offset = (min(0.1 * min_half, max(1e-3, 0.02 * min_half)) if min_half > 0 else 0.0) if offset is None else float(offset)
        yc, zc = half_y + offset, half_z + offset

        for ang in angles:
            ang_mod = ang % 180.0
            pname = unique_name(f"Longerons_{f'{ang:g}'.replace('-', 'm')}deg", used_names)
            pid = v.AddFeaPart(geom_id, fs, v.FEA_SLICE)
            v.SetFeaPartName(pid, pname)
            if abs(ang_mod - 90.0) < 1e-6:
                sm.set_parms(pid, AbsRelParmFlag=v.ABS, OrientationPlane=v.XY_ABS, AbsCenterLocation=zc, XRot=0.0)
            else:
                rot = ang_mod if ang_mod <= 90.0 else ang_mod - 180.0
                sm.set_parms(pid, AbsRelParmFlag=v.ABS, OrientationPlane=v.XZ_ABS, AbsCenterLocation=yc, XRot=float(rot))
            assign_section(pid, longs["section"], secs_cfg, prop_ids, skin_prop_id, longs.get("cap"))

    print(f"  built {sname} on '{body_info['geom']}': {n_bh} bulkheads, {n_fr} frames, {len(angles)} longeron planes", flush=True)


def build(inputs_path=sm.DEFAULT_INPUTS, out_path=sm.DEFAULT_VSP3, model_override=None, cfg=None):
    cfg = load_inputs(inputs_path) if cfg is None else cfg
    model_path = os.path.abspath(model_override) if model_override else cfg["_model_path"]
    if not os.path.isfile(model_path):
        raise SystemExit(f"OML model file not found: {model_path}")

    v = sm.vsp()
    v.ClearVSPModel()
    default_mat_names = {v.GetContainerName(m) for m in v.GetFeaMaterialIDVec()}
    v.ReadVSPFile(model_path)
    clear_existing_fea(default_mat_names)
    sm.set_parms(v.FindContainer("Vehicle", 0), StructModelUnit=v.LEN_M, StructUnit=v.SI_UNIT)

    geom_map = {v.GetGeomName(g): g for g in v.FindGeoms()}
    bodies = {k: info for k, info in cfg["bodies"].items() if info is not None}
    for b, info in bodies.items():
        if info["geom"] not in geom_map:
            raise SystemExit(f"body '{b}' geom '{info['geom']}' not found in {model_path} (available: {', '.join(sorted(geom_map))})")

    ctrl_surfs = set()
    for b, info in bodies.items():
        gid = geom_map[info["geom"]]
        for ss in v.GetSubSurfIDVec(gid):
            if v.GetSubSurfType(ss) == v.SS_CONTROL:
                sname = v.GetSubSurfName(gid, ss).strip().lower()
                if sname not in CONTROL_SURFACES:
                    raise SystemExit(
                        f"body '{b}' control subsurface '{v.GetSubSurfName(gid, ss)}' is not allowed "
                        f"(allowed: {', '.join(sorted(CONTROL_SURFACES))})"
                    )
                ctrl_surfs.add(sname)
    loads = cfg.get("loads") or {}
    for mname in ("roll", "pitch_check"):
        mcfg = loads.get(mname)
        if mcfg is not None:
            surf = mcfg["surface"].strip().lower()
            if surf not in ctrl_surfs:
                raise SystemExit(
                    f"loads.{mname}.surface '{mcfg['surface']}' not found as a pre-created SS_CONTROL subsurface "
                    f"on active bodies in {model_path} (found: {', '.join(sorted(ctrl_surfs)) or 'none'})"
                )
    if ctrl_surfs and v.GetNumControlSurfaceGroups() == 0:
        v.AutoGroupVSPAEROControlSurfaces()

    print(f"Building FEA structures from {os.path.basename(model_path)} + {os.path.basename(inputs_path)} ...", flush=True)
    mat_ids = build_materials(cfg["materials"])
    prop_ids = build_sections(cfg["sections"], mat_ids)
    v.Update()

    parent_cache = {}
    for b, info in bodies.items():
        gid, st_cfg = geom_map[info["geom"]], cfg["structures"][b]
        if info["type"] in LIFTING_TYPES:
            parent_key = info.get("attach_to")
            parent_gid = geom_map[bodies[parent_key]["geom"]] if parent_key else None
            build_lifting_surface(b, info, st_cfg, gid, parent_gid, cfg["sections"], prop_ids, parent_cache)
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
    ap.add_argument("--inputs", default=sm.DEFAULT_INPUTS, help="Path to inputs JSON (default: inputs/inputs.json)")
    ap.add_argument("--model", default=None, help="Optional override for OML .vsp3 path")
    ap.add_argument("--out", default=sm.DEFAULT_VSP3, help="Output structural .vsp3 path")
    args = ap.parse_args()
    build(args.inputs, args.out, args.model)


if __name__ == "__main__":
    main()
