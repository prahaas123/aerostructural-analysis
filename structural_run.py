import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection

import build_structure as bs
import structure_model as sm
from maneuvers import balance, pitch_check, roll

CCX = os.environ.get("CCX", r"C:\Users\kprah\calculix\Library\bin\ccx.exe")
CCX_PATH = [os.path.join(os.path.dirname(os.path.dirname(CCX)), "mingw-w64", "bin"), os.path.dirname(CCX)]

MACH_NUDGES = (0.0, 0.03, -0.03, 0.06, -0.06, 0.1, -0.1)
MAX_VALID_DCP = 20.0
REF_CTRL_DEG = 5.0
MAP_NEIGHBOURS = 6
TIE_BAND = 0.005
TIE_TOL = 0.025
MIN_SHELL_AREA = 1e-9
SLIVER_RATIO = 0.5
FE_VERSION = 4
PLANAR_TOL = 1e-4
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
    if not cfg.get("flight_conditions"):
        raise SystemExit("inputs.json missing flight_conditions")

    bodies = {k: dict(info, aero=bool(info.get("aero", info["type"] in ("wing", "htail", "canard"))))
              for k, info in cfg["bodies"].items() if info is not None}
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
        roll=ld.get("roll"), pitch_check=ld.get("pitch_check"),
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
    cases = balance.cases(conds, rcfg) + roll.cases(conds, rcfg) + pitch_check.cases(conds, rcfg)
    if selection == "all":
        return cases
    alias = {"sym": "balance", "pitch": "pitch_check"}
    keys = {alias.get(k, k) for k in selection.split(",")}
    out = [c for c in cases if c["name"] in keys or f"M{c['mach']:g}" in keys or c["maneuver"] in keys]
    if not out:
        raise SystemExit(f"no case matches {selection}; names look like {cases[0]['name']}")
    return out


def set_inputs(analysis, **vals):
    v = sm.vsp()
    for name, val in vals.items():
        t = v.GetAnalysisInputType(analysis, name)
        if t == v.INT_DATA:
            v.SetIntAnalysisInput(analysis, name, [int(val)])
        elif t == v.DOUBLE_DATA:
            v.SetDoubleAnalysisInput(analysis, name, [float(val)])
        elif t == v.STRING_DATA:
            v.SetStringAnalysisInput(analysis, name, [str(val)])
        else:
            raise KeyError(name)


def read_fem2d(path):
    with open(path) as f:
        L = f.read().splitlines()
    nn, nt = int(L[0].split(":")[1]), int(L[1].split(":")[1])
    X = np.array([l.split() for l in L[4:4 + nn]], float)
    i0 = next(i for i, l in enumerate(L) if l.startswith("Node1")) + 1
    T = np.array([l.split() for l in L[i0:i0 + nt]], float)
    j0 = next(i for i, l in enumerate(L) if l.startswith("Tri, DeltaCp")) + 1
    D = np.array([l.split()[1] for l in L[j0:j0 + nt]], float)
    keep = T[:, 3] != 0
    tri = T[keep, :3].astype(int) - 1
    return dict(centroid=X[tri].mean(axis=1), area=T[keep, 5], normal=T[keep, 6:9], dcp=D[keep])


class Aero:
    def __init__(self, vsp3, rcfg, threads, rerun):
        self.vsp3, self.threads, self.rerun = vsp3, threads, rerun
        self.cg_x = rcfg["cg_x"]
        self.weight = rcfg["mtow"] * G0
        self.aero_geoms = rcfg["aero_geoms"]
        self.s_ref, self.c_ref, self.b_ref = rcfg["s_ref"], rcfg["c_ref"], rcfg["b_ref"]
        self.alpha_start, self.alpha_max = rcfg["alpha_start"], rcfg["alpha_max"]
        self.req_surfaces = {rcfg[k]["surface"].strip().lower() for k in ("roll", "pitch_check") if rcfg.get(k)}
        self.vsp_key = (f"{sm.file_md5(vsp3)}|{','.join(self.aero_geoms)}|"
                        f"{self.s_ref:.6g}|{self.c_ref:.6g}|{self.b_ref:.6g}")
        self.v = None
        self.cs_groups = {}
        self.done = set()
        self.mach_used = {}
        self.superpose = {}

    def point(self, c, alpha, ctrl=None):
        if ctrl is not None and abs(ctrl[2]) < 1e-6:
            ctrl = None
        mkey = (c["mach"], c["alt"], ctrl[1] if ctrl else None)
        name = f"M{c['mach']:g}_a{alpha:g}_h{c['alt'] / 1000:g}"
        if ctrl is not None:
            name += f"_{ctrl[0]}_{ctrl[1]}{ctrl[2]:+g}"
        d = os.path.join(sm.WORK, "vspaero", name)
        info = os.path.join(d, "aero.json")
        if os.path.isfile(info) and os.path.isfile(os.path.join(d, "aero.npz")) and (not self.rerun or name in self.done):
            res = sm.read_json(info)
            if res.get("vsp_key") == self.vsp_key:
                if "mx_unit_q" not in res or "my_unit_q" not in res or "max_dcp" not in res:
                    with np.load(os.path.join(d, "aero.npz")) as a:
                        r = a["centroid"] - np.array([self.cg_x, 0.0, 0.0])
                        M = np.cross(r, a["f"]).sum(axis=0)
                        dcp = a["dcp"]
                    res["mx_unit_q"], res["my_unit_q"] = float(M[0]), float(M[1])
                    res["max_dcp"] = round(float(np.max(np.abs(dcp))), 3) if np.all(np.isfinite(dcp)) else float("inf")
                    sm.write_json(info, res)
                if res.get("superposed_from_deg") is not None or res["max_dcp"] <= MAX_VALID_DCP:
                    self.mach_used.setdefault(mkey, res["mach_used"])
                    return dict(res, alpha=alpha, dir=d)
        res = self._run(c, alpha, ctrl, name, d)
        self.done.add(name)
        self.mach_used.setdefault(mkey, res["mach_used"])
        return dict(res, alpha=alpha, dir=d)

    def _init_vsp(self):
        v = sm.vsp()
        v.ClearVSPModel()
        v.ReadVSPFile(self.vsp3)
        for g in v.FindGeoms():
            v.SetSetFlag(g, 3, v.GetGeomName(g) in self.aero_geoms)
        if self.req_surfaces and v.GetNumControlSurfaceGroups() == 0:
            v.AutoGroupVSPAEROControlSurfaces()
            v.Update()
        cids = list(v.GetControlSurfaceGroupIDVec())
        by_name = {v.GetVSPAEROControlGroupName(i).lower(): cid for i, cid in enumerate(cids)}
        self.cs_groups = {}
        for surf in self.req_surfaces:
            match = next((cid for gname, cid in by_name.items() if gname == surf or gname.endswith("_" + surf)), None)
            if match is None:
                raise SystemExit(f"control surface group for '{surf}' not found in {self.vsp3} (found: {sorted(by_name)})")
            gparms = sorted(k for k in sm.parms(match) if k.endswith("_Gain"))
            self.cs_groups[surf] = (match, gparms)
        self.v = v

    def _apply_controls(self, ctrl):
        for surf, (cid, gparms) in self.cs_groups.items():
            if ctrl is not None and surf == ctrl[0]:
                _, mode, deg = ctrl
                if len(gparms) == 2:
                    gains = {gparms[0]: 1.0, gparms[1]: 1.0 if mode == "roll" else -1.0}
                else:
                    gains = {gp: 1.0 for gp in gparms}
                sm.set_parms(cid, ActiveFlag=1, DeflectionAngle=float(deg), **gains)
            else:
                sm.set_parms(cid, ActiveFlag=1, DeflectionAngle=0.0)

    def _superpose(self, c, alpha, ctrl, d_ref, name, d):
        print(f"  VSPAERO {name}: using linear superposition from {d_ref:+g} deg", flush=True)
        t0 = time.time()
        p0 = self.point(c, alpha, None)
        pr = self.point(c, alpha, (ctrl[0], ctrl[1], d_ref))
        with np.load(os.path.join(p0["dir"], "aero.npz")) as a0:
            c0, f0, dcp0 = a0["centroid"], a0["f"], a0["dcp"]
        with np.load(os.path.join(pr["dir"], "aero.npz")) as ar:
            fr, dcpr = ar["f"], ar["dcp"]
        if len(f0) != len(fr):
            raise SystemExit(f"VSPAERO superposition panel count mismatch for {name}: {len(f0)} vs {len(fr)}")
        scale = ctrl[2] / d_ref
        f = f0 + scale * (fr - f0)
        dcp = dcp0 + scale * (dcpr - dcp0)
        r = c0 - np.array([self.cg_x, 0.0, 0.0])
        M = np.cross(r, f).sum(axis=0)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        np.savez(os.path.join(d, "aero.npz"), centroid=c0, f=f, dcp=dcp)
        res = dict(vsp_key=self.vsp_key, mach_used=pr["mach_used"], fz_unit_q=float(f[:, 2].sum()),
                   mx_unit_q=float(M[0]), my_unit_q=float(M[1]),
                   max_dcp=round(float(np.max(np.abs(dcp))), 3),
                   superposed_from_deg=d_ref, seconds=round(time.time() - t0, 1))
        sm.write_json(os.path.join(d, "aero.json"), res)
        print(f"VSPAERO {name}: Mach {res['mach_used']} (superposed from {d_ref:+g} deg), "
              f"Fz {res['fz_unit_q'] * c['q']:9.1f} N, n {res['fz_unit_q'] * c['q'] / self.weight:+.3f}, "
              f"{res['seconds']} s", flush=True)
        return res

    def _run(self, c, alpha, ctrl, name, d):
        if ctrl is not None and (c["mach"], c["alt"], ctrl) in self.superpose:
            return self._superpose(c, alpha, ctrl, self.superpose[(c["mach"], c["alt"], ctrl)], name, d)
        if self.v is None:
            self._init_vsp()
        v = self.v
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        t0 = time.time()
        v.SetVSP3FileName(os.path.join(d, "aero.vsp3"))
        v.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
        set_inputs("VSPAEROComputeGeometry", GeomSet=-1, ThinGeomSet=3)
        v.ExecAnalysis("VSPAEROComputeGeometry")

        machs = [round(c["mach"] + n, 4) for n in MACH_NUDGES]
        mkey = (c["mach"], c["alt"], ctrl[1] if ctrl else None)
        pref = self.mach_used.get(mkey, self.mach_used.get((c["mach"], c["alt"], None)))
        if pref in machs:
            machs.remove(pref)
            machs.insert(0, pref)
        fem2d = os.path.join(d, "aero.fem2d")
        for mach in machs:
            if abs(mach - 1.0) < 0.05:
                continue
            if os.path.exists(fem2d):
                os.remove(fem2d)
            v.SetAnalysisInputDefaults("VSPAEROSweep")
            set_inputs("VSPAEROSweep", GeomSet=-1, ThinGeomSet=3, RefFlag=0,
                       Sref=self.s_ref, cref=self.c_ref, bref=self.b_ref, Xcg=self.cg_x,
                       MachStart=mach, MachNpts=1, Machref=mach, AlphaStart=alpha, AlphaNpts=1,
                       BetaStart=0.0, BetaNpts=1, ReCref=c["re"], NCPU=self.threads,
                       WakeNumIter=1 if mach > 1 else 3, FixedWakeFlag=1 if mach > 1 else 0,
                       RedirectFile=os.path.join(d, "vspaero.log"), **{"2DFEMFlag": 1})
            self._apply_controls(ctrl)
            v.ExecAnalysis("VSPAEROSweep")
            try:
                aero = read_fem2d(fem2d)
            except (OSError, ValueError, StopIteration):
                aero = None
            if aero is not None and np.all(np.isfinite(aero["dcp"])) and float(np.max(np.abs(aero["dcp"]))) <= MAX_VALID_DCP:
                break
            print(f"  VSPAERO failed at Mach {mach} for {name}, nudging Mach", flush=True)
        else:
            if ctrl is not None and abs(ctrl[2]) > REF_CTRL_DEG:
                d_ref = round(math.copysign(min(REF_CTRL_DEG, 0.5 * abs(ctrl[2])), ctrl[2]), 2)
                self.superpose[(c["mach"], c["alt"], ctrl)] = d_ref
                return self._superpose(c, alpha, ctrl, d_ref, name, d)
            raise SystemExit(f"VSPAERO failed for {name} at every Mach nudge")
        f = -(aero["dcp"] * aero["area"])[:, None] * aero["normal"]
        r = aero["centroid"] - np.array([self.cg_x, 0.0, 0.0])
        M = np.cross(r, f).sum(axis=0)
        np.savez(os.path.join(d, "aero.npz"), centroid=aero["centroid"], f=f, dcp=aero["dcp"])
        res = dict(vsp_key=self.vsp_key, mach_used=mach, fz_unit_q=float(f[:, 2].sum()),
                   mx_unit_q=float(M[0]), my_unit_q=float(M[1]),
                   max_dcp=round(float(np.max(np.abs(aero["dcp"]))), 3), seconds=round(time.time() - t0, 1))
        sm.write_json(os.path.join(d, "aero.json"), res)
        print(f"VSPAERO {name}: Mach {mach}, Fz {res['fz_unit_q'] * c['q']:9.1f} N, "
              f"n {res['fz_unit_q'] * c['q'] / self.weight:+.3f}, {res['seconds']} s", flush=True)
        return res


class FEModel:
    def __init__(self, model, bodies, mtow, cg_x):
        self.m, self.bodies, self.mtow = model, bodies, mtow
        geom_to_struct = {s["geom"]: s["name"] for s in model.defs["structures"]}
        self.body_struct, self.struct_body = {}, {}
        for b, info in bodies.items():
            s = geom_to_struct.get(info["geom"])
            if s is None:
                raise SystemExit(f"body '{b}' geom '{info['geom']}' has no FEA structure in {model.defs['vsp3']}")
            self.body_struct[b] = s
            self.struct_body[s] = b

        self.fuse_body = next((b for b, info in bodies.items() if info["type"] == "fuselage"), None)
        wing_body = next((b for b, info in bodies.items() if info["type"] == "wing"), None)
        self.primary_body = self.fuse_body or wing_body or next(iter(bodies))
        self.aero_bodies = [b for b, info in bodies.items() if info["aero"]]
        self.lifting_bodies = [b for b, info in bodies.items() if info["type"] in bs.LIFTING_TYPES]

        self.shell_keep = model.shell_area > MIN_SHELL_AREA
        self._slivers()
        self.used = np.zeros(len(model.xyz), bool)
        self.used[model.shell_conn[self.shell_keep].ravel()] = True
        if len(model.beam_conn):
            self.used[model.beam_conn.ravel()] = True
        self.skin = {}
        for s in self.struct_body:
            nodes = model.nodes_of(s, part_prefix="Skin")
            self.skin[s] = nodes[self.used[nodes]]
        self._skin_trees = {s: cKDTree(model.xyz[n, :2]) for s, n in self.skin.items() if len(n)}
        self._ties()
        self._masses(cg_x)
        self._supports()

    def _quality(self):
        m = self.m
        p = m.xyz[m.shell_conn[:, :3]]
        edge = np.max([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
        return 2 * m.shell_area / np.maximum(edge, 1e-12) >= SLIVER_RATIO * m.shell_thickness

    def _plane_normal(self, k):
        pts = self.m.xyz[np.unique(self.m.shell_conn[k])]
        if len(pts) < 3:
            return None
        d = pts - pts.mean(axis=0)
        ev, evec = np.linalg.eigh(d.T @ d)
        return evec[:, 0] if math.sqrt(max(float(ev[0]), 0.0) / len(pts)) < PLANAR_TOL else None

    def _slivers(self):
        m = self.m
        c = m.shell_conn
        good = self._quality()
        part_elems = {}
        for e in np.where(self.shell_keep)[0]:
            part_elems.setdefault((m.shell_struct[e], m.shell_part[e]), []).append(e)
        self.planar_parts = []
        bad = []
        for idx_list in part_elems.values():
            k = np.array(idx_list, dtype=int)
            n0 = self._plane_normal(k)
            if n0 is None:
                bad.extend(k[~good[k]])
            else:
                self.planar_parts.append((k, n0))
        self.shell_keep[bad] = False
        self.good = self.shell_keep & good
        self.sliver_eq = []
        if bad:
            edges = set()
            for e in np.where(self.shell_keep)[0]:
                for i in range(3):
                    a, b = int(c[e, i]), int(c[e, (i + 1) % 3])
                    edges.add((a, b) if a < b else (b, a))
            dep = set()
            for e in bad:
                p = m.xyz[c[e, :3]]
                i = int(np.argmax([np.linalg.norm(p[(j + 1) % 3] - p[j]) for j in range(3)]))
                A, B, P = int(c[e, i]), int(c[e, (i + 1) % 3]), int(c[e, (i + 2) % 3])
                M = int(c[e, 3 + i])
                if ((A, B) if A < B else (B, A)) not in edges:
                    continue
                ab = m.xyz[B] - m.xyz[A]
                for d in (P, int(c[e, 3 + (i + 1) % 3]), int(c[e, 3 + (i + 2) % 3])):
                    if d in dep or d in (A, B, M):
                        continue
                    sa = float(np.clip((m.xyz[d] - m.xyz[A]).dot(ab) / ab.dot(ab), 0, 1))
                    self.sliver_eq.append((d, ((A, (1 - sa) * (1 - 2 * sa)), (M, 4 * sa * (1 - sa)), (B, sa * (2 * sa - 1)))))
                    dep.add(d)
        self.n_sliver = len(bad)

    def _ties(self):
        m = self.m
        self.ties, self.y_side, gaps, parent_trees = [], {}, [], {}
        for b, info in self.bodies.items():
            cs = self.body_struct[b]
            if info["type"] in ("wing", "htail", "canard"):
                self.y_side[b] = float(np.abs(m.xyz[self.skin[cs], 1]).min())
            parent = info.get("attach_to")
            if not parent:
                continue
            ps = self.body_struct[parent]
            if ps not in parent_trees:
                pe = np.where((m.shell_struct == ps) & self.shell_keep)[0]
                parent_trees[ps] = (pe, cKDTree(m.shell_centroid[pe]))
            pe, tree = parent_trees[ps]

            cnodes = m.nodes_of(cs, beams=True)
            cnodes = cnodes[self.used[cnodes]]
            cskin, pskin, btype = self.skin[cs], self.skin[ps], info["type"]
            if btype == "vtail":
                p_zmid = float(m.xyz[pskin, 2].mean())
                z_lo, z_hi = float(m.xyz[cskin, 2].min()), float(m.xyz[cskin, 2].max())
                cand = cnodes[m.xyz[cnodes, 2] <= z_lo + TIE_BAND] if abs(z_lo - p_zmid) <= abs(z_hi - p_zmid) else cnodes[m.xyz[cnodes, 2] >= z_hi - TIE_BAND]
            elif btype in bs.LIFTING_TYPES:
                y_root = self.y_side[b]
                if y_root < 1e-3:
                    cand = cnodes[np.abs(m.xyz[cnodes, 1]) <= max(TIE_TOL, float(np.abs(m.xyz[pskin, 1]).max()) + TIE_BAND)]
                else:
                    cand = cnodes[np.abs(np.abs(m.xyz[cnodes, 1]) - y_root) <= TIE_BAND]
            else:
                cand = cnodes[tree.query(m.xyz[cnodes], k=1)[0] <= max(0.1, 4.0 * TIE_TOL)]

            if not len(cand):
                continue
            k_q = min(12, len(pe))
            _, near = tree.query(m.xyz[cand], k=k_q)
            if k_q == 1:
                near = near[:, None]
            for n, ks in zip(cand, near):
                best = None
                for e in pe[ks]:
                    d, L = project_tri(m.xyz[n], m.xyz[m.shell_conn[e, :3]])
                    if best is None or d < best[0]:
                        best = (d, e, L)
                d, e, L = best
                if d > TIE_TOL:
                    continue
                N = np.array([L[0] * (2 * L[0] - 1), L[1] * (2 * L[1] - 1), L[2] * (2 * L[2] - 1),
                              4 * L[0] * L[1], 4 * L[1] * L[2], 4 * L[2] * L[0]])
                self.ties.append((int(n), tuple(zip(m.shell_conn[e], N))))
                gaps.append(d)
        self.tie_gap = np.array(gaps, dtype=float)

    def _masses(self, cg_x):
        m = self.m
        nm = m.nodal_mass() * self.used
        ms = nm.sum()
        xs = (nm * m.xyz[:, 0]).sum() / ms
        mns = self.mtow - ms
        if mns <= 0:
            raise SystemExit(f"structure {ms:.2f} kg is heavier than MTOW {self.mtow} kg")
        x_ns = (self.mtow * cg_x - ms * xs) / mns
        ps = self.body_struct[self.primary_body]
        skin_mask = np.zeros(len(m.xyz), bool)
        skin_mask[self.skin[ps]] = True
        prefixes = ("Bulkhead", "Frame") if self.bodies[self.primary_body]["type"] in bs.BODY_TYPES else ("Rib",)
        stations = []
        parts = np.r_[m.shell_part[m.shell_struct == ps], m.beam_part[m.beam_struct == ps]]
        for part in dict.fromkeys(parts):
            if str(part).startswith(prefixes):
                nodes = m.nodes_of(ps, part=str(part), beams=True)
                nodes = nodes[skin_mask[nodes]]
                if len(nodes):
                    stations.append((m.xyz[nodes, 0].mean(), nodes))
        if not stations:
            stations = [(m.xyz[n, 0], np.array([n])) for n in self.skin[ps]]
        xst = np.array([s[0] for s in stations])
        w = np.full(len(xst), mns / len(xst))
        dx = xst - xst.mean()
        if np.any(dx != 0):
            w = w * (1.0 + len(xst) * (x_ns - xst.mean()) * dx / (dx ** 2).sum())
        if np.any(w < 0):
            if not xst.min() <= x_ns <= xst.max():
                raise SystemExit(f"non-structural CG x {x_ns:.3f} m lies outside the {self.primary_body} stations")
            lo = np.where(xst <= x_ns)[0][np.argmax(xst[xst <= x_ns])]
            hi = np.where(xst >= x_ns)[0][np.argmin(xst[xst >= x_ns])]
            w = np.zeros(len(xst))
            f = 0.0 if hi == lo else (x_ns - xst[lo]) / (xst[hi] - xst[lo])
            w[lo] += mns * (1 - f)
            w[hi] += mns * f
        self.point_mass = np.zeros(len(m.xyz))
        for (x, nodes), wi in zip(stations, w):
            self.point_mass[nodes] += wi / len(nodes)
        self.station_mass = [(float(x), float(wi)) for (x, _), wi in zip(stations, w)]
        self.mass = nm + self.point_mass
        self.struct_mass = ms
        self.cg = (self.mass[:, None] * m.xyz).sum(axis=0) / self.mass.sum()

    def _supports(self):
        m = self.m
        dep = {d for d, _ in self.sliver_eq}
        ps = self.body_struct[self.primary_body]
        skin = np.array([n for n in self.skin[ps] if n not in dep])
        x_lo, x_hi = float(m.xyz[skin, 0].min()), float(m.xyz[skin, 0].max())
        L = max(x_hi - x_lo, 1e-3)
        x0 = max(x_lo + 0.08 * L, self.cg[0] - min(0.30, 0.20 * L))
        x1 = min(x_hi - 0.08 * L, self.cg[0] + min(0.25, 0.16 * L))
        band = max(0.02, 0.02 * L)

        def near(x):
            s = skin[np.abs(m.xyz[skin, 0] - x) < band]
            return s if len(s) else skin[np.argsort(np.abs(m.xyz[skin, 0] - x))[:20]]
        a, b = near(x0), near(x1)
        self.supports = [(int(a[np.argmin(m.xyz[a, 2])]), (1, 2, 3)), (int(b[np.argmin(m.xyz[b, 2])]), (2, 3)),
                         (int(a[np.argmax(m.xyz[a, 1])]), (3,))]

    def map_aero(self, aero_f, centroids):
        F = np.zeros((len(self.m.xyz), 3))
        fs = self.body_struct[self.fuse_body] if self.fuse_body else None

        def spread(sel, sname):
            if not sel.any():
                return
            nodes = self.skin[sname]
            k_n = min(MAP_NEIGHBOURS, len(nodes))
            d, k = self._skin_trees[sname].query(centroids[sel, :2], k=k_n)
            if k_n == 1:
                d, k = d[:, None], k[:, None]
            w = 1.0 / np.maximum(d, 1e-4)
            w /= w.sum(axis=1, keepdims=True)
            for j in range(k_n):
                np.add.at(F, nodes[k[:, j]], aero_f[sel] * w[:, j:j + 1])

        if len(self.aero_bodies) == 1:
            owner = np.zeros(len(centroids), dtype=int)
        else:
            dists = [self._skin_trees[self.body_struct[b]].query(centroids[:, :2], k=1)[0] for b in self.aero_bodies]
            owner = np.argmin(np.vstack(dists), axis=0)

        for idx, b in enumerate(self.aero_bodies):
            sel = owner == idx
            if not sel.any():
                continue
            bs_name = self.body_struct[b]
            ys = self.y_side.get(b, 0.0)
            if fs is not None and ys > 1e-4:
                out = sel & (np.abs(centroids[:, 1]) >= ys)
                spread(out, bs_name)
                spread(sel & ~out, fs)
            else:
                spread(sel, bs_name)
        return F

    def inertia(self, F):
        r = self.m.xyz - self.cg
        m = self.mass
        I = sm.inertia_tensor(m, self.m.xyz, self.cg)
        a = F.sum(axis=0) / m.sum()
        alpha = np.linalg.solve(I, np.cross(r, F).sum(axis=0))
        return -m[:, None] * (a + np.cross(alpha, r)), float(a[2] / G0), alpha

    def write_model(self, path):
        m, mats = self.m, self.m.materials
        L = ["*NODE, NSET=NALL"]
        L += [f"{i + 1},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g}" for i, p in enumerate(m.xyz)]
        shells = np.where(self.shell_keep)[0]
        self.shell_eid = np.zeros(len(m.shell_conn), int)
        self.shell_eid[shells] = np.arange(1, len(shells) + 1)
        L.append("*ELEMENT, TYPE=S6, ELSET=SHELLS")
        L += [f"{self.shell_eid[e]}," + ",".join(str(n + 1) for n in m.shell_conn[e]) for e in shells]
        nb = len(m.beam_conn)
        self.beam_eid = np.arange(len(shells) + 1, len(shells) + 1 + nb)
        if nb:
            L.append("*ELEMENT, TYPE=B32R, ELSET=BEAMS")
            L += [f"{self.beam_eid[e]}," + ",".join(str(n + 1) for n in m.beam_conn[e]) for e in range(nb)]

        used_mats = {l[0] for p in set(m.shell_prop[shells]) for l in m.properties[p]["layers"]}
        beam_mats = {m.properties[p]["material"] for p in set(m.beam_prop)}
        for name in sorted(used_mats):
            L += self._material(name, mats[name], iso=False)
        for name in sorted(beam_mats):
            L += self._material(name + "_BEAM", mats[name], iso=True)

        def add_elset(name, eids):
            L.append(f"*ELSET, ELSET={name}")
            L.extend(",".join(map(str, eids[i:i + 12])) for i in range(0, len(eids), 12))

        n = m.shell_normal.copy()
        idx = np.argmax(np.abs(n), axis=1)
        n *= np.sign(n[np.arange(len(n)), idx])[:, None]
        _, binid = np.unique(np.round(n * 8).astype(int), axis=0, return_inverse=True)
        binid = binid.ravel()
        orient, groups = {}, {}
        for e in shells:
            groups.setdefault((m.shell_prop[e], binid[e]), []).append(self.shell_eid[e])
        for (prop, b), eids in sorted(groups.items()):
            if b not in orient:
                nb_ = n[binid == b].mean(axis=0)
                nb_ /= np.linalg.norm(nb_)
                g = np.eye(3)[0 if abs(nb_[0]) < 0.7 else (1 if abs(nb_[1]) < 0.7 else 2)]
                a = g - g.dot(nb_) * nb_
                a /= np.linalg.norm(a)
                orient[b] = (a, np.cross(nb_, a), set())
            name = f"G_{re.sub(r'[^A-Za-z0-9]', '', prop)}_{b}"
            add_elset(name, eids)
            L.append(f"*SHELL SECTION, ELSET={name}, COMPOSITE, OFFSET=0")
            for mat, t, th in m.properties[prop]["layers"]:
                oname = f"OR{b}_{int(round(th * 100))}".replace("-", "m")
                orient[b][2].add((oname, th))
                L.append(f"{t:.9g},,{mat},{oname}")
        for b, (a, bb, names) in orient.items():
            for oname, th in sorted(names):
                L.append(f"*ORIENTATION, NAME={oname}, SYSTEM=RECTANGULAR")
                L.append(",".join(f"{v:.9g}" for v in (*a, *bb)))
                if th != 0:
                    L.append(f"3,{th:.9g}")

        if nb:
            body_x_index = {}
            for sname, bkey in self.struct_body.items():
                if self.bodies[bkey]["type"] in bs.BODY_TYPES:
                    sn = self.skin[sname]
                    o = np.argsort(m.xyz[sn, 0])
                    body_x_index[sname] = (sn[o], m.xyz[sn[o], 0])

            bgroups = {}
            for e in range(nb):
                t, c, sname = m.beam_dir[e], m.beam_centroid[e], str(m.beam_struct[e])
                btype = self.bodies[self.struct_body[sname]]["type"]
                if btype in bs.BODY_TYPES and sname in body_x_index:
                    sn_s, sx_s = body_x_index[sname]
                    i0, i1 = np.searchsorted(sx_s, [c[0] - 0.02, c[0] + 0.02])
                    r = c - m.xyz[sn_s[i0:i1]].mean(axis=0) if i1 > i0 else np.array([0.0, 0.0, 1.0])
                    r[0] = 0.0
                else:
                    r = np.array([0.0, 1.0, 0.0]) if btype == "vtail" else np.array([0.0, 0.0, 1.0])
                if np.linalg.norm(r - r.dot(t) * t) < 1e-6:
                    r = np.eye(3)[np.argmin(np.abs(t))]
                n1 = r - r.dot(t) * t
                n1 /= np.linalg.norm(n1)
                bgroups.setdefault((m.beam_prop[e], *np.round(n1 * 6).astype(int)), []).append((self.beam_eid[e], n1))

            for i, (bkey_g, items) in enumerate(sorted(bgroups.items())):
                p = m.properties[bkey_g[0]]
                n1 = np.mean([n_ for _, n_ in items], axis=0)
                name = f"B_{re.sub(r'[^A-Za-z0-9]', '', bkey_g[0])}_{i}"
                add_elset(name, [e for e, _ in items])
                L.append(f"*BEAM SECTION, ELSET={name}, MATERIAL={p['material']}_BEAM, SECTION={p['section']}")
                d = p["dims"]
                L.append({
                    "RECT": f"{d[0]:.9g},{d[1]:.9g}",
                    "CIRC": f"{2.0 * d[0]:.9g},{2.0 * d[0]:.9g}",
                    "PIPE": f"{d[0]:.9g},{d[0] - d[1]:.9g}",
                    "BOX":  f"{d[0]:.9g},{d[1]:.9g},{d[3]:.9g},{d[2]:.9g},{d[3]:.9g},{d[2]:.9g}",
                }[p["section"]])
                L.append(",".join(f"{v:.9g}" for v in n1 / np.linalg.norm(n1)))

        normals = self._normals()
        if normals:
            L.append("*NORMAL")
            L.extend(f"{self.shell_eid[e]},{n_ + 1},{v[0]:.9g},{v[1]:.9g},{v[2]:.9g}" for e, n_, v in normals)
        tied = {s for s, _ in self.ties}
        eqs = self.ties + [q for q in self.sliver_eq if q[0] not in tied]
        if eqs:
            L.append("*EQUATION")
            for d, terms in eqs:
                terms = [(n_, w) for n_, w in terms if abs(w) > 1e-12]
                for dof in (1, 2, 3):
                    L.append(str(1 + len(terms)))
                    t = [f"{d + 1},{dof},1."] + [f"{n_ + 1},{dof},{-w:.12g}" for n_, w in terms]
                    L += [",".join(t[i:i + 4]) for i in range(0, len(t), 4)]
        L.append("*NSET, NSET=NSUP")
        L.append(",".join(str(n_ + 1) for n_, _ in self.supports))
        L.append("*BOUNDARY")
        for n_, dofs in self.supports:
            L += [f"{n_ + 1},{d},{d}" for d in dofs]
        with open(path, "w") as f:
            f.write("\n".join(L) + "\n")

    def _normals(self):
        m = self.m
        out = []
        for k, n0 in self.planar_parts:
            for e in k:
                v = n0 if m.shell_normal[e].dot(n0) >= 0 else -n0
                out.extend((e, n_, v) for n_ in m.shell_conn[e])
        return out

    @staticmethod
    def _material(name, d, iso):
        L = [f"*MATERIAL, NAME={name}"]
        if d["kind"] == "iso":
            L += ["*ELASTIC", f"{d['E']:.9g},{d['nu']:.9g}"]
        elif iso:
            L += ["*ELASTIC", f"{d['E1']:.9g},{d['nu12']:.9g}"]
        else:
            L += ["*ELASTIC, TYPE=ENGINEERING CONSTANTS",
                  ",".join(f"{d[k]:.9g}" for k in ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12", "G13")),
                  f"{d['G23']:.9g},0."]
        return L + ["*DENSITY", f"{d['rho']:.9g}"]


def project_tri(p, t):
    a, b, c = t
    n = np.cross(b - a, c - a)
    n2 = n.dot(n)
    q = p - n * (p - a).dot(n) / n2
    l1 = np.cross(c - b, q - b).dot(n) / n2
    l2 = np.cross(a - c, q - c).dot(n) / n2
    L = np.array([l1, l2, 1 - l1 - l2])
    if L.min() < 0:
        L = np.clip(L, 0, None)
        L /= L.sum()
        q = L @ t
    return float(np.linalg.norm(p - q)), L


def write_case(path, F, beams):
    L = ["*INCLUDE, INPUT=../../model.inp", "*STEP", "*STATIC", "*CLOAD"]
    for n in np.where(np.abs(F).max(axis=1) > 1e-9)[0]:
        for d in range(3):
            if abs(F[n, d]) > 1e-12:
                L.append(f"{n + 1},{d + 1},{F[n, d]:.9g}")
    L += ["*NODE FILE, OUTPUT=2D", "U", "*NODE PRINT, NSET=NSUP, TOTALS=YES", "RF", "*EL PRINT, ELSET=SHELLS", "S"]
    if beams:
        L += ["*EL PRINT, ELSET=BEAMS", "S"]
    L.append("*END STEP")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def run_ccx(d, name, threads):
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(CCX_PATH + [env.get("PATH", "")])
    env["OMP_NUM_THREADS"] = str(threads)
    env["CCX_NPROC_EQUATION_SOLVER"] = str(threads)
    log_path = os.path.join(d, "ccx.log")
    with open(log_path, "w") as log:
        r = subprocess.run([CCX, "-i", name], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT)
    with open(log_path) as f:
        txt = f.read()
    if r.returncode != 0 or "Job finished" not in txt:
        err = [l for l in txt.splitlines() if "ERROR" in l.upper()][:5]
        raise RuntimeError(f"ccx failed in {d}: " + " | ".join(err))


def read_frd_disp(path, n):
    U = np.zeros((n, 3))
    with open(path) as f:
        for l in f:
            if l.startswith(" -4  DISP"):
                break
        for l in f:
            if l.startswith(" -3"):
                break
            if l.startswith(" -1"):
                nid = int(l[3:13])
                if nid <= n:
                    U[nid - 1] = [float(l[13 + 12 * j:25 + 12 * j]) for j in range(3)]
    return U


def read_dat(path):
    blocks, cur, rf = {}, None, {}
    with open(path) as f:
        for l in f:
            if "stresses (elem" in l:
                cur = blocks.setdefault(re.search(r"for set (\S+)", l).group(1), [])
                continue
            if "forces (fx,fy,fz)" in l:
                cur = None
                continue
            a = l.split()
            if not a:
                continue
            if cur is not None and len(a) >= 8 and a[0].isdigit():
                cur.append(tuple(map(float, a[:8])))
            elif cur is None and len(a) == 4 and a[0].isdigit():
                rf[int(a[0])] = [float(v) for v in a[1:]]
    return {k: np.array(v, float) for k, v in blocks.items()}, rf


def tsai_wu(s1, s2, s12, a):
    F1, F2 = 1 / a["Xt"] - 1 / a["Xc"], 1 / a["Yt"] - 1 / a["Yc"]
    F11, F22, F66 = 1 / (a["Xt"] * a["Xc"]), 1 / (a["Yt"] * a["Yc"]), 1 / a["S"] ** 2
    F12 = -0.5 * math.sqrt(F11 * F22)
    A = F11 * s1 ** 2 + F22 * s2 ** 2 + F66 * s12 ** 2 + 2 * F12 * s1 * s2
    B = F1 * s1 + F2 * s2
    return 0.5 * (B + np.sqrt(np.maximum(B * B + 4.0 * A, 0.0)))


def failure(fe, S, strength):
    m = fe.m
    nsh = int(fe.shell_keep.sum())
    fi = np.zeros(len(m.shell_conn))
    fi_face = np.zeros(len(m.shell_conn))
    fi_core = np.zeros(len(m.shell_conn))
    eid2shell = np.zeros(nsh + 1, int)
    eid2shell[fe.shell_eid[fe.shell_keep]] = np.where(fe.shell_keep)[0]
    s = S.get("SHELLS")
    if s is not None and len(s):
        e = eid2shell[s[:, 0].astype(int)]
        layer = (s[:, 1].astype(int) - 1) // 6
        mats_list = sorted(strength)
        mat_id = {name: i for i, name in enumerate(mats_list)}
        props = sorted(set(m.shell_prop))
        nl = max(len(m.properties[p]["layers"]) for p in props)
        table = np.full((len(props), nl), -1, dtype=int)
        for i, p in enumerate(props):
            for j, (name, _, _) in enumerate(m.properties[p]["layers"]):
                table[i, j] = mat_id.get(name, -1)
        pidx = np.searchsorted(props, m.shell_prop)
        lay_id = table[pidx[e], np.minimum(layer, nl - 1)]
        val = np.zeros(len(s))
        is_face = np.zeros(len(s), bool)
        for mid, name in enumerate(mats_list):
            k = lay_id == mid
            if not k.any():
                continue
            a = strength[name]
            s1, s2, s3, s12, s13, s23 = (s[k, 2 + i] for i in range(6))
            if a["kind"] == "ply":
                val[k] = tsai_wu(s1, s2, s12, a)
                is_face[k] = True
            elif a["kind"] == "core":
                val[k] = np.maximum.reduce([np.hypot(s13, s23) / a["S"], np.maximum(np.maximum(s1, s2), 0) / a["Xt"],
                                            np.maximum(-np.minimum(s1, s2), 0) / a["Xc"]])
            else:
                vm = np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2) + 3 * (s12 ** 2 + s13 ** 2 + s23 ** 2))
                val[k] = vm / min(a["Xt"], a["Xc"])
                is_face[k] = True
        np.maximum.at(fi, e, val)
        np.maximum.at(fi_face, e[is_face], val[is_face])
        np.maximum.at(fi_core, e[~is_face], val[~is_face])
    fib = np.zeros(len(m.beam_conn))
    b = S.get("BEAMS")
    if b is not None and len(b):
        e = b[:, 0].astype(int) - fe.beam_eid[0]
        t = m.beam_dir[e]
        sx = np.array([[b[:, 2], b[:, 5], b[:, 6]], [b[:, 5], b[:, 3], b[:, 7]], [b[:, 6], b[:, 7], b[:, 4]]]).transpose(2, 0, 1)
        ax = np.einsum("ni,nij,nj->n", t, sx, t)
        lim_t = {p: strength.get(m.properties[p]["material"], {}).get("Xt", np.inf) for p in set(m.beam_prop)}
        lim_c = {p: strength.get(m.properties[p]["material"], {}).get("Xc", np.inf) for p in set(m.beam_prop)}
        lt = np.array([lim_t[p] for p in m.beam_prop[e]], dtype=float)
        lc = np.array([lim_c[p] for p in m.beam_prop[e]], dtype=float)
        np.maximum.at(fib, e, np.where(ax >= 0, ax / lt, -ax / lc))
    return fi, fi_face, fi_core, fib


def run_case(fe, case, aero, rcfg, threads, rerun, groups, key):
    d = os.path.join(sm.WORK, "fea", "cases", case["name"])
    res_file = os.path.join(d, "result.json")
    npz = os.path.join(d, "result.npz")
    m, q, fos = fe.m, case["q"], rcfg["fos"]
    if not rerun and os.path.isfile(npz):
        with np.load(npz) as r:
            meta = json.loads(str(r["meta"]))
            if meta.get("key") == key:
                return evaluate(fe, case, groups, r, meta, res_file)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    f = aero["f"] * q
    fz = float(f[:, 2].sum())
    Fa = fe.map_aero(f * fos, aero["centroid"])
    Fi, n_z, alpha_acc = fe.inertia(Fa)
    F = Fa + Fi
    write_case(os.path.join(d, "case.inp"), F, len(m.beam_conn) > 0)
    t0 = time.time()
    run_ccx(d, "case", threads)
    U = read_frd_disp(os.path.join(d, "case.frd"), len(m.xyz))
    S, rf = read_dat(os.path.join(d, "case.dat"))
    fi, fi_face, fi_core, fib = failure(fe, S, rcfg["strength"])
    for junk in ("case.dat", "spooles.out", "case.cvg", "case.sta", "case.12d", "case.frd"):
        p = os.path.join(d, junk)
        if os.path.exists(p):
            os.remove(p)
    meta = dict(key=key, fz=fz, fos=fos, n_z=n_z, alpha_acc=alpha_acc.tolist(), ccx_seconds=round(time.time() - t0, 1),
                reaction_max=max((abs(v) for r_ in rf.values() for v in r_), default=0.0))
    data = dict(U=U, F=F, Fa=Fa, fi=fi, fi_face=fi_face, fi_core=fi_core, fib=fib)
    np.savez_compressed(npz, **data, meta=json.dumps(meta))
    return evaluate(fe, case, groups, data, meta, res_file)


def evaluate(fe, case, groups, r, meta, res_file):
    m = fe.m
    U, Fa, fi, fi_face, fi_core, fib = (r[k] for k in ("U", "Fa", "fi", "fi_face", "fi_core", "fib"))
    gs, gb = groups
    acc = meta["alpha_acc"]
    res = dict(case=case["name"], maneuver=case["maneuver"], mach=case["mach"], alt_km=case["alt"] / 1000,
               q_Pa=round(case["q"], 1), vspaero_mach=case["vspaero_mach"], alpha=case["alpha"],
               delta_deg=case["delta_deg"], alpha_capped=case["capped"], n_target=case["n_target"],
               n_limit=round(case["n_limit"], 3), vspaero_Fz_N=round(meta["fz"], 2),
               fos=meta["fos"], applied_aero_Fz_N=round(float(Fa[:, 2].sum()), 2), n_ult=round(meta["n_z"], 3),
               p_dot_rad_s2=round(acc[0] / meta["fos"], 2), q_dot_rad_s2=round(acc[1] / meta["fos"], 2))

    for b in fe.lifting_bodies:
        bn = fe.skin[fe.body_struct[b]]
        if not len(bn):
            continue
        if fe.bodies[b]["type"] == "vtail":
            z_span = m.xyz[bn, 2]
            tip = bn[z_span > z_span.max() - max(0.01, 0.05 * np.ptp(z_span))]
            res[f"{b}_tip_mm"] = round(1e3 * float(np.linalg.norm(U[tip], axis=1).max()), 2)
        else:
            y = m.xyz[bn, 1]
            y_thr = 0.95 * np.abs(y).max()
            dz_r = 1e3 * float(U[bn[y > y_thr], 2].mean()) if (y > y_thr).any() else 0.0
            dz_l = 1e3 * float(U[bn[y < -y_thr], 2].mean()) if (y < -y_thr).any() else 0.0
            res[f"{b}_tip_R_dz_mm"] = round(dz_r, 2)
            res[f"{b}_tip_L_dz_mm"] = round(dz_l, 2)
            res[f"{b}_tip_dz_mm"] = round(dz_r if abs(dz_r) >= abs(dz_l) else dz_l, 2)

    res["max_U_mm"] = round(1e3 * float(np.linalg.norm(U, axis=1).max()), 2)
    res["reaction_max_N"] = round(meta["reaction_max"], 3)
    res["ccx_seconds"] = meta["ccx_seconds"]

    best = (-1.0, None)
    for g in dict.fromkeys(np.r_[gs, gb]):
        ks, kb = (gs == g) & fe.good, gb == g
        v = max(fi[ks].max() if ks.any() else 0.0, fib[kb].max() if kb.any() else 0.0)
        res[f"FI {g}"] = round(float(v), 4)
        if v > best[0]:
            best = (v, g)
    res["max_FI"], res["max_FI_group"] = round(float(best[0]), 4), best[1]
    k = int(np.argmax(np.r_[np.where(fe.good, fi, 0), fib]))
    loc = m.shell_centroid[k] if k < len(fi) else m.beam_centroid[k - len(fi)]
    res["max_FI_at"] = [round(float(v), 3) for v in loc]
    res["max_FI_face"] = round(float(fi_face[fe.good].max()) if fe.good.any() else 0.0, 4)
    res["max_FI_core"] = round(float(fi_core[fe.good].max()) if fe.good.any() else 0.0, 4)
    res["max_FI_beam"] = round(float(fib.max()) if len(fib) else 0.0, 4)
    res["max_FI_raw"] = round(float(fi[fe.shell_keep].max()) if fe.shell_keep.any() else 0.0, 4)
    sm.write_json(res_file, res)
    return res


def write_vtu(fe, groups, r, path):
    import vtk
    from vtk.util import numpy_support as ns
    m = fe.m
    g = vtk.vtkUnstructuredGrid()
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(m.xyz.copy(), deep=True))
    g.SetPoints(pts)
    shells = np.where(fe.shell_keep)[0]
    for e in shells:
        g.InsertNextCell(vtk.VTK_QUADRATIC_TRIANGLE, 6, [int(n) for n in m.shell_conn[e]])
    for c in m.beam_conn:
        g.InsertNextCell(vtk.VTK_QUADRATIC_EDGE, 3, [int(c[0]), int(c[2]), int(c[1])])
    gs, gb = groups
    names = list(dict.fromkeys(np.r_[gs, gb]))
    name_idx = {n: i for i, n in enumerate(names)}
    cell = dict(FI=np.r_[r["fi"][shells], r["fib"]], FI_face=np.r_[r["fi_face"][shells], r["fib"]],
                FI_core=np.r_[r["fi_core"][shells], np.zeros(len(r["fib"]))],
                group=np.r_[[name_idx[x] for x in gs[shells]], [name_idx[x] for x in gb]].astype(float),
                thickness=np.r_[m.shell_thickness[shells], np.zeros(len(r["fib"]))],
                assessed=np.r_[fe.good[shells], np.ones(len(r["fib"]), bool)].astype(float))
    for k, v in cell.items():
        a = ns.numpy_to_vtk(np.ascontiguousarray(v, float), deep=True)
        a.SetName(k)
        g.GetCellData().AddArray(a)
    for k in ("U", "F", "Fa"):
        a = ns.numpy_to_vtk(np.ascontiguousarray(r[k], float), deep=True)
        a.SetName(k)
        g.GetPointData().AddArray(a)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(g)
    w.SetDataModeToBinary()
    w.Write()
    with open(path.replace(".vtu", "_groups.txt"), "w") as f:
        f.write("\n".join(f"{i} {n}" for i, n in enumerate(names)) + "\n")


def fi_cmap():
    cm = matplotlib.colors.ListedColormap(plt.get_cmap("turbo")(np.linspace(0.0, 0.88, 256)), name="fi_turbo")
    cm.set_bad("0.6")
    cm.set_over("#d60000")
    return cm


def draw_shells(ax, fe, values, view, cmap, vmin, vmax):
    m = fe.m
    shells = np.where(fe.shell_keep)[0]
    pts = m.xyz[m.shell_conn[shells, :3]][:, :, list(view)]
    d1, d2 = pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]
    edge = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 0.2 * m.shell_area[shells]
    cm = cmap.copy() if isinstance(cmap, matplotlib.colors.Colormap) else plt.get_cmap(cmap).copy()
    cm.set_bad("0.6")
    v = values[shells]
    o = np.argsort(np.nan_to_num(v[~edge], nan=-np.inf))
    pc = PolyCollection(pts[~edge][o], array=v[~edge][o], cmap=cm, edgecolors="face", linewidths=0.2)
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    if edge.any():
        pe = pts[edge]
        i = np.argmax(np.stack([np.linalg.norm(pe[:, a] - pe[:, b], axis=1) for a, b in ((0, 1), (1, 2), (0, 2))]), axis=0)
        ends = np.array([(0, 1), (1, 2), (0, 2)])[i]
        seg = np.stack([pe[np.arange(len(pe)), ends[:, 0]], pe[np.arange(len(pe)), ends[:, 1]]], axis=1)
        o = np.argsort(np.nan_to_num(v[edge], nan=-np.inf))
        lc = LineCollection(seg[o], array=v[edge][o], cmap=cm, linewidths=1.6)
        lc.set_clim(vmin, vmax)
        ax.add_collection(lc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return pc


def case_plots(fe, case, res, r, out, umax):
    m = fe.m
    os.makedirs(out, exist_ok=True)
    cm = fi_cmap()
    fi_plot = np.where(fe.good, np.where(r["fi"] >= 1.0, np.maximum(r["fi"], 1.001), r["fi"]), np.nan)
    fib_plot = np.where(r["fib"] >= 1.0, np.maximum(r["fib"], 1.001), r["fib"]) if len(m.beam_conn) else r["fib"]
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw=dict(height_ratios=[2.2, 1]))
    for ax, view, lab in ((axs[0], (0, 1), "y [m]"), (axs[1], (0, 2), "z [m]")):
        pc = draw_shells(ax, fe, fi_plot, view, cm, 0.0, 1.0)
        if len(m.beam_conn):
            order = np.argsort(fib_plot)
            seg = m.xyz[m.beam_conn[order][:, [0, 2]]][:, :, list(view)]
            lc = LineCollection(seg, array=fib_plot[order], cmap=cm, linewidths=1.5)
            lc.set_clim(0.0, 1.0)
            ax.add_collection(lc)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.2)
    axs[1].set_xlabel("x [m]")
    fig.colorbar(pc, ax=axs, extend="max",
                 label="failure index (ultimate load; red >= 1.0 = failure, grey = element too small to assess)", shrink=0.8)
    tip_txt = f", wing tip dz {res['wing_tip_dz_mm']:.1f} mm" if "wing_tip_dz_mm" in res else ""
    axs[0].set_title(f"{case['name']}: max FI {res['max_FI']:.3f} ({res['max_FI_group']}), n_ult {res['n_ult']:.2f}{tip_txt}")
    fig.savefig(os.path.join(out, "failure_index.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    U = r["U"]
    umag = 1e3 * np.linalg.norm(U, axis=1)
    ue = umag[m.shell_conn[:, :3]].mean(axis=1)
    scale = 1.0
    fig, axs = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
    pc = draw_shells(axs[0], fe, ue, (0, 1), "viridis", 0, 1e3 * umax)
    axs[0].set_ylabel("y [m]")
    axs[0].set_title(f"{case['name']}: displacement magnitude [mm], max {umag.max():.1f} mm")
    fig.colorbar(pc, ax=axs[0], label="|U| [mm]")
    for ax, view, lab in ((axs[1], (0, 2), "z [m]"), (axs[2], (1, 2), "z [m]")):
        p0 = m.xyz[:, list(view)]
        p1 = (m.xyz + scale * U)[:, list(view)]
        ax.scatter(p0[:, 0], p0[:, 1], s=0.2, c="0.75", label="undeformed")
        ax.scatter(p1[:, 0], p1[:, 1], s=0.2, c=umag, cmap="viridis", vmin=0, vmax=1e3 * umax, label=f"deformed x{scale:.0f}")
        ax.set_aspect("equal")
        ax.set_xlabel("xyz"[view[0]] + " [m]")
        ax.set_ylabel(lab)
        ax.legend(loc="upper left", markerscale=20, fontsize=8)
    fig.savefig(os.path.join(out, "displacement.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def _case_sort_key(r):
    return (r["mach"], {"balance": 0, "roll": 1, "pitch_check": 2}.get(r["maneuver"], 3), -r["n_target"], r["case"])


def summary_plots(rows, out):
    rows = sorted(rows, key=_case_sort_key)
    x = np.arange(len(rows))
    groups = [k for k in rows[0] if k.startswith("FI ")]
    fig, ax = plt.subplots(figsize=(max(12, 0.3 * len(rows)), 6))
    ymax, fail_x, fail_y = 1.05, [], []
    for g in groups:
        ys = [r.get(g, 0) for r in rows]
        ymax = max(ymax, max(ys) * 1.08)
        ax.plot(x, ys, marker="o", ms=3, label=g[3:])
        for xi, yi in zip(x, ys):
            if yi >= 1.0:
                fail_x.append(xi)
                fail_y.append(yi)
    ax.axhspan(1.0, ymax, color="#d60000", alpha=0.08, zorder=0)
    ax.axhline(1.0, color="#d60000", lw=1.2, ls="--", label="failure (FI = 1.0)")
    if fail_x:
        ax.scatter(fail_x, fail_y, color="#d60000", s=28, zorder=5)
    ax.set_ylim(0.0, ymax)
    ax.set_xticks(x, [r["case"] for r in rows], rotation=90, fontsize=7)
    ax.set_ylabel("max failure index (ultimate load)")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(out, "failure_index_by_group.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def vn_plot(rows, low_fz, weight, rcfg, conds, out):
    rho0 = 1.225
    a0, a1 = rcfg["alpha_start"]
    amax = rcfg["alpha_max"]
    n_pos, n_neg = max(rcfg["load_factors"]), min(rcfg["load_factors"])
    slope = (low_fz[1] - low_fz[0]) / (a1 - a0)
    f_pos, f_neg = low_fz[0] + slope * (amax - a0), low_fz[0] + slope * (-amax - a0)
    vmax = math.sqrt(2 * max(c["q"] for c in conds) / rho0)
    v = np.linspace(0, vmax, 400)
    q = 0.5 * rho0 * v ** 2
    up, lo = np.minimum(n_pos, q * f_pos / weight), np.maximum(n_neg, q * f_neg / weight)

    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.fill_between(v, lo, up, color="0.93", lw=0)
    ax.plot(np.r_[v, v[::-1], v[:1]], np.r_[up, lo[::-1], up[:1]], color="0.25", lw=2,
            label=f"limit envelope ({n_pos:+g} / {n_neg:+g}, alpha {amax:g} deg stall line)")
    ax.axhline(1.0, color="0.6", lw=1, ls=":")
    ax.axhline(0.0, color="0.6", lw=0.8)

    eas = np.array([math.sqrt(2 * r["q_Pa"] / rho0) for r in rows])
    n = np.array([r["n_limit"] for r in rows])
    fi = np.array([r["max_FI"] for r in rows])
    fi_c = np.where(fi >= 1.0, np.maximum(fi, 1.001), fi)
    capped = np.array([r["alpha_capped"] for r in rows], bool)
    maneuver = np.array([r["maneuver"] for r in rows])
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_over("#d60000")
    kw = dict(cmap=cmap, vmin=-0.25, vmax=1.0, s=70, edgecolors="white", linewidths=1.5, zorder=3)
    specs = [
        ((maneuver == "balance") & ~capped, "o", "balance case"),
        ((maneuver == "balance") & capped, "s", "alpha-capped case (stall-limited)"),
        (maneuver == "roll", "^", "rolling maneuver"),
        (maneuver == "pitch_check", "D", "pitch check maneuver"),
    ]
    sc = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-0.25, 1.0), cmap=cmap)
    for mask, marker, label in specs:
        if mask.any():
            sc = ax.scatter(eas[mask], n[mask], c=fi_c[mask], marker=marker, **kw)
            ax.scatter([], [], c=[cmap(0.65)], marker=marker, s=70, edgecolors="white", linewidths=1.5, label=label)
    over = fi >= 1.0
    if over.any():
        ax.scatter(eas[over], n[over], s=170, facecolors="none", edgecolors="#d60000", linewidths=1.5, zorder=4,
                   label="max FI >= 1 (failure)")
    for side in (n >= 0, n < 0):
        by_mach = {}
        for i in np.where(side)[0]:
            mkey = rows[i]["mach"]
            if mkey not in by_mach or fi[i] > fi[by_mach[mkey]]:
                by_mach[mkey] = i
        prev, level = -1e9, 0
        for i in sorted(by_mach.values(), key=lambda idx: eas[idx]):
            level = (level + 1) % 3 if eas[i] - prev < 10 else 0
            prev = eas[i]
            sgn = 1 if n[i] >= 0 else -1
            mtag = "" if rows[i]["maneuver"] == "balance" else f" {rows[i]['maneuver']}"
            ax.annotate(f"M{rows[i]['mach']:g}{mtag}\nFI {fi[i]:.2f}", (eas[i], n[i]), xytext=(0, sgn * (10 + 24 * level)),
                        textcoords="offset points", ha="center", va="bottom" if sgn > 0 else "top", fontsize=7,
                        color="#b00000" if fi[i] >= 1.0 else "0.2",
                        arrowprops=dict(arrowstyle="-", color="0.65", lw=0.6) if level else None)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, extend="max")
    cb.set_label("max failure index at ultimate load (red >= 1.0 = failure)")
    cb.ax.set_ylim(0, 1.0)
    ax.set_xlim(0, vmax * 1.04)
    ax.set_ylim(min(n_neg, n.min()) - 2.6, max(n_pos, n.max()) + 2.6)
    ax.set_xlabel("equivalent airspeed [m/s]")
    ax.set_ylabel("limit load factor n")
    ax.set_title(f"V-n diagram, MTOW {rcfg['mtow']:g} kg ({'+'.join(rcfg['aero_geoms'])} VSPAERO lift; stall line from "
                 f"M{conds[0]['mach']:g} lift slope at +-{amax:g} deg)")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(os.path.join(out, "vn_diagram.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary(rows, fe, rcfg, out):
    rows = sorted(rows, key=_case_sort_key)
    keys = list(rows[0].keys())
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    lf_str = " / ".join(f"{n:+g}" for n in rcfg["load_factors"])
    tie_str = (f"{len(fe.ties)} nodes (surface gap median {1e3 * np.median(fe.tie_gap):.2f} mm, max {1e3 * fe.tie_gap.max():.2f} mm)"
               if len(fe.tie_gap) else "0 nodes")
    tip_cols = [k for k in keys if k.endswith(("_tip_dz_mm", "_tip_R_dz_mm", "_tip_L_dz_mm", "_tip_mm"))]
    hdr = ["case", "maneuver", "vspaero_mach", "alpha", "delta_deg", "alpha_capped", "n_limit", "vspaero_Fz_N",
           "applied_aero_Fz_N", "n_ult", "p_dot_rad_s2", "q_dot_rad_s2", *tip_cols, "max_U_mm", "max_FI",
           "max_FI_group", "max_FI_face", "max_FI_core", "max_FI_beam", "max_FI_raw", "reaction_max_N"]
    L = [f"Structural cases: {len(rows)}, limit load factors {lf_str}, FoS {rcfg['fos']}, MTOW {rcfg['mtow']} kg, "
         f"CG x {rcfg['cg_x']} m",
         f"Aero geoms: {', '.join(rcfg['aero_geoms'])} (S_ref {rcfg['s_ref']:.4g} m2, c_ref {rcfg['c_ref']:.4g} m, "
         f"b_ref {rcfg['b_ref']:.4g} m); alpha iterated until n_limit = Fz / W is within {balance.N_TOL} of target; "
         f"alpha capped at +-{rcfg['alpha_max']:g} deg.",
         f"Structure {fe.struct_mass:.3f} kg, non-structural {rcfg['mtow'] - fe.struct_mass:.3f} kg on {fe.primary_body} stations "
         + ", ".join(f"x{x:.2f}:{w:.2f}kg" for x, w in fe.station_mass),
         f"Ties: {tie_str}; {fe.n_sliver} sliver skin elements replaced by {len(fe.sliver_eq)} interpolation constraints; "
         "supports (3-2-1, inertia relief): "
         + ", ".join(f"node {n + 1} {tuple(round(float(v), 3) for v in fe.m.xyz[n])} dof {d}" for n, d in fe.supports),
         "Failure index: Tsai-Wu strength ratio inverse for plies, max(shear/S, tension/Xt, compression/Xc) for core, "
         "von Mises / allowable for isotropic shells, axial/allowable for beams; FI >= 1 fails at ultimate load (FoS included).",
         f"Shell elements with height < {SLIVER_RATIO} x laminate thickness ({int((fe.shell_keep & ~fe.good).sum())} elements, "
         "mostly web ends and rib/spar crossings) are excluded from FI; max_FI_raw includes them.", "",
         sm.format_table([[r[h] for h in hdr] for r in rows], hdr, sep=False), "", "Critical case per group"]
    for g in [k for k in keys if k.startswith("FI ")]:
        r = max(rows, key=lambda r: r[g])
        L.append(f"  {g[3:]:28s} FI {r[g]:8.4f}  ({r['case']})")
    worst = max(rows, key=lambda r: r["max_FI"])
    L.append(f"Overall worst: {worst['case']} FI {worst['max_FI']} in {worst['max_FI_group']} at {worst['max_FI_at']}")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description="Build structure + VSPAERO loads + CalculiX FEA from inputs/inputs.json")
    ap.add_argument("--inputs", default=sm.DEFAULT_INPUTS, help="Path to inputs JSON (default: inputs/inputs.json)")
    ap.add_argument("--vsp3", default=None, help="Optional structural vsp3 (otherwise auto-built from --inputs)")
    ap.add_argument("--cases", default="all", help="all | comma list of M<mach> or case names (M1.2_n+6_h11)")
    ap.add_argument("--fos", type=float, default=None, help="Override loads.fos from inputs.json")
    ap.add_argument("--mtow", type=float, default=None, help="Override aircraft.mtow_kg from inputs.json")
    ap.add_argument("--cg-x", type=float, default=None, help="Override aircraft.cg_x_m from inputs.json")
    ap.add_argument("--jobs", type=int, default=3, help="CalculiX runs in parallel")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 3) // 3), help="threads per CalculiX run")
    ap.add_argument("--plots", choices=("critical", "all", "none"), default="critical")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of structural vsp3")
    ap.add_argument("--rerun-aero", action="store_true")
    ap.add_argument("--rerun-fea", action="store_true")
    ap.add_argument("--remesh", action="store_true")
    ap.add_argument("--aero-only", action="store_true")
    args = ap.parse_args()

    cfg = bs.load_inputs(args.inputs)
    vsp3 = args.vsp3 if args.vsp3 is not None else sm.ensure_built(args.inputs, sm.DEFAULT_VSP3, force=args.rebuild, cfg=cfg)
    rcfg = load_run_config(cfg, vsp3, args)
    conds = flight_conditions(rcfg)
    cases = load_cases(conds, rcfg, args.cases)

    model = fe = iyy = None
    needs_iyy = any(c["maneuver"] == "pitch_check" and c["q_dot_target"] is not None for c in cases)
    if needs_iyy:
        model = sm.Model(vsp3, force_mesh=args.remesh)
        print(f"model: {len(model.xyz)} nodes, {len(model.shell_conn)} shells, {len(model.beam_conn)} beams", flush=True)
        fe = FEModel(model, rcfg["bodies"], rcfg["mtow"], rcfg["cg_x"])
        iyy = float(sm.inertia_tensor(fe.mass, model.xyz, fe.cg)[1, 1])

    aero = Aero(vsp3, rcfg, os.cpu_count() or 1, args.rerun_aero)
    trimmers = {"balance": balance.trim, "roll": roll.trim,
                "pitch_check": lambda a, c: pitch_check.trim(a, c, iyy=iyy)}
    for c in cases:
        p = trimmers[c["maneuver"]](aero, c)
        c.update(alpha=p["alpha"], delta_deg=p["delta_deg"], ctrl_key=p["ctrl_key"], capped=p["capped"],
                 vspaero_mach=p["mach_used"], aero_dir=p["dir"], n_limit=p["fz_unit_q"] * c["q"] / aero.weight)
        d_str = f", delta {c['delta_deg']:+g} deg" if c["maneuver"] != "balance" else ""
        print(f"trim {c['name']}: alpha {c['alpha']:g} deg{d_str}, n_limit {c['n_limit']:+.3f}"
              + (" (capped)" if c["capped"] else ""), flush=True)
    if args.aero_only:
        return
    low_fz = [aero.point(conds[0], a)["fz_unit_q"] for a in rcfg["alpha_start"]]

    if model is None:
        model = sm.Model(vsp3, force_mesh=args.remesh)
        print(f"model: {len(model.xyz)} nodes, {len(model.shell_conn)} shells, {len(model.beam_conn)} beams", flush=True)
        fe = FEModel(model, rcfg["bodies"], rcfg["mtow"], rcfg["cg_x"])
    fea_dir = os.path.join(sm.WORK, "fea")
    os.makedirs(fea_dir, exist_ok=True)
    fe.write_model(os.path.join(fea_dir, "model.inp"))
    print(f"FE model: {len(fe.ties)} tied nodes, structure {fe.struct_mass:.3f} kg, CG {np.round(fe.cg, 3)}", flush=True)
    groups = model.element_groups()
    strength_hash = hashlib.md5(json.dumps(rcfg["strength"], sort_keys=True).encode()).hexdigest()[:12]
    key = f"{model.defs['key']}|{FE_VERSION}|{rcfg['fos']}|{rcfg['mtow']}|{rcfg['cg_x']}|{strength_hash}"

    def job(c):
        with np.load(os.path.join(c["aero_dir"], "aero.npz")) as a:
            r = run_case(fe, c, a, rcfg, args.threads, args.rerun_fea, groups,
                         f"{key}|{c['alpha']}|{c['vspaero_mach']}|{c['ctrl_key']}")
        tip_s = f", wing tip dz {r['wing_tip_dz_mm']} mm" if "wing_tip_dz_mm" in r else ""
        print(f"FEA {c['name']}: max FI {r['max_FI']:.3f} ({r['max_FI_group']}){tip_s}, n_ult {r['n_ult']}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        rows = list(ex.map(job, cases))

    out = os.path.join(sm.RESULTS, "fea")
    os.makedirs(out, exist_ok=True)
    write_summary(rows, fe, rcfg, out)
    summary_plots(rows, out)
    vn_plot(rows, low_fz, aero.weight, rcfg, conds, out)
    if args.plots != "none":
        cases_out = os.path.join(out, "cases")
        if os.path.isdir(cases_out):
            shutil.rmtree(cases_out)
        if args.plots == "all":
            pick = rows
        else:
            pick = []
            for m in dict.fromkeys(r["maneuver"] for r in rows):
                mrows = sorted((r for r in rows if r["maneuver"] == m), key=lambda r: -r["max_FI"])
                crit = [r for r in mrows if r["max_FI"] >= 1.0]
                pick.extend(crit[:3] or mrows[:1])
        umax = max(x["max_U_mm"] for x in rows) / 1e3
        for r in pick:
            c = next(c for c in cases if c["name"] == r["case"])
            with np.load(os.path.join(fea_dir, "cases", c["name"], "result.npz")) as npz_data:
                data = dict(npz_data)
            case_dir = os.path.join(cases_out, c["name"])
            case_plots(fe, c, r, data, case_dir, umax)
            write_vtu(fe, groups, data, os.path.join(case_dir, f"{c['name']}.vtu"))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
