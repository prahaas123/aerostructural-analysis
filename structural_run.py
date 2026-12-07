import argparse
import csv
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

import structure_model as sm

REPO = os.path.dirname(sm.HERE)
CFD_CSV = os.path.join(REPO, "0-results", "3-detail-design", "results.csv")
CCX = os.environ.get("CCX", r"C:\Users\kprah\calculix\Library\bin\ccx.exe")
CCX_PATH = [os.path.join(os.path.dirname(os.path.dirname(CCX)), "mingw-w64", "bin"), os.path.dirname(CCX)]

N_POS = 6.0
N_NEG = -3.0
FOS = 1.5
MTOW = 20.0
ALPHA_START = (0.0, 2.0)
ALPHA_MAX = 12.0
N_TOL = 0.01
MAX_TRIM_ITER = 8
CG_X = 0.755
S_REF, C_REF, B_REF = 0.494, 0.503, 1.107
WING_GEOM, FUSE_GEOM, FIN_GEOM = "Wing", "Fuselage", "VTail"
AERO_GEOMS = ("Wing",)
MACH_NUDGES = (0.0, 0.03, -0.03, 0.06, -0.06, 0.1, -0.1)
MAP_NEIGHBOURS = 6
TIE_BAND = 0.005
TIE_TOL = 0.025
MIN_SHELL_AREA = 1e-9
SLIVER_RATIO = 0.5
FE_VERSION = 1
PLANAR_TOL = 1e-4
G0 = 9.80665

STRENGTH = {
    "CF_Woven": dict(kind="ply", Xt=600e6, Xc=570e6, Yt=600e6, Yc=570e6, S=90e6),
    "CF_UD": dict(kind="ply", Xt=2000e6, Xc=1200e6, Yt=50e6, Yc=200e6, S=80e6),
    "Foam_PMI_71": dict(kind="core", Xt=2.2e6, Xc=1.5e6, S=1.3e6),
    "CF_Pultruded": dict(kind="iso", Xt=1500e6, Xc=1000e6),
    "CF_Woven_Beam": dict(kind="iso", Xt=600e6, Xc=570e6),
}


def isa(h):
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        p = 101325.0 * (T / 288.15) ** 5.255877
    else:
        T = 216.65
        p = 22632.06 * math.exp(-G0 * (h - 11000.0) / (287.05287 * T))
    return T, p, p / (287.05287 * T)


def flight_conditions():
    conds = {}
    for r in csv.DictReader(open(CFD_CSV)):
        M, h = float(r["Mach"]), float(r["Altitude [m]"])
        if (M, h) in conds:
            continue
        T, p, rho = isa(h)
        mu = 1.458e-6 * T ** 1.5 / (T + 110.4)
        conds[(M, h)] = dict(mach=M, alt=h, T=T, p=p, rho=rho, q=0.7 * p * M * M,
                             re=rho * M * math.sqrt(1.4 * 287.05287 * T) * C_REF / mu)
    return sorted(conds.values(), key=lambda c: (c["mach"], c["alt"]))


def load_cases(selection):
    cases = [dict(c, name=f"M{c['mach']:g}_n{n:+g}_h{c['alt'] / 1000:g}", n_target=n)
             for c in flight_conditions() for n in (N_POS, N_NEG)]
    if selection == "all":
        return cases
    keys = selection.split(",")
    out = [c for c in cases if c["name"] in keys or f"M{c['mach']:g}" in keys]
    if not out:
        raise SystemExit(f"no case matches {selection}; names look like {cases[0]['name']}")
    return out


def set_input(analysis, name, value):
    v = sm.vsp()
    t = v.GetAnalysisInputType(analysis, name)
    if t == v.INT_DATA:
        v.SetIntAnalysisInput(analysis, name, [int(value)])
    elif t == v.DOUBLE_DATA:
        v.SetDoubleAnalysisInput(analysis, name, [float(value)])
    elif t == v.STRING_DATA:
        v.SetStringAnalysisInput(analysis, name, [str(value)])
    else:
        raise KeyError(name)


def read_fem2d(path):
    L = open(path).read().splitlines()
    nn = int(L[0].split(":")[1])
    nt = int(L[1].split(":")[1])
    X = np.array([l.split() for l in L[4:4 + nn]], float)
    i0 = next(i for i, l in enumerate(L) if l.startswith("Node1")) + 1
    T = np.array([l.split() for l in L[i0:i0 + nt]], float)
    j0 = next(i for i, l in enumerate(L) if l.startswith("Tri, DeltaCp")) + 1
    D = np.array([l.split()[1] for l in L[j0:j0 + nt]], float)
    keep = T[:, 3] != 0
    tri = T[keep, :3].astype(int) - 1
    return dict(centroid=X[tri].mean(axis=1), area=T[keep, 5], normal=T[keep, 6:9], dcp=D[keep])


def read_polar_cl(path):
    L = [l.split() for l in open(path).read().splitlines() if l.strip()]
    for i, l in enumerate(L):
        if "CLtot" in l:
            return float(L[i + 1][l.index("CLtot")])
    return float("nan")


class Aero:
    def __init__(self, vsp3, threads, rerun, cg_x, mtow):
        self.vsp3, self.threads, self.rerun, self.cg_x = vsp3, threads, rerun, cg_x
        self.weight = mtow * G0
        self.v = None
        self.done = set()
        self.mach_used = {}

    def point(self, c, alpha):
        name = f"M{c['mach']:g}_a{alpha:g}_h{c['alt'] / 1000:g}"
        d = os.path.join(sm.WORK, "vspaero", name)
        info = os.path.join(d, "aero.json")
        cached = os.path.isfile(info) and os.path.isfile(os.path.join(d, "aero.npz"))
        if cached and (not self.rerun or name in self.done):
            res = json.load(open(info))
        else:
            res = self._run(c, alpha, name, d)
            self.done.add(name)
        self.mach_used.setdefault((c["mach"], c["alt"]), res["mach_used"])
        return dict(res, alpha=alpha, dir=d)

    def _run(self, c, alpha, name, d):
        if self.v is None:
            self.v = sm.vsp()
            self.v.ClearVSPModel()
            self.v.ReadVSPFile(self.vsp3)
            for g in self.v.FindGeoms():
                self.v.SetSetFlag(g, 3, self.v.GetGeomName(g) in AERO_GEOMS)
        v = self.v
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        t0 = time.time()
        machs = [round(c["mach"] + n, 4) for n in MACH_NUDGES]
        pref = self.mach_used.get((c["mach"], c["alt"]))
        if pref in machs:
            machs.remove(pref)
            machs.insert(0, pref)
        for mach in machs:
            if abs(mach - 1.0) < 0.05:
                continue
            v.SetVSP3FileName(os.path.join(d, "aero.vsp3"))
            v.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
            set_input("VSPAEROComputeGeometry", "GeomSet", -1)
            set_input("VSPAEROComputeGeometry", "ThinGeomSet", 3)
            v.ExecAnalysis("VSPAEROComputeGeometry")
            a = "VSPAEROSweep"
            v.SetAnalysisInputDefaults(a)
            for k, val in dict(GeomSet=-1, ThinGeomSet=3, RefFlag=0, Sref=S_REF, cref=C_REF, bref=B_REF, Xcg=self.cg_x,
                               MachStart=mach, MachNpts=1, Machref=mach, AlphaStart=alpha, AlphaNpts=1,
                               BetaStart=0.0, BetaNpts=1, ReCref=c["re"], NCPU=self.threads,
                               WakeNumIter=1 if mach > 1 else 3, FixedWakeFlag=1 if mach > 1 else 0,
                               RedirectFile=os.path.join(d, "vspaero.log"), **{"2DFEMFlag": 1}).items():
                set_input(a, k, val)
            v.ExecAnalysis(a)
            try:
                aero = read_fem2d(os.path.join(d, "aero.fem2d"))
            except (OSError, ValueError, StopIteration):
                aero = None
            if aero is not None and np.all(np.isfinite(aero["dcp"])):
                break
            print(f"  VSPAERO failed at Mach {mach} for {name}, nudging Mach", flush=True)
        else:
            raise SystemExit(f"VSPAERO failed for {name} at every Mach nudge")
        f = -(aero["dcp"] * aero["area"])[:, None] * aero["normal"]
        np.savez(os.path.join(d, "aero.npz"), centroid=aero["centroid"], f=f, dcp=aero["dcp"])
        res = dict(mach_used=mach, cl_polar=read_polar_cl(os.path.join(d, "aero.polar")),
                   fz_unit_q=float(f[:, 2].sum()), seconds=round(time.time() - t0, 1))
        json.dump(res, open(os.path.join(d, "aero.json"), "w"), indent=1)
        print(f"VSPAERO {name}: Mach {mach}, Fz {res['fz_unit_q'] * c['q']:9.1f} N, "
              f"n {res['fz_unit_q'] * c['q'] / self.weight:+.3f}, {res['seconds']} s", flush=True)
        return res

    def trim(self, c):
        target = c["n_target"] * self.weight / c["q"]
        pts = [self.point(c, a) for a in ALPHA_START]
        for _ in range(MAX_TRIM_ITER):
            p1, p2 = pts[-2], pts[-1]
            if p2["fz_unit_q"] == p1["fz_unit_q"]:
                break
            a = p2["alpha"] + (target - p2["fz_unit_q"]) * (p2["alpha"] - p1["alpha"]) / (p2["fz_unit_q"] - p1["fz_unit_q"])
            a = round(float(np.clip(a, -ALPHA_MAX, ALPHA_MAX)), 3)
            p = self.point(c, a)
            ok = abs(p["fz_unit_q"] - target) * c["q"] / self.weight <= N_TOL
            if not ok and abs(a) == ALPHA_MAX and (target - p["fz_unit_q"]) * np.sign(target) > 0:
                return dict(p, capped=True)
            if ok or a == p2["alpha"]:
                return dict(p, capped=False)
            pts.append(p)
        raise SystemExit(f"{c['name']}: no alpha found for n {c['n_target']:+g}")


class FEModel:
    def __init__(self, model, mtow, cg_x):
        self.m = model
        self.mtow = mtow
        struct_geom = {s["name"]: s["geom"] for s in model.defs["structures"]}
        self.wing = next((s for s, g in struct_geom.items() if g == WING_GEOM), None)
        self.fuse = next((s for s, g in struct_geom.items() if g == FUSE_GEOM), None)
        self.fin = next((s for s, g in struct_geom.items() if g == FIN_GEOM), None)
        if self.wing is None or self.fuse is None:
            raise SystemExit("need FEA structures on the Wing and Fuselage geoms")
        self.shell_keep = model.shell_area > MIN_SHELL_AREA
        self._slivers()
        self.used = np.zeros(len(model.xyz), bool)
        self.used[model.shell_conn[self.shell_keep].ravel()] = True
        if len(model.beam_conn):
            self.used[model.beam_conn.ravel()] = True
        self.skin = {s: np.array([n for n in model.nodes_of(s, "Skin") if self.used[n]]) for s in struct_geom}
        self.good = self.shell_keep & self._quality()
        self._ties()
        self._masses(cg_x)
        self._supports()

    def _quality(self):
        m = self.m
        p = m.xyz[m.shell_conn[:, :3]]
        edge = np.max([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
        t = np.array([m.thickness(q) for q in m.shell_prop])
        return 2 * m.shell_area / np.maximum(edge, 1e-12) >= SLIVER_RATIO * t

    def _planar(self, key):
        m = self.m
        k = np.where((m.shell_struct == key[0]) & (m.shell_part == key[1]) & self.shell_keep)[0]
        pts = m.xyz[np.unique(m.shell_conn[k])]
        u, sv, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
        return k, (vt[-1] if sv[-1] / np.sqrt(len(pts)) < PLANAR_TOL else None)

    def _slivers(self):
        m = self.m
        c = m.shell_conn
        good = self._quality()
        self.planes = {}
        bad = []
        for key in dict.fromkeys(zip(m.shell_struct, m.shell_part)):
            k, n0 = self._planar(key)
            self.planes[key] = n0
            if n0 is None:
                bad += list(k[~good[k]])
        self.shell_keep[bad] = False
        edges = {}
        for e in np.where(self.shell_keep)[0]:
            for i in range(3):
                edges.setdefault(frozenset((c[e, i], c[e, (i + 1) % 3])), []).append(e)
        dep = set()
        self.sliver_eq = []
        for e in bad:
            p = m.xyz[c[e, :3]]
            i = int(np.argmax([np.linalg.norm(p[(j + 1) % 3] - p[j]) for j in range(3)]))
            A, B, P = c[e, i], c[e, (i + 1) % 3], c[e, (i + 2) % 3]
            M = c[e, 3 + i]
            if not edges.get(frozenset((A, B))):
                continue
            ab = m.xyz[B] - m.xyz[A]
            for d in (P, c[e, 3 + (i + 1) % 3], c[e, 3 + (i + 2) % 3]):
                if d in dep or d in (A, B, M):
                    continue
                sa = float(np.clip((m.xyz[d] - m.xyz[A]).dot(ab) / ab.dot(ab), 0, 1))
                self.sliver_eq.append((d, ((A, (1 - sa) * (1 - 2 * sa)), (M, 4 * sa * (1 - sa)), (B, sa * (2 * sa - 1)))))
                dep.add(d)
        self.n_sliver = len(bad)

    def _ties(self):
        m = self.m
        fe = np.where((m.shell_struct == self.fuse) & self.shell_keep)[0]
        tree = cKDTree(m.shell_centroid[fe])
        wing_nodes = np.array([n for n in m.nodes_of(self.wing) if self.used[n]])
        y_side = np.abs(m.xyz[self.skin[self.wing], 1]).min()
        cand = [wing_nodes[np.abs(np.abs(m.xyz[wing_nodes, 1]) - y_side) <= TIE_BAND]]
        if self.fin is not None:
            fin_nodes = np.array([n for n in m.nodes_of(self.fin) if self.used[n]])
            z_root = m.xyz[self.skin[self.fin], 2].min()
            cand.append(fin_nodes[m.xyz[fin_nodes, 2] <= z_root + TIE_BAND])
        self.ties = []
        gaps = []
        for c in cand:
            _, near = tree.query(m.xyz[c], k=12)
            for n, ks in zip(c, near):
                best = None
                for e in fe[ks]:
                    d, L = project_tri(m.xyz[n], m.xyz[m.shell_conn[e, :3]])
                    if best is None or d < best[0]:
                        best = (d, e, L)
                d, e, L = best
                if d > TIE_TOL:
                    continue
                N = np.array([L[0] * (2 * L[0] - 1), L[1] * (2 * L[1] - 1), L[2] * (2 * L[2] - 1),
                              4 * L[0] * L[1], 4 * L[1] * L[2], 4 * L[2] * L[0]])
                self.ties.append((n, tuple(zip(m.shell_conn[e], N))))
                gaps.append(d)
        self.tie_gap = np.array(gaps)
        self.y_side = y_side

    def _masses(self, cg_x):
        m = self.m
        nm = m.nodal_mass() * self.used
        ms = nm.sum()
        xs = (nm * m.xyz[:, 0]).sum() / ms
        mns = self.mtow - ms
        if mns <= 0:
            raise SystemExit(f"structure {ms:.2f} kg is heavier than MTOW {self.mtow} kg")
        x_ns = (self.mtow * cg_x - ms * xs) / mns
        skin = set(self.skin[self.fuse])
        stations = []
        for part in dict.fromkeys(np.r_[m.shell_part[m.shell_struct == self.fuse], m.beam_part[m.beam_struct == self.fuse]]):
            if part.startswith(("Bulkhead", "Frame")):
                nodes = np.array([n for n in m.nodes_of(self.fuse, part, beams=True) if n in skin])
                if len(nodes):
                    stations.append((m.xyz[nodes, 0].mean(), nodes))
        if not stations:
            stations = [(m.xyz[n, 0], np.array([n])) for n in self.skin[self.fuse]]
        xst = np.array([s[0] for s in stations])
        w = np.full(len(xst), mns / len(xst))
        dx = xst - xst.mean()
        if np.any(dx != 0):
            w = w * (1.0 + len(xst) * (x_ns - xst.mean()) * dx / (dx ** 2).sum())
        if np.any(w < 0):
            if not xst.min() <= x_ns <= xst.max():
                raise SystemExit(f"non-structural CG x {x_ns:.3f} m lies outside the fuselage stations")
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
        skin = np.array([n for n in self.skin[self.fuse] if n not in dep])
        x0, x1 = self.cg[0] - 0.3, self.cg[0] + 0.25

        def near(x):
            s = skin[np.abs(m.xyz[skin, 0] - x) < 0.03]
            return s if len(s) else skin[np.argsort(np.abs(m.xyz[skin, 0] - x))[:20]]
        a = near(x0)
        b = near(x1)
        self.supports = [(int(a[np.argmin(m.xyz[a, 2])]), (1, 2, 3)), (int(b[np.argmin(m.xyz[b, 2])]), (2, 3)),
                         (int(a[np.argmax(m.xyz[a, 1])]), (3,))]

    def map_aero(self, aero_f, centroids):
        m = self.m
        F = np.zeros((len(m.xyz), 3))
        wn = self.skin[self.wing]
        fn = self.skin[self.fuse]
        out = np.abs(centroids[:, 1]) >= self.y_side
        for sel, nodes in ((out, wn), (~out, fn)):
            if not sel.any():
                continue
            tree = cKDTree(m.xyz[nodes, :2])
            d, k = tree.query(centroids[sel, :2], k=MAP_NEIGHBOURS)
            w = 1.0 / np.maximum(d, 1e-4)
            w /= w.sum(axis=1, keepdims=True)
            for j in range(MAP_NEIGHBOURS):
                np.add.at(F, nodes[k[:, j]], aero_f[sel] * w[:, j:j + 1])
        return F

    def inertia(self, F):
        r = self.m.xyz - self.cg
        m = self.mass
        M = m.sum()
        I = np.eye(3) * np.sum(m * (r ** 2).sum(axis=1)) - (m[:, None] * r).T @ r
        Ft = F.sum(axis=0)
        Mt = np.cross(r, F).sum(axis=0)
        a = Ft / M
        alpha = np.linalg.solve(I, Mt)
        Fi = -m[:, None] * (a + np.cross(alpha, r))
        return Fi, dict(n_z=float(a[2] / G0), alpha=alpha.tolist(), M_aero=Mt.tolist())

    def write_model(self, path):
        m = self.m
        mats = m.materials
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

        used_mats, beam_mats = set(), set()
        for p in set(m.shell_prop[shells]):
            used_mats |= {l[0] for l in m.properties[p]["layers"]}
        for p in set(m.beam_prop):
            beam_mats.add(m.properties[p]["material"])
        for name in sorted(used_mats):
            L += self._material(name, mats[name], iso=False)
        for name in sorted(beam_mats):
            L += self._material(name + "_BEAM", mats[name], iso=True)

        n = m.shell_normal.copy()
        idx = np.argmax(np.abs(n), axis=1)
        n *= np.sign(n[np.arange(len(n)), idx])[:, None]
        key = np.round(n * 8).astype(int)
        _, binid = np.unique(key, axis=0, return_inverse=True)
        binid = binid.ravel()
        orient = {}
        groups = {}
        for e in shells:
            groups.setdefault((m.shell_prop[e], binid[e]), []).append(self.shell_eid[e])
        for (prop, b), eids in sorted(groups.items()):
            if b not in orient:
                nb_ = n[binid == b].mean(axis=0)
                nb_ /= np.linalg.norm(nb_)
                g = np.eye(3)[0] if abs(nb_[0]) < 0.7 else (np.eye(3)[1] if abs(nb_[1]) < 0.7 else np.eye(3)[2])
                a = g - g.dot(nb_) * nb_
                a /= np.linalg.norm(a)
                orient[b] = (a, np.cross(nb_, a), set())
            name = f"G_{re.sub(r'[^A-Za-z0-9]', '', prop)}_{b}"
            L.append(f"*ELSET, ELSET={name}")
            L += [",".join(map(str, eids[i:i + 12])) for i in range(0, len(eids), 12)]
            sec = [f"*SHELL SECTION, ELSET={name}, COMPOSITE, OFFSET=0"]
            for mat, t, th in m.properties[prop]["layers"]:
                oname = f"OR{b}_{int(round(th * 100))}".replace("-", "m")
                orient[b][2].add((oname, th))
                sec.append(f"{t:.9g},,{mat},{oname}")
            L += sec
        for b, (a, bb, names) in orient.items():
            for oname, th in sorted(names):
                L.append(f"*ORIENTATION, NAME={oname}, SYSTEM=RECTANGULAR")
                L.append(",".join(f"{v:.9g}" for v in (*a, *bb)))
                if th != 0:
                    L.append(f"3,{th:.9g}")

        if nb:
            fs = self.skin[self.fuse]
            fx = m.xyz[fs, 0]
            o = np.argsort(fx)
            bgroups = {}
            for e in range(nb):
                t = m.beam_dir[e]
                c = m.beam_centroid[e]
                k = o[np.searchsorted(fx[o], c[0] - 0.02):np.searchsorted(fx[o], c[0] + 0.02)]
                r = c - (m.xyz[fs[k]].mean(axis=0) if len(k) else c - np.array([0, 0, 1.0]))
                r[0] = 0.0
                if np.linalg.norm(r - r.dot(t) * t) < 1e-6:
                    r = np.eye(3)[np.argmin(np.abs(t))]
                n1 = r - r.dot(t) * t
                n1 /= np.linalg.norm(n1)
                key = (m.beam_prop[e], *np.round(n1 * 6).astype(int))
                bgroups.setdefault(key, []).append((self.beam_eid[e], n1))
            for i, (key, items) in enumerate(sorted(bgroups.items())):
                p = m.properties[key[0]]
                n1 = np.mean([n for _, n in items], axis=0)
                name = f"B_{re.sub(r'[^A-Za-z0-9]', '', key[0])}_{i}"
                eids = [e for e, _ in items]
                L.append(f"*ELSET, ELSET={name}")
                L += [",".join(map(str, eids[j:j + 12])) for j in range(0, len(eids), 12)]
                L.append(f"*BEAM SECTION, ELSET={name}, MATERIAL={p['material']}_BEAM, SECTION={p['section']}")
                d = p["dims"]
                L.append({"RECT": f"{d[0]:.9g},{d[1]:.9g}", "CIRC": f"{d[0]:.9g}", "PIPE": f"{d[0]:.9g},{d[1]:.9g}",
                          "BOX": ",".join(f"{v:.9g}" for v in d[:6])}[p["section"]])
                L.append(",".join(f"{v:.9g}" for v in n1 / np.linalg.norm(n1)))

        L.append("*NORMAL")
        for e, n, v in self._normals():
            L.append(f"{self.shell_eid[e]},{n + 1},{v[0]:.9g},{v[1]:.9g},{v[2]:.9g}")
        tied = {s for s, _ in self.ties}
        eqs = self.ties + [q for q in self.sliver_eq if q[0] not in tied]
        if eqs:
            L.append("*EQUATION")
            for d, terms in eqs:
                terms = [(n, w) for n, w in terms if abs(w) > 1e-12]
                for dof in (1, 2, 3):
                    L.append(str(1 + len(terms)))
                    t = [f"{d + 1},{dof},1."] + [f"{n + 1},{dof},{-w:.12g}" for n, w in terms]
                    L += [",".join(t[i:i + 4]) for i in range(0, len(t), 4)]
        L.append("*NSET, NSET=NSUP")
        L.append(",".join(str(n + 1) for n, _ in self.supports))
        L.append("*BOUNDARY")
        for n, dofs in self.supports:
            L += [f"{n + 1},{d},{d}" for d in dofs]
        open(path, "w").write("\n".join(L) + "\n")

    def _normals(self):
        m = self.m
        out = []
        for key, n0 in self.planes.items():
            if n0 is None:
                continue
            k = np.where((m.shell_struct == key[0]) & (m.shell_part == key[1]) & self.shell_keep)[0]
            for e in k:
                v = n0 if m.shell_normal[e].dot(n0) >= 0 else -n0
                out += [(e, n, v) for n in m.shell_conn[e]]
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
        L += ["*DENSITY", f"{d['rho']:.9g}"]
        return L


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
    L += ["*EL PRINT, ELSET=BEAMS", "S"] if beams else []
    L.append("*END STEP")
    open(path, "w").write("\n".join(L) + "\n")


def run_ccx(d, name, threads):
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(CCX_PATH + [env.get("PATH", "")])
    env["OMP_NUM_THREADS"] = str(threads)
    env["CCX_NPROC_EQUATION_SOLVER"] = str(threads)
    with open(os.path.join(d, "ccx.log"), "w") as log:
        r = subprocess.run([CCX, "-i", name], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT)
    txt = open(os.path.join(d, "ccx.log")).read()
    if r.returncode != 0 or "Job finished" not in txt:
        err = [l for l in txt.splitlines() if "ERROR" in l.upper()][:5]
        raise RuntimeError(f"ccx failed in {d}: " + " | ".join(err))


def read_frd_disp(path, n):
    U = np.zeros((n, 3))
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(" -4  DISP"))
    for l in lines[i + 1:]:
        if l.startswith(" -3"):
            break
        if l.startswith(" -1") and int(l[3:13]) <= n:
            U[int(l[3:13]) - 1] = [float(l[13 + 12 * j:25 + 12 * j]) for j in range(3)]
    return U


def read_dat(path):
    blocks, cur, rf = {}, None, {}
    for l in open(path):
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
            cur.append(a[:8])
        elif cur is None and len(a) == 4 and a[0].isdigit():
            rf[int(a[0])] = [float(v) for v in a[1:]]
    return {k: np.array(v, float) for k, v in blocks.items()}, rf


def tsai_wu(s1, s2, s12, a):
    F1 = 1 / a["Xt"] - 1 / a["Xc"]
    F2 = 1 / a["Yt"] - 1 / a["Yc"]
    F11 = 1 / (a["Xt"] * a["Xc"])
    F22 = 1 / (a["Yt"] * a["Yc"])
    F66 = 1 / a["S"] ** 2
    F12 = -0.5 * math.sqrt(F11 * F22)
    A = F11 * s1 ** 2 + F22 * s2 ** 2 + F66 * s12 ** 2 + 2 * F12 * s1 * s2
    B = F1 * s1 + F2 * s2
    R = np.where(A > 1e-30, (-B + np.sqrt(B ** 2 + 4 * A)) / (2 * np.maximum(A, 1e-30)), np.inf)
    return np.where(np.isfinite(R), 1.0 / R, np.maximum(B, 0.0))


def failure(fe, S):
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
        props = sorted(set(m.shell_prop))
        nl = max(len(m.properties[p]["layers"]) for p in props)
        table = np.array([[l[0] for l in m.properties[p]["layers"]] + [""] * (nl - len(m.properties[p]["layers"]))
                          for p in props], dtype=object)
        pidx = np.searchsorted(props, m.shell_prop)
        lay_mat = table[pidx[e], np.minimum(layer, nl - 1)].astype(str)
        val = np.zeros(len(s))
        is_face = np.zeros(len(s), bool)
        for name in set(lay_mat):
            a = STRENGTH.get(name)
            k = lay_mat == name
            if a is None:
                continue
            s1, s2, s3, s12, s13, s23 = (s[k, 2 + i] for i in range(6))
            if a["kind"] == "ply":
                val[k] = tsai_wu(s1, s2, s12, a)
                is_face[k] = True
            elif a["kind"] == "core":
                val[k] = np.maximum.reduce([np.hypot(s13, s23) / a["S"], np.maximum(np.maximum(s1, s2), 0) / a["Xt"],
                                            np.maximum(-np.minimum(s1, s2), 0) / a["Xc"]])
            else:
                vm = np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2) + 3 * (s12 ** 2 + s13 ** 2 + s23 ** 2))
                val[k] = vm / a["Xc"]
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
        lim_t = np.array([STRENGTH.get(m.properties[p]["material"], {}).get("Xt", np.inf) for p in m.beam_prop])[e]
        lim_c = np.array([STRENGTH.get(m.properties[p]["material"], {}).get("Xc", np.inf) for p in m.beam_prop])[e]
        np.maximum.at(fib, e, np.where(ax >= 0, ax / lim_t, -ax / lim_c))
    return fi, fi_face, fi_core, fib


def element_groups(m):
    gs = np.array([sm.part_group(s, p) for s, p in zip(m.shell_struct, m.shell_part)])
    gb = np.array([sm.part_group(s, p) for s, p in zip(m.beam_struct, m.beam_part)])
    return gs, gb


def run_case(fe, case, aero, fos, threads, rerun, groups, key):
    d = os.path.join(sm.WORK, "fea", "cases", case["name"])
    res_file = os.path.join(d, "result.json")
    npz = os.path.join(d, "result.npz")
    m = fe.m
    q = case["q"]
    if not rerun and os.path.isfile(npz):
        r = np.load(npz)
        meta = json.loads(str(r["meta"]))
        if meta.get("key") == key:
            return evaluate(fe, case, groups, r, meta, res_file)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    f = aero["f"] * q
    fz = float(f[:, 2].sum())
    Fa = fe.map_aero(f * fos, aero["centroid"])
    Fi, inert = fe.inertia(Fa)
    F = Fa + Fi
    write_case(os.path.join(d, "case.inp"), F, len(m.beam_conn) > 0)
    t0 = time.time()
    run_ccx(d, "case", threads)
    U = read_frd_disp(os.path.join(d, "case.frd"), len(m.xyz))
    S, rf = read_dat(os.path.join(d, "case.dat"))
    fi, fi_face, fi_core, fib = failure(fe, S)
    os.remove(os.path.join(d, "case.dat"))
    for junk in ("spooles.out", "case.cvg", "case.sta", "case.12d", "case.frd"):
        p = os.path.join(d, junk)
        if os.path.exists(p):
            os.remove(p)
    meta = dict(key=key, fz=fz, fos=fos, n_z=inert["n_z"], ccx_seconds=round(time.time() - t0, 1),
                reaction_max=max((abs(v) for r in rf.values() for v in r), default=0.0))
    np.savez_compressed(npz, U=U, F=F, Fa=Fa, fi=fi, fi_face=fi_face, fi_core=fi_core, fib=fib,
                        meta=json.dumps(meta))
    return evaluate(fe, case, groups, np.load(npz), meta, res_file)


def evaluate(fe, case, groups, r, meta, res_file):
    m = fe.m
    U, Fa, fi, fi_face, fi_core, fib = (r[k] for k in ("U", "Fa", "fi", "fi_face", "fi_core", "fib"))
    gs, gb = groups
    wn = fe.skin[fe.wing]
    tip = wn[np.abs(m.xyz[wn, 1]) > 0.95 * np.abs(m.xyz[wn, 1]).max()]
    res = dict(case=case["name"], mach=case["mach"], alt_km=case["alt"] / 1000, q_Pa=round(case["q"], 1),
               vspaero_mach=case["vspaero_mach"], alpha=case["alpha"], alpha_capped=case["capped"],
               n_target=case["n_target"], n_limit=round(case["n_limit"], 3), vspaero_Fz_N=round(meta["fz"], 2),
               fos=meta["fos"], applied_aero_Fz_N=round(float(Fa[:, 2].sum()), 2), n_ult=round(meta["n_z"], 3),
               wing_tip_dz_mm=round(1e3 * float(U[tip, 2].mean()), 2),
               max_U_mm=round(1e3 * float(np.linalg.norm(U, axis=1).max()), 2),
               reaction_max_N=round(meta["reaction_max"], 3), ccx_seconds=meta["ccx_seconds"])
    if fe.fin is not None:
        fn = fe.skin[fe.fin]
        ft = fn[m.xyz[fn, 2] > m.xyz[fn, 2].max() - 0.01]
        res["fin_tip_mm"] = round(1e3 * float(np.linalg.norm(U[ft], axis=1).max()), 2)
    best = (-1.0, None)
    for g in dict.fromkeys(np.r_[gs, gb]):
        ks = (gs == g) & fe.good
        kb = gb == g
        v = max(fi[ks].max() if ks.any() else 0.0, fib[kb].max() if kb.any() else 0.0)
        res[f"FI {g}"] = round(float(v), 4)
        if v > best[0]:
            best = (v, g)
    res["max_FI"] = round(float(best[0]), 4)
    res["max_FI_group"] = best[1]
    allfi = np.r_[np.where(fe.good, fi, 0), fib]
    k = int(np.argmax(allfi))
    loc = m.shell_centroid[k] if k < len(fi) else m.beam_centroid[k - len(fi)]
    res["max_FI_at"] = [round(float(v), 3) for v in loc]
    res["max_FI_face"] = round(float(fi_face[fe.good].max()), 4)
    res["max_FI_core"] = round(float(fi_core[fe.good].max()), 4)
    res["max_FI_beam"] = round(float(fib.max()) if len(fib) else 0.0, 4)
    res["max_FI_raw"] = round(float(fi[fe.shell_keep].max()), 4)
    json.dump(res, open(res_file, "w"), indent=1)
    return res


def write_vtu(fe, case, r, path):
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
    for e in range(len(m.beam_conn)):
        c = m.beam_conn[e]
        g.InsertNextCell(vtk.VTK_QUADRATIC_EDGE, 3, [int(c[0]), int(c[2]), int(c[1])])
    gs, gb = element_groups(m)
    names = list(dict.fromkeys(np.r_[gs, gb]))
    cell = dict(FI=np.r_[r["fi"][shells], r["fib"]], FI_face=np.r_[r["fi_face"][shells], r["fib"]],
                FI_core=np.r_[r["fi_core"][shells], np.zeros(len(r["fib"]))],
                group=np.r_[[names.index(x) for x in gs[shells]], [names.index(x) for x in gb]].astype(float),
                thickness=np.r_[[m.thickness(p) for p in m.shell_prop[shells]], np.zeros(len(r["fib"]))],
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
    open(path.replace(".vtu", "_groups.txt"), "w").write("\n".join(f"{i} {n}" for i, n in enumerate(names)) + "\n")


def draw_shells(ax, fe, values, view, cmap, vmin, vmax, deform=None):
    m = fe.m
    xyz = m.xyz if deform is None else m.xyz + deform
    shells = np.where(fe.shell_keep)[0]
    pts = xyz[m.shell_conn[shells, :3]][:, :, list(view)]
    d1, d2 = pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]
    proj = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    edge = proj < 0.2 * m.shell_area[shells]
    cm = plt.get_cmap(cmap).copy()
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
    vmax = max(1.0, float(res["max_FI"]))
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw=dict(height_ratios=[2.2, 1]))
    for ax, view, lab in ((axs[0], (0, 1), "y [m]"), (axs[1], (0, 2), "z [m]")):
        pc = draw_shells(ax, fe, np.where(fe.good, r["fi"], np.nan), view, "turbo", 0, vmax)
        if len(m.beam_conn):
            order = np.argsort(r["fib"])
            seg = m.xyz[m.beam_conn[order][:, [0, 2]]][:, :, list(view)]
            lc = LineCollection(seg, array=r["fib"][order], cmap="turbo", linewidths=1.5)
            lc.set_clim(0, vmax)
            ax.add_collection(lc)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.2)
    axs[1].set_xlabel("x [m]")
    fig.colorbar(pc, ax=axs, label="failure index (max over layers, ultimate load; grey = element too small to assess)", shrink=0.8)
    axs[0].set_title(f"{case['name']}: max FI {res['max_FI']:.3f} ({res['max_FI_group']}), "
                     f"n_ult {res['n_ult']:.2f}, wing tip dz {res['wing_tip_dz_mm']:.1f} mm")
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


def summary_plots(rows, out):
    rows = sorted(rows, key=lambda r: (r["mach"], -r["n_target"]))
    names = [r["case"] for r in rows]
    x = np.arange(len(rows))
    groups = [k for k in rows[0] if k.startswith("FI ")]
    fig, ax = plt.subplots(figsize=(max(12, 0.3 * len(rows)), 6))
    for g in groups:
        ax.plot(x, [r.get(g, 0) for r in rows], marker="o", ms=3, label=g[3:])
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set_xticks(x, names, rotation=90, fontsize=7)
    ax.set_ylabel("max failure index (ultimate load)")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(out, "failure_index_by_group.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def vn_plot(rows, low_fz, weight, mtow, out):
    rho0 = 1.225
    slope = (low_fz[1] - low_fz[0]) / (ALPHA_START[1] - ALPHA_START[0])
    f_pos = low_fz[0] + slope * (ALPHA_MAX - ALPHA_START[0])
    f_neg = low_fz[0] + slope * (-ALPHA_MAX - ALPHA_START[0])
    vmax = math.sqrt(2 * max(c["q"] for c in flight_conditions()) / rho0)
    v = np.linspace(0, vmax, 400)
    q = 0.5 * rho0 * v ** 2
    up = np.minimum(N_POS, q * f_pos / weight)
    lo = np.maximum(N_NEG, q * f_neg / weight)

    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.fill_between(v, lo, up, color="0.93", lw=0)
    ax.plot(np.r_[v, v[::-1], v[:1]], np.r_[up, lo[::-1], up[:1]], color="0.25", lw=2,
            label=f"limit envelope ({N_POS:+g} / {N_NEG:+g}, alpha {ALPHA_MAX:g} deg stall line)")
    ax.axhline(1.0, color="0.6", lw=1, ls=":")
    ax.axhline(0.0, color="0.6", lw=0.8)

    eas = np.array([math.sqrt(2 * r["q_Pa"] / rho0) for r in rows])
    n = np.array([r["n_limit"] for r in rows])
    fi = np.array([r["max_FI"] for r in rows])
    capped = np.array([r["alpha_capped"] for r in rows], bool)
    vmax_fi = max(1.0, float(fi.max()))
    cmap = plt.get_cmap("Blues")
    kw = dict(cmap=cmap, vmin=-0.25 * vmax_fi, vmax=vmax_fi, s=70, edgecolors="white", linewidths=1.5, zorder=3)
    sc = ax.scatter(eas[~capped], n[~capped], c=fi[~capped], marker="o", label="analysed case", **kw)
    if capped.any():
        ax.scatter(eas[capped], n[capped], c=fi[capped], marker="s", label="alpha-capped case (stall-limited)", **kw)
    over = fi >= 1.0
    if over.any():
        ax.scatter(eas[over], n[over], s=170, facecolors="none", edgecolors="0.1", linewidths=1.5, zorder=4,
                   label="max FI >= 1")
    for side in (n >= 0, n < 0):
        prev, level = -1e9, 0
        for i in np.where(side)[0][np.argsort(eas[side])]:
            level = (level + 1) % 3 if eas[i] - prev < 10 else 0
            prev = eas[i]
            sgn = 1 if n[i] >= 0 else -1
            ax.annotate(f"M{rows[i]['mach']:g}\nFI {fi[i]:.2f}", (eas[i], n[i]), xytext=(0, sgn * (10 + 24 * level)),
                        textcoords="offset points", ha="center", va="bottom" if sgn > 0 else "top", fontsize=7,
                        color="0.2", arrowprops=dict(arrowstyle="-", color="0.65", lw=0.6) if level else None)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("max failure index at ultimate load")
    cb.ax.set_ylim(0, vmax_fi)
    ax.set_xlim(0, vmax * 1.04)
    ax.set_ylim(min(N_NEG, n.min()) - 2.6, max(N_POS, n.max()) + 2.6)
    ax.set_xlabel("equivalent airspeed [m/s]")
    ax.set_ylabel("limit load factor n")
    ax.set_title(f"V-n diagram, MTOW {mtow:g} kg (wing-only VSPAERO lift; stall line from M{flight_conditions()[0]['mach']:g} "
                 f"lift slope at +-{ALPHA_MAX:g} deg)")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(os.path.join(out, "vn_diagram.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary(rows, fe, args, out):
    rows = sorted(rows, key=lambda r: (r["mach"], -r["n_target"]))
    keys = list(rows[0].keys())
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    L = [f"Structural cases: {len(rows)}, limit load factors {N_POS:+g} / {N_NEG:+g}, FoS {args.fos}, MTOW {args.mtow} kg, "
         f"CG x {args.cg_x} m",
         f"Alpha iterated in VSPAERO (wing only) until n_limit = Fz / W is within {N_TOL} of the target; alpha capped at "
         f"+-{ALPHA_MAX:g} deg (alpha_capped True: n_limit falls short of the target). n_ult = n_limit x FoS from inertia relief.",
         f"Structure {fe.struct_mass:.3f} kg, non-structural {args.mtow - fe.struct_mass:.3f} kg on fuselage stations "
         + ", ".join(f"x{x:.2f}:{w:.2f}kg" for x, w in fe.station_mass),
         f"Ties to fuselage: {len(fe.ties)} nodes (surface gap median {1e3 * np.median(fe.tie_gap):.2f} mm, max {1e3 * fe.tie_gap.max():.2f} mm); "
         f"{fe.n_sliver} sliver skin elements replaced by {len(fe.sliver_eq)} interpolation constraints; supports (3-2-1, inertia relief): "
         + ", ".join(f"node {n + 1} {tuple(round(float(v), 3) for v in fe.m.xyz[n])} dof {d}" for n, d in fe.supports),
         "Failure index: Tsai-Wu strength ratio inverse for plies, max(shear/S, tension/Xt, compression/Xc) for core, "
         "axial/allowable for beams; FI >= 1 fails at ultimate load (FoS included).",
         f"Shell elements with height < {SLIVER_RATIO} x laminate thickness ({int((fe.shell_keep & ~fe.good).sum())} elements, "
         "mostly web ends and rib/spar crossings) are excluded from FI; max_FI_raw includes them.", ""]
    hdr = ["case", "vspaero_mach", "alpha", "alpha_capped", "n_limit", "vspaero_Fz_N", "applied_aero_Fz_N", "n_ult", "wing_tip_dz_mm",
           "max_U_mm", "max_FI", "max_FI_group", "max_FI_face", "max_FI_core", "max_FI_beam", "max_FI_raw", "reaction_max_N"]
    wd = [max(len(h), *(len(str(r[h])) for r in rows)) for h in hdr]
    L.append("  ".join(h.rjust(w) for h, w in zip(hdr, wd)))
    L += ["  ".join(str(r[h]).rjust(w) for h, w in zip(hdr, wd)) for r in rows]
    L.append("")
    L.append("Critical case per group")
    for g in [k for k in keys if k.startswith("FI ")]:
        r = max(rows, key=lambda r: r[g])
        L.append(f"  {g[3:]:28s} FI {r[g]:8.4f}  ({r['case']})")
    worst = max(rows, key=lambda r: r["max_FI"])
    L.append(f"Overall worst: {worst['case']} FI {worst['max_FI']} in {worst['max_FI_group']} at {worst['max_FI_at']}")
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.txt"), "w").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description="VSPAERO loads at the limit load factors per Mach + CalculiX FEA of the vsp3 structure")
    ap.add_argument("--vsp3", default=sm.DEFAULT_VSP3)
    ap.add_argument("--cases", default="all", help="all | comma list of M<mach> or case names (M1.2_n+6_h11)")
    ap.add_argument("--fos", type=float, default=FOS)
    ap.add_argument("--mtow", type=float, default=MTOW)
    ap.add_argument("--cg-x", type=float, default=CG_X)
    ap.add_argument("--jobs", type=int, default=3, help="CalculiX runs in parallel")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 3) // 3), help="threads per CalculiX run")
    ap.add_argument("--plots", choices=("critical", "all", "none"), default="critical")
    ap.add_argument("--rerun-aero", action="store_true")
    ap.add_argument("--rerun-fea", action="store_true")
    ap.add_argument("--remesh", action="store_true")
    ap.add_argument("--aero-only", action="store_true")
    args = ap.parse_args()

    cases = load_cases(args.cases)
    model = sm.Model(args.vsp3, args.remesh)
    print(f"model: {len(model.xyz)} nodes, {len(model.shell_conn)} shells, {len(model.beam_conn)} beams", flush=True)
    aero = Aero(args.vsp3, os.cpu_count() or 1, args.rerun_aero, args.cg_x, args.mtow)
    for c in cases:
        p = aero.trim(c)
        c.update(alpha=p["alpha"], capped=p["capped"], vspaero_mach=p["mach_used"], aero_dir=p["dir"],
                 n_limit=p["fz_unit_q"] * c["q"] / aero.weight)
        print(f"trim {c['name']}: alpha {c['alpha']:g} deg, n_limit {c['n_limit']:+.3f}"
              + (f" (alpha limit {ALPHA_MAX:g} deg)" if c["capped"] else ""), flush=True)
    if args.aero_only:
        return

    fe = FEModel(model, args.mtow, args.cg_x)
    fea_dir = os.path.join(sm.WORK, "fea")
    os.makedirs(fea_dir, exist_ok=True)
    fe.write_model(os.path.join(fea_dir, "model.inp"))
    print(f"FE model: {len(fe.ties)} tied nodes, structure {fe.struct_mass:.3f} kg, CG {np.round(fe.cg, 3)}", flush=True)
    groups = element_groups(model)
    key = f"{model.defs['key']}|{FE_VERSION}|{args.fos}|{args.mtow}|{args.cg_x}"

    def job(c):
        a = np.load(os.path.join(c["aero_dir"], "aero.npz"))
        r = run_case(fe, c, a, args.fos, args.threads, args.rerun_fea, groups, f"{key}|{c['alpha']}|{c['vspaero_mach']}")
        print(f"FEA {c['name']}: max FI {r['max_FI']:.3f} ({r['max_FI_group']}), wing tip dz {r['wing_tip_dz_mm']} mm, "
              f"n_ult {r['n_ult']}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        rows = list(ex.map(job, cases))

    out = os.path.join(sm.RESULTS, "fea")
    os.makedirs(out, exist_ok=True)
    write_summary(rows, fe, args, out)
    summary_plots(rows, out)
    low = flight_conditions()[0]
    vn_plot(rows, [aero.point(low, a)["fz_unit_q"] for a in ALPHA_START], aero.weight, args.mtow, out)
    if args.plots != "none":
        pick = rows if args.plots == "all" else sorted(rows, key=lambda r: -r["max_FI"])[:3]
        for r in pick:
            c = next(c for c in cases if c["name"] == r["case"])
            data = dict(np.load(os.path.join(fea_dir, "cases", c["name"], "result.npz")))
            case_dir = os.path.join(out, "cases", c["name"])
            case_plots(fe, c, r, data, case_dir, max(x["max_U_mm"] for x in rows) / 1e3)
            write_vtu(fe, c, data, os.path.join(case_dir, f"{c['name']}.vtu"))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
