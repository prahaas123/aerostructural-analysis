import math
import os
import time

import numpy as np

from analysis.config import G0
import maneuvers
import structure_model as sm

MACH_NUDGES = (0.0, 0.03, -0.03, 0.06, -0.06, 0.1, -0.1)
MAX_VALID_DCP = 20.0
REF_CTRL_DEG = 5.0
REF_BETA_DEG = 5.0
MAX_AERO_TESS_W = 45
AERO_VERSION = 4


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
    return dict(centroid=X[tri].mean(axis=1), area=T[keep, 5], normal=T[keep, 6:9], dcp=D[keep],
                surf_id=T[keep, 4].astype(int))


def read_vkey(path, v):
    out = {}
    with open(path) as f:
        lines = f.read().splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.startswith("# part#,")) + 1
    for l in lines[i0:]:
        if not l.strip():
            break
        cols = l.split(",")
        out[int(cols[0])] = v.GetGeomName(cols[4].strip())
    return out


class Aero:
    def __init__(self, vsp3, rcfg, threads, rerun):
        self.vsp3, self.threads, self.rerun = vsp3, threads, rerun
        self.cg_x = rcfg["cg_x"]
        self.weight = rcfg["mtow"] * G0
        self.aero_geoms = rcfg["aero_geoms"]
        self.s_ref, self.c_ref, self.b_ref = rcfg["s_ref"], rcfg["c_ref"], rcfg["b_ref"]
        self.alpha_start, self.alpha_max = rcfg["alpha_start"], rcfg["alpha_max"]
        self.req_surfaces = maneuvers.req_surfaces(rcfg)
        self.vsp_key = (f"{AERO_VERSION}|{sm.file_md5(vsp3)}|{','.join(self.aero_geoms)}|"
                        f"{self.s_ref:.6g}|{self.c_ref:.6g}|{self.b_ref:.6g}|w{MAX_AERO_TESS_W}")
        self.v = None
        self.cs_groups = {}
        self.geom_files = None
        self.part_geom = {}
        self.done = set()
        self.mach_used = {}
        self.superpose = {}

    @staticmethod
    def _mkey(c, ctrl):
        return (c["mach"], c["alt"], ctrl[1] if ctrl else None)

    @staticmethod
    def _point_name(c, alpha, ctrl, beta=0.0):
        name = maneuvers.case_name(c, f"a{alpha:g}")
        if ctrl is not None:
            name = f"{name}_{maneuvers.ctrl_tag(ctrl)}"
        if abs(beta) >= 1e-6:
            name = f"{name}_b{beta:+g}"
        return name

    def _my_at_cg(self, res):
        return res["my0_unit_q"] + self.cg_x * res["fz_unit_q"]

    def point(self, c, alpha, ctrl=None, beta=0.0):
        if ctrl is not None and abs(ctrl[2]) < 1e-6:
            ctrl = None
        beta = 0.0 if abs(beta) < 1e-6 else round(float(beta), 3)
        mkey = self._mkey(c, ctrl)
        name = self._point_name(c, alpha, ctrl, beta)
        d = os.path.join(sm.WORK, "vspaero", name)
        info = os.path.join(d, "aero.json")
        npz = os.path.join(d, "aero.npz")
        if os.path.isfile(info) and os.path.isfile(npz) and (not self.rerun or name in self.done):
            res = sm.read_json(info)
            if res.get("vsp_key") == self.vsp_key and (
                res.get("superposed_from_deg") is not None or res["max_dcp"] <= MAX_VALID_DCP
            ):
                if "mx0_unit_q" not in res:
                    with np.load(npz) as a_npz:
                        res["mx0_unit_q"] = float(np.cross(a_npz["centroid"], a_npz["f"]).sum(axis=0)[0])
                self.mach_used.setdefault(mkey, res["mach_used"])
                return dict(res, alpha=alpha, beta=beta, dir=d, mx_unit_q=res["mx0_unit_q"], my_unit_q=self._my_at_cg(res))
        res = self._run(c, alpha, ctrl, beta, name, d)
        self.done.add(name)
        self.mach_used.setdefault(mkey, res["mach_used"])
        return dict(res, alpha=alpha, beta=beta, dir=d, mx_unit_q=res["mx0_unit_q"], my_unit_q=self._my_at_cg(res))

    def _init_vsp(self):
        v = sm.vsp()
        v.ClearVSPModel()
        v.ReadVSPFile(self.vsp3)
        for g in v.FindGeoms():
            in_aero = v.GetGeomName(g) in self.aero_geoms
            v.SetSetFlag(g, 3, in_aero)
            if in_aero:
                p = sm.parms(g)
                if "Tess_W" in p and p["Tess_W"] > MAX_AERO_TESS_W:
                    sm.set_parms(g, Tess_W=MAX_AERO_TESS_W)
        v.Update()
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
                gains = {gparms[0]: 1.0, gparms[1]: 1.0 if mode == "roll" else -1.0} if len(gparms) == 2 else {
                    gp: 1.0 for gp in gparms}
                sm.set_parms(cid, ActiveFlag=1, DeflectionAngle=float(deg), **gains)
            else:
                sm.set_parms(cid, ActiveFlag=1, DeflectionAngle=0.0)

    def _save_point(self, d, name, c, mach_used, centroid, f, dcp, geom, t0, tag="", **extra):
        np.savez(os.path.join(d, "aero.npz"), centroid=centroid, f=f, dcp=dcp, geom=geom)
        m0 = np.cross(centroid, f).sum(axis=0)
        res = dict(
            vsp_key=self.vsp_key, mach_used=mach_used,
            fy_unit_q=float(f[:, 1].sum()),
            fz_unit_q=float(f[:, 2].sum()),
            mx0_unit_q=float(m0[0]),
            my0_unit_q=float(m0[1]),
            mz0_unit_q=float(m0[2]),
            max_dcp=round(float(np.max(np.abs(dcp))), 3),
            seconds=round(time.time() - t0, 1),
            **extra,
        )
        sm.write_json(os.path.join(d, "aero.json"), res)
        fy_n = res["fy_unit_q"] * c["q"]
        fy_str = f", Fy {fy_n:+8.1f} N" if abs(fy_n) > 1.0 else ""
        print(f"VSPAERO {name}: Mach {mach_used}{tag}, "
              f"Fz {res['fz_unit_q'] * c['q']:9.1f} N{fy_str}, n {res['fz_unit_q'] * c['q'] / self.weight:+.3f}, "
              f"{res['seconds']} s", flush=True)
        return res

    def _superpose(self, c, alpha, ctrl, d_ref, name, d):
        print(f"  VSPAERO {name}: using linear superposition from {d_ref:+g} deg", flush=True)
        t0 = time.time()
        p0 = self.point(c, alpha, None)
        pr = self.point(c, alpha, (ctrl[0], ctrl[1], d_ref))
        with np.load(os.path.join(p0["dir"], "aero.npz")) as a0:
            c0, f0, dcp0, g0 = a0["centroid"], a0["f"], a0["dcp"], a0["geom"]
        with np.load(os.path.join(pr["dir"], "aero.npz")) as ar:
            fr, dcpr = ar["f"], ar["dcp"]
        if len(f0) != len(fr):
            raise SystemExit(f"VSPAERO superposition panel count mismatch for {name}: {len(f0)} vs {len(fr)}")
        scale = ctrl[2] / d_ref
        sm.reset_dir(d)
        return self._save_point(
            d, name, c, pr["mach_used"], c0, f0 + scale * (fr - f0), dcp0 + scale * (dcpr - dcp0), g0,
            t0, tag=f" (superposed from {d_ref:+g} deg)", superposed_from_deg=d_ref,
        )

    def _is_supersonic_basis(self, alpha, ctrl, beta=0.0):
        a0, a1 = self.alpha_start
        if abs(beta) >= 1e-6:
            return ctrl is None and abs(alpha - a0) < 1e-6 and abs(beta - REF_BETA_DEG) < 1e-6
        if ctrl is None:
            return abs(alpha - a0) < 1e-6 or abs(alpha - a1) < 1e-6
        return abs(alpha - a0) < 1e-6 and abs(ctrl[2] - REF_CTRL_DEG) < 1e-6

    def _superpose_linear(self, c, alpha, ctrl, beta, name, d):
        t0 = time.time()
        a0, a1 = self.alpha_start
        p0 = self.point(c, a0, None, 0.0)
        with np.load(os.path.join(p0["dir"], "aero.npz")) as a_npz:
            c0, f0, dcp0, g0 = a_npz["centroid"], a_npz["f"], a_npz["dcp"], a_npz["geom"]
        f, dcp = f0.copy(), dcp0.copy()
        mach_used = p0["mach_used"]
        if abs(alpha - a0) >= 1e-6:
            pa = self.point(c, a1, None, 0.0)
            with np.load(os.path.join(pa["dir"], "aero.npz")) as a_npz:
                fa, dcpa = a_npz["f"], a_npz["dcp"]
            if len(fa) != len(f0):
                raise SystemExit(f"VSPAERO superposition panel count mismatch for {name}: {len(f0)} vs {len(fa)}")
            sa = (alpha - a0) / (a1 - a0)
            f += sa * (fa - f0)
            dcp += sa * (dcpa - dcp0)
        if ctrl is not None:
            pd = self.point(c, a0, (ctrl[0], ctrl[1], REF_CTRL_DEG), 0.0)
            with np.load(os.path.join(pd["dir"], "aero.npz")) as a_npz:
                fd, dcpd = a_npz["f"], a_npz["dcp"]
            if len(fd) != len(f0):
                raise SystemExit(f"VSPAERO superposition panel count mismatch for {name}: {len(f0)} vs {len(fd)}")
            sd = ctrl[2] / REF_CTRL_DEG
            f += sd * (fd - f0)
            dcp += sd * (dcpd - dcp0)
            mach_used = pd["mach_used"]
        if abs(beta) >= 1e-6:
            pb = self.point(c, a0, None, REF_BETA_DEG)
            with np.load(os.path.join(pb["dir"], "aero.npz")) as a_npz:
                fb, dcpb = a_npz["f"], a_npz["dcp"]
            if len(fb) != len(f0):
                raise SystemExit(f"VSPAERO superposition panel count mismatch for {name}: {len(f0)} vs {len(fb)}")
            sb = beta / REF_BETA_DEG
            f += sb * (fb - f0)
            dcp += sb * (dcpb - dcp0)
            mach_used = pb["mach_used"]
        sm.reset_dir(d)
        ref_deg = REF_CTRL_DEG if ctrl is not None else (REF_BETA_DEG if abs(beta) >= 1e-6 else 0.0)
        return self._save_point(
            d, name, c, mach_used, c0, f, dcp, g0, t0,
            tag=" (supersonic linear)", superposed_from_deg=ref_deg,
        )

    def _run(self, c, alpha, ctrl, beta, name, d):
        if c["mach"] > 1.0 and not self._is_supersonic_basis(alpha, ctrl, beta):
            return self._superpose_linear(c, alpha, ctrl, beta, name, d)
        if ctrl is not None and abs(beta) < 1e-6 and (c["mach"], c["alt"], ctrl) in self.superpose:
            return self._superpose(c, alpha, ctrl, self.superpose[(c["mach"], c["alt"], ctrl)], name, d)
        if self.v is None:
            self._init_vsp()
        v = self.v
        sm.reset_dir(d)
        t0 = time.time()
        v.SetVSP3FileName(os.path.join(d, "aero.vsp3"))
        if self.geom_files is None:
            v.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
            set_inputs("VSPAEROComputeGeometry", GeomSet=-1, ThinGeomSet=3)
            v.ExecAnalysis("VSPAEROComputeGeometry")
            self.geom_files = {}
            for fn in os.listdir(d):
                with open(os.path.join(d, fn), "rb") as f:
                    self.geom_files[fn] = f.read()
            self.part_geom = read_vkey(os.path.join(d, "aero.vkey"), v)
        else:
            for fn, blob in self.geom_files.items():
                with open(os.path.join(d, fn), "wb") as f:
                    f.write(blob)

        machs = [round(c["mach"] + n, 4) for n in MACH_NUDGES]
        pref = self.mach_used.get(self._mkey(c, ctrl), self.mach_used.get(self._mkey(c, None)))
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
                       BetaStart=float(beta), BetaNpts=1, ReCref=c["re"], NCPU=self.threads,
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
        geom = np.array([self.part_geom[int(s)] for s in aero["surf_id"]], dtype=str)
        return self._save_point(d, name, c, mach, aero["centroid"], f, aero["dcp"], geom, t0)
