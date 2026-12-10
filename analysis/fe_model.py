import math

import numpy as np
from scipy.spatial import cKDTree

from analysis.config import G0
import build_structure as bs
import structure_model as sm

MAP_NEIGHBOURS = 6
TIE_BAND = 0.005
TIE_TOL = 0.025
MIN_SHELL_AREA = 1e-9
SLIVER_RATIO = 0.5
PLANAR_TOL = 1e-4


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
        shells = np.where(self.shell_keep)[0]
        self.shell_eid = np.zeros(len(model.shell_conn), int)
        self.shell_eid[shells] = np.arange(1, len(shells) + 1)
        self.beam_eid = np.arange(len(shells) + 1, len(shells) + 1 + len(model.beam_conn))

        self.used = np.zeros(len(model.xyz), bool)
        self.used[model.shell_conn[self.shell_keep].ravel()] = True
        if len(model.beam_conn):
            self.used[model.beam_conn.ravel()] = True
        self.skin = {}
        for s in self.struct_body:
            nodes = model.nodes_of(s, part_prefix="Skin")
            self.skin[s] = nodes[self.used[nodes]]
        self._tree_cols = {}
        self._skin_trees = {}
        for s, b in self.struct_body.items():
            n = self.skin[s]
            if not len(n):
                continue
            btype = bodies[b]["type"]
            cols = (0, 2) if btype == "vtail" else ((0, 1) if btype in bs.LIFTING_TYPES else (0, 1, 2))
            self._tree_cols[s] = cols
            self._skin_trees[s] = cKDTree(model.xyz[n][:, cols])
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
        self.ties, self.y_side, self.z_side, gaps, parent_trees = [], {}, {}, [], {}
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
                if abs(z_lo - p_zmid) <= abs(z_hi - p_zmid):
                    self.z_side[b] = (z_lo, 1.0)
                    cand = cnodes[m.xyz[cnodes, 2] <= z_lo + TIE_BAND]
                else:
                    self.z_side[b] = (z_hi, -1.0)
                    cand = cnodes[m.xyz[cnodes, 2] >= z_hi - TIE_BAND]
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
        pm = np.zeros(len(m.xyz))
        for (x, nodes), wi in zip(stations, w):
            pm[nodes] += wi / len(nodes)
        self.station_mass = [(float(x), float(wi)) for (x, _), wi in zip(stations, w)]
        self.mass = nm + pm
        self.struct_mass = ms
        self.cg = (self.mass[:, None] * m.xyz).sum(axis=0) / self.mass.sum()
        self.I = sm.inertia_tensor(self.mass, m.xyz, self.cg)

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

    def map_aero(self, aero_f, centroids, geoms=None):
        F = np.zeros((len(self.m.xyz), 3))
        fs = self.body_struct[self.fuse_body] if self.fuse_body else None

        def spread(sel, sname):
            if not sel.any():
                return
            nodes = self.skin[sname]
            cols = self._tree_cols[sname]
            k_n = min(MAP_NEIGHBOURS, len(nodes))
            d, k = self._skin_trees[sname].query(centroids[sel][:, cols], k=k_n)
            if k_n == 1:
                d, k = d[:, None], k[:, None]
            w = 1.0 / np.maximum(d, 1e-4)
            w /= w.sum(axis=1, keepdims=True)
            for j in range(k_n):
                np.add.at(F, nodes[k[:, j]], aero_f[sel] * w[:, j:j + 1])

        if len(self.aero_bodies) == 1:
            owner = np.zeros(len(centroids), dtype=int)
        elif geoms is not None:
            g2i = {self.bodies[b]["geom"]: i for i, b in enumerate(self.aero_bodies)}
            owner = np.array([g2i.get(str(g), -1) for g in geoms], dtype=int)
        else:
            dists = [cKDTree(self.m.xyz[self.skin[self.body_struct[b]]]).query(centroids, k=1)[0] for b in self.aero_bodies]
            owner = np.argmin(np.vstack(dists), axis=0)

        for idx, b in enumerate(self.aero_bodies):
            sel = owner == idx
            if not sel.any():
                continue
            bs_name = self.body_struct[b]
            parent = self.bodies[b].get("attach_to")
            ps = self.body_struct[parent] if parent else fs
            ys = self.y_side.get(b, 0.0)
            zs = self.z_side.get(b)
            if ps is not None and ys > 1e-4:
                out = sel & (np.abs(centroids[:, 1]) >= ys)
                spread(out, bs_name)
                spread(sel & ~out, ps)
            elif ps is not None and zs is not None:
                z_root, sgn = zs
                out = sel & (sgn * (centroids[:, 2] - z_root) >= 0.0)
                spread(out, bs_name)
                spread(sel & ~out, ps)
            else:
                spread(sel, bs_name)
        return F

    def inertia(self, F):
        r = self.m.xyz - self.cg
        m = self.mass
        a = F.sum(axis=0) / m.sum()
        alpha = np.linalg.solve(self.I, np.cross(r, F).sum(axis=0))
        return -m[:, None] * (a + np.cross(alpha, r)), float(a[2] / G0), alpha
