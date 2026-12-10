import json
import math
import os
import re
import subprocess
import time

import numpy as np

import build_structure as bs
import structure_model as sm

CCX = os.environ.get("CCX", r"C:\Users\kprah\calculix\Library\bin\ccx.exe")
CCX_PATH = [os.path.join(os.path.dirname(os.path.dirname(CCX)), "mingw-w64", "bin"), os.path.dirname(CCX)]
FE_VERSION = 5


def _material_cards(name, d, iso):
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


def _normals(fe):
    m = fe.m
    out = []
    for k, n0 in fe.planar_parts:
        for e in k:
            v = n0 if m.shell_normal[e].dot(n0) >= 0 else -n0
            out.extend((e, n_, v) for n_ in m.shell_conn[e])
    return out


def write_model(fe, path):
    m, mats = fe.m, fe.m.materials
    L = ["*NODE, NSET=NALL"]
    L += [f"{i + 1},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g}" for i, p in enumerate(m.xyz)]
    shells = np.where(fe.shell_keep)[0]
    L.append("*ELEMENT, TYPE=S6, ELSET=SHELLS")
    L += [f"{fe.shell_eid[e]}," + ",".join(str(n + 1) for n in m.shell_conn[e]) for e in shells]
    nb = len(m.beam_conn)
    if nb:
        L.append("*ELEMENT, TYPE=B32R, ELSET=BEAMS")
        L += [f"{fe.beam_eid[e]}," + ",".join(str(n + 1) for n in m.beam_conn[e]) for e in range(nb)]

    used_mats = {l[0] for p in set(m.shell_prop[shells]) for l in m.properties[p]["layers"]}
    beam_mats = {m.properties[p]["material"] for p in set(m.beam_prop)}
    for name in sorted(used_mats):
        L += _material_cards(name, mats[name], iso=False)
    for name in sorted(beam_mats):
        L += _material_cards(name + "_BEAM", mats[name], iso=True)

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
        groups.setdefault((m.shell_prop[e], binid[e]), []).append(fe.shell_eid[e])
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
        for sname, bkey in fe.struct_body.items():
            if fe.bodies[bkey]["type"] in bs.BODY_TYPES:
                sn = fe.skin[sname]
                o = np.argsort(m.xyz[sn, 0])
                body_x_index[sname] = (sn[o], m.xyz[sn[o], 0])

        bgroups = {}
        for e in range(nb):
            t, c, sname = m.beam_dir[e], m.beam_centroid[e], str(m.beam_struct[e])
            btype = fe.bodies[fe.struct_body[sname]]["type"]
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
            bgroups.setdefault((m.beam_prop[e], *np.round(n1 * 6).astype(int)), []).append((fe.beam_eid[e], n1))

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

    normals = _normals(fe)
    if normals:
        L.append("*NORMAL")
        L.extend(f"{fe.shell_eid[e]},{n_ + 1},{v[0]:.9g},{v[1]:.9g},{v[2]:.9g}" for e, n_, v in normals)
    tied = {s for s, _ in fe.ties}
    eqs = fe.ties + [q for q in fe.sliver_eq if q[0] not in tied]
    if eqs:
        L.append("*EQUATION")
        for d, terms in eqs:
            terms = [(n_, w) for n_, w in terms if abs(w) > 1e-12]
            for dof in (1, 2, 3):
                L.append(str(1 + len(terms)))
                t = [f"{d + 1},{dof},1."] + [f"{n_ + 1},{dof},{-w:.12g}" for n_, w in terms]
                L += [",".join(t[i:i + 4]) for i in range(0, len(t), 4)]
    L.append("*NSET, NSET=NSUP")
    L.append(",".join(str(n_ + 1) for n_, _ in fe.supports))
    L.append("*BOUNDARY")
    for n_, dofs in fe.supports:
        L += [f"{n_ + 1},{d},{d}" for d in dofs]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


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


def run_case(fe, case, aero, rcfg, threads, rerun, key):
    d = os.path.join(sm.WORK, "fea", "cases", case["name"])
    npz = os.path.join(d, "result.npz")
    m, q, fos = fe.m, case["q"], rcfg["fos"]
    if not rerun and os.path.isfile(npz):
        with np.load(npz) as r:
            meta = json.loads(str(r["meta"]))
            if meta.get("key") == key:
                return {k: r[k] for k in ("U", "F", "Fa", "fi", "fi_face", "fi_core", "fib")}, meta
    sm.reset_dir(d)
    f = aero["f"] * q
    fz = float(f[:, 2].sum())
    Fa = fe.map_aero(f * fos, aero["centroid"], aero["geom"] if "geom" in aero else None)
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
    return data, meta
