import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np

from analysis.fe_model import SLIVER_RATIO
import maneuvers
from maneuvers import balance
import structure_model as sm


def bump_fail(x):
    return np.where(x >= 1.0, np.maximum(x, 1.001), x)


def tip_summary(res, fmt=".1f"):
    return f", wing tip dz {res['wing_tip_dz_mm']:{fmt}} mm" if "wing_tip_dz_mm" in res else ""


def case_sort_key(r):
    return (r["mach"], maneuvers.MANEUVER_ORDER.get(r["maneuver"], 99), -r["n_target"], r["case"])


def evaluate(fe, case, groups, r, meta):
    m = fe.m
    U, Fa, fi, fi_face, fi_core, fib = (r[k] for k in ("U", "Fa", "fi", "fi_face", "fi_core", "fib"))
    gs, gb = groups
    acc = meta["alpha_acc"]
    res = dict(case=case["name"], maneuver=case["maneuver"], mach=case["mach"], alt_km=case["alt"] / 1000,
               q_Pa=round(case["q"], 1), vspaero_mach=case["vspaero_mach"], alpha=case["alpha"],
               beta=case.get("beta", 0.0), delta_deg=case["delta_deg"], alpha_capped=case["capped"], n_target=case["n_target"],
               n_limit=round(case["n_limit"], 3), vspaero_Fz_N=round(meta["fz"], 2),
               fos=meta["fos"], applied_aero_Fy_N=round(float(Fa[:, 1].sum()), 2),
               applied_aero_Fz_N=round(float(Fa[:, 2].sum()), 2), n_ult=round(meta["n_z"], 3),
               p_dot_rad_s2=round(acc[0] / meta["fos"], 2), q_dot_rad_s2=round(acc[1] / meta["fos"], 2),
               r_dot_rad_s2=round(acc[2] / meta["fos"], 2))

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
    fi_plot = np.where(fe.good, bump_fail(r["fi"]), np.nan)
    fib_plot = bump_fail(r["fib"]) if len(m.beam_conn) else r["fib"]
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
    axs[0].set_title(f"{case['name']}: max FI {res['max_FI']:.3f} ({res['max_FI_group']}), n_ult {res['n_ult']:.2f}{tip_summary(res)}")
    fig.savefig(os.path.join(out, "failure_index.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    U = r["U"]
    umag = 1e3 * np.linalg.norm(U, axis=1)
    ue = umag[m.shell_conn[:, :3]].mean(axis=1)
    fig, axs = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
    pc = draw_shells(axs[0], fe, ue, (0, 1), "viridis", 0, 1e3 * umax)
    axs[0].set_ylabel("y [m]")
    axs[0].set_title(f"{case['name']}: displacement magnitude [mm], max {umag.max():.1f} mm")
    fig.colorbar(pc, ax=axs[0], label="|U| [mm]")
    for ax, view, lab in ((axs[1], (0, 2), "z [m]"), (axs[2], (1, 2), "z [m]")):
        p0 = m.xyz[:, list(view)]
        p1 = (m.xyz + U)[:, list(view)]
        ax.scatter(p0[:, 0], p0[:, 1], s=0.2, c="0.75", label="undeformed")
        ax.scatter(p1[:, 0], p1[:, 1], s=0.2, c=umag, cmap="viridis", vmin=0, vmax=1e3 * umax, label="deformed x1")
        ax.set_aspect("equal")
        ax.set_xlabel("xyz"[view[0]] + " [m]")
        ax.set_ylabel(lab)
        ax.legend(loc="upper left", markerscale=20, fontsize=8)
    fig.savefig(os.path.join(out, "displacement.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def summary_plots(rows, out):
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
    fi_c = bump_fail(fi)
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
        (maneuver == "sideslip", "v", "sideslip / yaw maneuver"),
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
        last_x = []
        min_dx = 0.06 * vmax
        for i in sorted(by_mach.values(), key=lambda idx: eas[idx]):
            level = next((lv for lv, lx in enumerate(last_x) if eas[i] - lx >= min_dx), len(last_x))
            if level == len(last_x):
                last_x.append(eas[i])
            else:
                last_x[level] = eas[i]
            sgn = 1 if n[i] >= 0 else -1
            mtag = " roll" if rows[i]["maneuver"] == "roll" else (" yaw" if rows[i]["maneuver"] == "sideslip" else "")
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
    hdr = ["case", "maneuver", "vspaero_mach", "alpha", "beta", "delta_deg", "alpha_capped", "n_limit", "vspaero_Fz_N",
           "applied_aero_Fy_N", "applied_aero_Fz_N", "n_ult", "p_dot_rad_s2", "q_dot_rad_s2", "r_dot_rad_s2",
           *tip_cols, "max_U_mm", "max_FI", "max_FI_group", "max_FI_face", "max_FI_core", "max_FI_beam",
           "max_FI_raw", "reaction_max_N"]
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
    L.extend(["", "Top 3 worst per maneuver"])
    by_man = {}
    for r in rows:
        by_man.setdefault(r["maneuver"], []).append(r)
    for m in sorted(by_man, key=lambda k: maneuvers.MANEUVER_ORDER.get(k, 99)):
        for r in sorted(by_man[m], key=lambda x: -x["max_FI"])[:3]:
            L.append(f"  {m:12s} {r['case']:28s} FI {r['max_FI']:8.4f}  ({r['max_FI_group']} at {r['max_FI_at']})")
    worst = max(rows, key=lambda r: r["max_FI"])
    L.append(f"Overall worst: {worst['case']} FI {worst['max_FI']} in {worst['max_FI_group']} at {worst['max_FI_at']}")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text)
    print(text)
