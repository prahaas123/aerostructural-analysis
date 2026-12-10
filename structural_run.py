import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
import tempfile

import numpy as np

from analysis.aero import Aero
from analysis.calculix import FE_VERSION, run_case, write_model
from analysis.config import flight_conditions, load_cases, load_run_config
from analysis.fe_model import FEModel
import build_structure as bs
import maneuvers
import structure_model as sm


def load_fe(vsp3, rcfg, remesh):
    model = sm.Model(vsp3, force_mesh=remesh)
    print(f"model: {len(model.xyz)} nodes, {len(model.shell_conn)} shells, {len(model.beam_conn)} beams", flush=True)
    return model, FEModel(model, rcfg["bodies"], rcfg["mtow"], rcfg["cg_x"])


def _init_aero_worker(lock):
    with lock:
        sm.vsp()


def _trim_group(vsp3, rcfg, threads, rerun, ixx, iyy, group):
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="vspaero_worker_") as tmp:
        os.chdir(tmp)
        try:
            aero = Aero(vsp3, rcfg, threads, rerun)
            for c in group:
                p = maneuvers.trim(aero, c, ixx=ixx, iyy=iyy)
                c.update(alpha=p["alpha"], beta=p.get("beta", 0.0), delta_deg=p["delta_deg"], ctrl_key=p["ctrl_key"],
                         capped=p["capped"], vspaero_mach=p["mach_used"], aero_dir=p["dir"],
                         n_limit=p["fz_unit_q"] * c["q"] / aero.weight)
                b_str = f", beta {c['beta']:+g} deg" if abs(c["beta"]) > 1e-6 else ""
                d_str = f", delta {c['delta_deg']:+g} deg" if c["maneuver"] in ("roll", "pitch_check") else ""
                print(f"trim {c['name']}: alpha {c['alpha']:g} deg{b_str}{d_str}, n_limit {c['n_limit']:+.3f}"
                      + (" (capped)" if c["capped"] else ""), flush=True)
            return group
        finally:
            os.chdir(orig_cwd)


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
    ap.add_argument("--aero-threads", type=int, default=2, help="threads per VSPAERO run")
    ap.add_argument("--aero-jobs", type=int, default=None, help="VSPAERO workers in parallel (default: cpu_count // aero-threads)")
    ap.add_argument("--plots", choices=("critical", "all", "none"), default="critical")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of structural vsp3")
    ap.add_argument("--rerun-aero", action="store_true")
    ap.add_argument("--rerun-fea", action="store_true")
    ap.add_argument("--remesh", action="store_true")
    ap.add_argument("--aero-only", action="store_true")
    args = ap.parse_args()

    cfg = bs.load_inputs(args.inputs)
    vsp3 = os.path.abspath(args.vsp3) if args.vsp3 is not None else bs.ensure_built(args.inputs, sm.DEFAULT_VSP3, force=args.rebuild, cfg=cfg)
    rcfg = load_run_config(cfg, vsp3, args)
    conds = flight_conditions(rcfg)
    cases = load_cases(conds, rcfg, args.cases)

    model = fe = ixx = iyy = None
    if maneuvers.needs_inertia(cases):
        model, fe = load_fe(vsp3, rcfg, args.remesh)
        ixx, iyy = float(fe.I[0, 0]), float(fe.I[1, 1])

    by_cond = {}
    for idx, c in enumerate(cases):
        by_cond.setdefault((c["mach"], c["alt"]), []).append((idx, c))
    groups = sorted(by_cond.values(), key=lambda g: (g[0][1]["mach"] < 1.0, -g[0][1]["mach"], g[0][1]["alt"]))
    aero_threads = max(1, args.aero_threads)
    aero_jobs = max(1, args.aero_jobs if args.aero_jobs is not None else (os.cpu_count() or 1) // aero_threads)
    workers = min(aero_jobs, len(groups))
    if workers <= 1:
        done_groups = [_trim_group(vsp3, rcfg, aero_threads, args.rerun_aero, ixx, iyy, [c for _, c in g]) for g in groups]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_aero_worker, initargs=(mp.Lock(),)) as ex:
            futs = [ex.submit(_trim_group, vsp3, rcfg, aero_threads, args.rerun_aero, ixx, iyy, [c for _, c in g]) for g in groups]
            done_groups = [f.result() for f in futs]
    for g, res_group in zip(groups, done_groups):
        for (idx, _), c_done in zip(g, res_group):
            cases[idx] = c_done
    if args.aero_only:
        return

    from analysis import postprocess as pp
    cond0_done = (conds[0]["mach"], conds[0]["alt"]) in by_cond
    aero = Aero(vsp3, rcfg, aero_threads, args.rerun_aero and not cond0_done)
    low_fz = [aero.point(conds[0], a)["fz_unit_q"] for a in rcfg["alpha_start"]]
    if model is None:
        model, fe = load_fe(vsp3, rcfg, args.remesh)
    fea_dir = os.path.join(sm.WORK, "fea")
    os.makedirs(fea_dir, exist_ok=True)
    write_model(fe, os.path.join(fea_dir, "model.inp"))
    print(f"FE model: {len(fe.ties)} tied nodes, structure {fe.struct_mass:.3f} kg, CG {np.round(fe.cg, 3)}", flush=True)
    groups = model.element_groups()
    strength_hash = hashlib.md5(json.dumps(rcfg["strength"], sort_keys=True).encode()).hexdigest()[:12]
    key = f"{model.defs['key']}|{FE_VERSION}|{rcfg['fos']}|{rcfg['mtow']}|{rcfg['cg_x']}|{strength_hash}"

    def job(c):
        with np.load(os.path.join(c["aero_dir"], "aero.npz")) as a:
            data, meta = run_case(fe, c, a, rcfg, args.threads, args.rerun_fea,
                                  f"{key}|{c['alpha']}|{c['beta']}|{c['vspaero_mach']}|{c['ctrl_key']}")
        r = pp.evaluate(fe, c, groups, data, meta)
        print(f"FEA {c['name']}: max FI {r['max_FI']:.3f} ({r['max_FI_group']}){pp.tip_summary(r, '.2f')}, n_ult {r['n_ult']}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        rows = sorted(ex.map(job, cases), key=pp.case_sort_key)

    out = os.path.join(sm.RESULTS, "fea")
    os.makedirs(out, exist_ok=True)
    pp.write_summary(rows, fe, rcfg, out)
    pp.summary_plots(rows, out)
    pp.vn_plot(rows, low_fz, aero.weight, rcfg, conds, out)
    if args.plots != "none":
        if args.plots == "all":
            pick = rows
        else:
            by_man = {}
            for r in rows:
                by_man.setdefault(r["maneuver"], []).append(r)
            pick = [r for m in sorted(by_man, key=lambda k: maneuvers.MANEUVER_ORDER.get(k, 99))
                    for r in sorted(by_man[m], key=lambda x: -x["max_FI"])[:3]]
        cases_out = os.path.join(out, "cases")
        sm.reset_dir(cases_out)
        for r in pick:
            c = next(c for c in cases if c["name"] == r["case"])
            with np.load(os.path.join(fea_dir, "cases", c["name"], "result.npz")) as npz_data:
                data = dict(npz_data)
            case_dir = os.path.join(cases_out, c["name"])
            pp.case_plots(fe, c, r, data, case_dir, max(x["max_U_mm"] for x in rows) / 1e3)
            pp.write_vtu(fe, groups, data, os.path.join(case_dir, f"{c['name']}.vtu"))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
