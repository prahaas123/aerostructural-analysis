import argparse
import collections
import os
import numpy as np
import build_structure as bs
import structure_model as sm


def format_beam_def(p):
    sec, d = p["section"], p["dims"]
    if sec == "RECT":
        dims = f"{1e3 * d[0]:.1f} x {1e3 * d[1]:.1f} mm"
    elif sec == "CIRC":
        dims = f"r={1e3 * d[0]:.1f} mm"
    elif sec == "PIPE":
        dims = f"r_out={1e3 * d[0]:.1f}, t={1e3 * (d[0] - d[1]):.1f} mm"
    elif sec == "BOX":
        dims = f"{1e3 * d[0]:.1f} x {1e3 * d[1]:.1f} (tw={1e3 * d[2]:.1f}, tf={1e3 * d[3]:.1f}) mm"
    else:
        dims = f"A={1e6 * p['area']:.2f} mm2"
    return f"{p['material']} {sec} {dims}"


def report(model, mtow=None):
    m = np.r_[model.shell_mass, model.beam_mass]
    x = np.r_[model.shell_centroid, model.beam_centroid]
    struct = np.r_[model.shell_struct, model.beam_struct]
    part = np.r_[model.shell_part, model.beam_part]
    total = m.sum()
    cg = (m[:, None] * x).sum(axis=0) / total
    I = sm.inertia_tensor(m, x, cg)

    out = [
        f"Structural mass properties: {model.defs['vsp3']}", "",
        f"Total structural mass   {total:9.4f} kg",
        f"CG (x, y, z)            {cg[0]:9.4f} {cg[1]:9.4f} {cg[2]:9.4f} m",
        "Inertia about CG [kg m2]",
        *(f"  I{a}x {I[i, 0]:10.5f}   I{a}y {I[i, 1]:10.5f}   I{a}z {I[i, 2]:10.5f}" for i, a in enumerate("xyz")),
    ]
    if mtow:
        out.append(f"Share of MTOW {mtow:g} kg   {100 * total / mtow:6.2f} %  (non-structural mass {mtow - total:.3f} kg)")
    out.append("")

    rows = []
    for s in dict.fromkeys(struct):
        k = struct == s
        ms = m[k].sum()
        c = (m[k, None] * x[k]).sum(axis=0) / ms
        rows.append([s, f"{ms:.4f}", f"{100 * ms / total:.1f}", f"{c[0]:.3f}", f"{c[2]:.3f}"])
    out += ["By structure", sm.format_table(rows, ["structure", "mass kg", "%", "x_cg m", "z_cg m"], left=(0,)), ""]

    groups = np.concatenate(model.element_groups())
    rows = []
    for g in dict.fromkeys(groups):
        k = groups == g
        mg = m[k].sum()
        rows.append([g, len(set(part[k])), f"{mg:.4f}", f"{100 * mg / total:.1f}"])
    out += ["By part type", sm.format_table(rows, ["group", "parts", "mass kg", "%"], left=(0,)), ""]

    rows = []
    for s in dict.fromkeys(struct):
        for p in dict.fromkeys(part[struct == s]):
            ks = (model.shell_struct == s) & (model.shell_part == p)
            kb = (model.beam_struct == s) & (model.beam_part == p)
            if ks.any():
                prop = model.shell_prop[ks][0]
                rows.append([f"{s}:{p}", prop, f"{model.shell_area[ks].sum():.4f} m2",
                             f"{1e3 * model.thickness(prop):.2f} mm", f"{model.shell_mass[ks].sum():.4f}"])
            if kb.any():
                prop = model.beam_prop[kb][0]
                rows.append([f"{s}:{p}", prop, f"{model.beam_length[kb].sum():.3f} m",
                             model.properties[prop]["section"], f"{model.beam_mass[kb].sum():.4f}"])
    out += ["By part", sm.format_table(rows, ["part", "property", "size", "t / section", "mass kg"], left=(0,)), ""]

    mat = collections.defaultdict(float)
    for prop in dict.fromkeys(model.shell_prop):
        area = model.shell_area[model.shell_prop == prop].sum()
        for name, t, _ in model.properties[prop]["layers"]:
            mat[name] += area * t * model.materials[name]["rho"]
    for prop in dict.fromkeys(model.beam_prop):
        mat[model.properties[prop]["material"]] += model.beam_mass[model.beam_prop == prop].sum()
    rows = [[k, f"{model.materials[k]['rho']:.0f}", f"{v:.4f}", f"{100 * v / total:.1f}"] for k, v in mat.items()]
    out += ["By material (laminates split into their layers)",
            sm.format_table(rows, ["material", "rho kg/m3", "mass kg", "%"], left=(0,)), ""]

    rows = []
    for name in sorted(set(model.shell_prop) | set(model.beam_prop)):
        p = model.properties[name]
        if p["kind"] == "shell":
            lay = " / ".join(f"{n} {1e3 * t:.2f}mm@{th:g}" for n, t, th in p["layers"])
            rows.append([name, f"{model.areal_mass(name):.3f} kg/m2", lay])
        else:
            rows.append([name, f"{model.beam_linear_mass(name):.4f} kg/m", format_beam_def(p)])
    out += ["Layups", sm.format_table(rows, ["property", "mass", "definition"], left=(0, 2)), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Mass breakdown of the OpenVSP FEA structures built from inputs/inputs.json")
    ap.add_argument("vsp3", nargs="?", default=None, help="Optional structural vsp3 (otherwise auto-built from --inputs)")
    ap.add_argument("--inputs", default=sm.DEFAULT_INPUTS, help="Path to inputs JSON (default: inputs/inputs.json)")
    ap.add_argument("--mtow", type=float, default=None, help="Override aircraft.mtow_kg from inputs.json")
    ap.add_argument("--out", default=os.path.join(sm.RESULTS, "mass_properties.txt"))
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of structural vsp3 before meshing")
    ap.add_argument("--remesh", action="store_true")
    a = ap.parse_args()
    cfg = bs.load_inputs(a.inputs) if (a.vsp3 is None or a.mtow is None) and os.path.isfile(a.inputs) else None
    mtow = a.mtow if a.mtow is not None else (cfg.get("aircraft", {}).get("mtow_kg") if cfg else None)
    vsp3 = a.vsp3 if a.vsp3 is not None else bs.ensure_built(a.inputs, sm.DEFAULT_VSP3, force=a.rebuild, cfg=cfg)
    model = sm.Model(vsp3, force_mesh=a.remesh)
    text = report(model, mtow)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
