import argparse
import collections
import os
import numpy as np
import build_structure as bs
import structure_model as sm

def inertia(m, x, cg):
    d = x - cg
    I = np.zeros((3, 3))
    r2 = (d ** 2).sum(axis=1)
    for i in range(3):
        for j in range(3):
            I[i, j] = np.sum(m * ((r2 if i == j else 0.0) - d[:, i] * d[:, j]))
    return I

def table(rows, headers):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
    left = {0, len(headers) - 1} if headers[-1] == "definition" else {0}
    line = lambda r: "  ".join(str(c).ljust(w[i]) if i in left else str(c).rjust(w[i]) for i, c in enumerate(r))
    return "\n".join([line(headers), line(["-" * k for k in w])] + [line(r) for r in rows])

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
    x = np.r_[model.shell_centroid, model.beam_centroid] if len(model.beam_mass) else model.shell_centroid
    struct = np.r_[model.shell_struct, model.beam_struct]
    part = np.r_[model.shell_part, model.beam_part]
    total = m.sum()
    cg = (m[:, None] * x).sum(axis=0) / total
    I = inertia(m, x, cg)

    out = [f"Structural mass properties: {model.defs['vsp3']}", ""]
    out.append(f"Total structural mass   {total:9.4f} kg")
    out.append(f"CG (x, y, z)            {cg[0]:9.4f} {cg[1]:9.4f} {cg[2]:9.4f} m")
    out.append("Inertia about CG [kg m2]")
    for i, a in enumerate("xyz"):
        out.append(f"  I{a}x {I[i, 0]:10.5f}   I{a}y {I[i, 1]:10.5f}   I{a}z {I[i, 2]:10.5f}")
    if mtow:
        out.append(f"Share of MTOW {mtow:g} kg   {100 * total / mtow:6.2f} %  (non-structural mass {mtow - total:.3f} kg)")
    out.append("")

    out.append("By structure")
    rows = []
    for s in dict.fromkeys(struct):
        k = struct == s
        c = (m[k, None] * x[k]).sum(axis=0) / m[k].sum()
        rows.append([s, f"{m[k].sum():.4f}", f"{100 * m[k].sum() / total:.1f}", f"{c[0]:.3f}", f"{c[2]:.3f}"])
    out += [table(rows, ["structure", "mass kg", "%", "x_cg m", "z_cg m"]), ""]

    out.append("By part type")
    groups = np.array([sm.part_group(s, p) for s, p in zip(struct, part)])
    rows = []
    for g in dict.fromkeys(groups):
        k = groups == g
        rows.append([g, int(len(set(part[k]))), f"{m[k].sum():.4f}", f"{100 * m[k].sum() / total:.1f}"])
    out += [table(rows, ["group", "parts", "mass kg", "%"]), ""]

    out.append("By part")
    rows = []
    ns = len(model.shell_mass)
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
    out += [table(rows, ["part", "property", "size", "t / section", "mass kg"]), ""]

    out.append("By material (laminates split into their layers)")
    mat = collections.defaultdict(float)
    for prop, area in zip(model.shell_prop, model.shell_area):
        for name, t, _ in model.properties[prop]["layers"]:
            mat[name] += area * t * model.materials[name]["rho"]
    for prop, mb in zip(model.beam_prop, model.beam_mass):
        mat[model.properties[prop]["material"]] += mb
    rows = [[k, f"{model.materials[k]['rho']:.0f}", f"{v:.4f}", f"{100 * v / total:.1f}"] for k, v in mat.items()]
    out += [table(rows, ["material", "rho kg/m3", "mass kg", "%"]), ""]

    out.append("Layups")
    rows = []
    used = set(model.shell_prop) | set(model.beam_prop)
    for name in sorted(used):
        p = model.properties[name]
        if p["kind"] == "shell":
            lay = " / ".join(f"{n} {1e3 * t:.2f}mm@{th:g}" for n, t, th in p["layers"])
            rows.append([name, f"{model.areal_mass(name):.3f} kg/m2", lay])
        else:
            rows.append([name, f"{model.beam_area(name) * model.materials[p['material']]['rho']:.4f} kg/m",
                         format_beam_def(p)])
    out += [table(rows, ["property", "mass", "definition"]), ""]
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
    mtow = a.mtow
    if mtow is None and os.path.isfile(a.inputs):
        cfg = bs.load_inputs(a.inputs)
        mtow = cfg.get("aircraft", {}).get("mtow_kg")
    model = sm.Model(a.vsp3, force_mesh=a.remesh, inputs_path=a.inputs, force_build=a.rebuild)
    text = report(model, mtow)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write(text + "\n")
    print(text)
    print(f"wrote {a.out}")

if __name__ == "__main__":
    main()