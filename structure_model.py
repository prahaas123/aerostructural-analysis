import hashlib
import json
import os
import re
import sys
import numpy as np

OPENVSP_PYTHON = os.environ.get("OPENVSP_PYTHON", r"C:\Program Files\OpenVSP-3.57.1\python")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUTS = os.path.join(HERE, "inputs", "inputs.json")
WORK = os.path.join(HERE, "work")
DEFAULT_VSP3 = os.path.join(WORK, "model_structure.vsp3")
RESULTS = os.path.join(HERE, "results")
BUILD_VERSION = 2
MESH_VERSION = 2

_vsp = None


def vsp():
    global _vsp
    if _vsp is None:
        sys.path[:0] = [os.path.join(OPENVSP_PYTHON, d) for d in ("openvsp", "openvsp_config", "degen_geom", "utilities")]
        import openvsp  # type: ignore
        openvsp.VSPCheckSetup()
        _vsp = openvsp
    return _vsp


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def parms(cont):
    v = vsp()
    out = {}
    for p in v.FindContainerParmIDs(cont):
        out.setdefault(v.GetParmName(p), v.GetParmVal(p))
    return out


def set_parms(cont, **vals):
    v = vsp()
    ids = {}
    for p in v.FindContainerParmIDs(cont):
        ids.setdefault(v.GetParmName(p), p)
    for name, val in vals.items():
        if name not in ids:
            raise KeyError(f"{name} not in {cont}")
        v.SetParmVal(ids[name], val)


def inertia_tensor(m, xyz, cg):
    r = xyz - cg
    return np.eye(3) * np.sum(m * (r ** 2).sum(axis=1)) - (m[:, None] * r).T @ r


def format_table(rows, headers, left=(), sep=True):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
    fmt = lambda r: "  ".join(str(c).ljust(w[i]) if i in left else str(c).rjust(w[i]) for i, c in enumerate(r))
    lines = [fmt(headers)] + ([fmt(["-" * k for k in w])] if sep else []) + [fmt(r) for r in rows]
    return "\n".join(lines)


def part_group(struct, part):
    base = re.sub(r"(_[xyz]m?[\d.]+|_m?[\d.]+deg)$", "", part)
    return f"{struct.replace('_Structure', '')}:{base}"


def read_definitions():
    v = vsp()
    kinds = {v.FEA_ISOTROPIC: "iso", v.FEA_ENG_ORTHO: "ortho", v.FEA_ENG_ORTHO_TRANS_ISO: "ortho",
             v.FEA_LAMINATE: "laminate"}
    mats = {}
    for m in v.GetFeaMaterialIDVec():
        p = parms(m)
        kind = kinds[int(p["FeaMaterialType"])]
        d = dict(kind=kind, rho=p["MassDensity_FEM"])
        if kind == "iso":
            d.update(E=p["ElasticModulus_FEM"], nu=p["PoissonRatio"])
        elif kind == "ortho":
            d.update({k: p[k + "_FEM"] for k in ("E1", "E2", "E3", "G12", "G13", "G23")})
            d.update({k: p[k] for k in ("nu12", "nu13", "nu23")})
        else:
            d["layers"] = [(v.GetContainerName(v.GetFeaLayerMaterialID(l)), parms(l)["Thickness_FEM"], parms(l)["Theta"])
                           for l in v.GetFeaLayerIDVec(m)]
        mats[v.GetContainerName(m)] = d
    props = {}
    for pid in v.GetFeaPropertyIDVec():
        p = parms(pid)
        mat = v.GetContainerName(v.GetFeaPropertyMaterialID(pid))
        if int(p["FeaPropertyType"]) == v.FEA_SHELL:
            layers = mats[mat]["layers"] if mats[mat]["kind"] == "laminate" else [(mat, p["Thickness_FEM"], 0.0)]
            props[pid] = dict(name=v.GetContainerName(pid), kind="shell", layers=layers)
        else:
            xs = {v.FEA_XSEC_RECT: "RECT", v.FEA_XSEC_CIRC: "CIRC", v.FEA_XSEC_PIPE: "PIPE",
                  v.FEA_XSEC_BOX: "BOX"}.get(int(p["CrossSectType"]), "GENERAL")
            props[pid] = dict(name=v.GetContainerName(pid), kind="beam", material=mat, section=xs,
                              dims=[p[f"Dim{i}_FEM"] for i in range(1, 7)], area=p["CrossSecArea_FEM"])
    structs = []
    for sid in v.GetFeaStructIDVec():
        parts = {v.GetFeaPartName(part): dict(
            prop=props.get(v.GetFeaPartPropertyID(part), {}).get("name"),
            cap=props.get(v.GetFeaPartCapPropertyID(part), {}).get("name"))
            for part in v.GetFeaPartIDVec(sid)}
        structs.append(dict(name=v.GetFeaStructNameByID(sid), id=sid, geom=v.GetGeomName(v.GetFeaStructParentGeomID(sid)),
                            parts=parts))
    return dict(materials=mats, properties={p["name"]: p for p in props.values()}, structures=structs)


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_built(inputs_path=DEFAULT_INPUTS, out_path=DEFAULT_VSP3, force=False, model_override=None, cfg=None):
    import build_structure as bs
    cfg = bs.load_inputs(inputs_path) if cfg is None else cfg
    model_path = os.path.abspath(model_override) if model_override else cfg["_model_path"]
    if not os.path.isfile(model_path):
        raise SystemExit(f"OML model file not found: {model_path}")
    out_path = os.path.abspath(out_path)
    manifest = os.path.join(os.path.dirname(out_path), "build_manifest.json")
    key = f"{file_md5(inputs_path)}-{file_md5(model_path)}-{BUILD_VERSION}"
    if not force and os.path.isfile(out_path) and os.path.isfile(manifest):
        m = read_json(manifest)
        if m.get("key") == key and os.path.abspath(m.get("out", "")) == out_path:
            return out_path
    bs.build(inputs_path, out_path, model_override=model_override, cfg=cfg)
    write_json(manifest, dict(key=key, inputs=os.path.abspath(inputs_path), model=model_path, out=out_path))
    return out_path


def mesh(vsp3=None, force=False, inputs_path=DEFAULT_INPUTS, force_build=False, cfg=None):
    if vsp3 is None:
        vsp3 = ensure_built(inputs_path, DEFAULT_VSP3, force=force_build, cfg=cfg)
    d = os.path.join(WORK, "mesh")
    manifest = os.path.join(d, "manifest.json")
    key = f"{file_md5(vsp3)}-{MESH_VERSION}"
    if not force and os.path.isfile(manifest):
        m = read_json(manifest)
        if m.get("key") == key and all(os.path.isfile(s["inp"]) for s in m["structures"]):
            return m
    os.makedirs(d, exist_ok=True)
    v = vsp()
    v.ClearVSPModel()
    v.ReadVSPFile(vsp3)
    set_parms(v.FindContainer("Vehicle", 0), StructModelUnit=v.LEN_M, StructUnit=v.SI_UNIT)
    defs = read_definitions()
    for s in defs["structures"]:
        g = v.GetFeaStructParentGeomID(s["id"])
        i = v.GetFeaStructIndex(s["id"])
        set_parms(s["id"], HighOrderElementFlag=1, ConvertToQuadsFlag=0)
        s["inp"] = os.path.join(d, f"{s['name']}.inp")
        if os.path.exists(s["inp"]):
            os.remove(s["inp"])
        v.SetFeaMeshFileName(g, i, v.FEA_CALCULIX_FILE_NAME, s["inp"])
        print(f"meshing {s['name']} ...", flush=True)
        v.ComputeFeaMesh(s["id"], v.FEA_CALCULIX_FILE_NAME)
        if not os.path.isfile(s["inp"]):
            raise SystemExit(f"OpenVSP did not mesh {s['name']}")
    defs["key"] = key
    defs["vsp3"] = os.path.abspath(vsp3)
    write_json(manifest, defs)
    return defs


def parse_inp(path):
    nodes, blocks, kind, cur = {}, [], None, None
    with open(path) as f:
        for line in f:
            if line.startswith("**") or not line.strip():
                continue
            if line[0] == "*":
                up = line.upper()
                if up.startswith("*NODE"):
                    kind = "n"
                elif up.startswith("*ELEMENT"):
                    kind = "e"
                    cur = dict(type=re.search(r"TYPE=([^,\s]+)", line, re.I).group(1).upper(),
                               elset=re.search(r"ELSET=([^,\s]+)", line, re.I).group(1), conn=[])
                    blocks.append(cur)
                else:
                    kind = None
                continue
            if kind == "n":
                a = line.split(",")
                nodes[int(a[0])] = (float(a[1]), float(a[2]), float(a[3]))
            elif kind == "e":
                cur["conn"].append([int(a) for a in line.replace(",", " ").split()][1:])
    return nodes, blocks


class Model:
    def __init__(self, vsp3=None, force_mesh=False, inputs_path=DEFAULT_INPUTS, force_build=False, cfg=None):
        self.defs = mesh(vsp3, force_mesh, inputs_path=inputs_path, force_build=force_build, cfg=cfg)
        self.materials = self.defs["materials"]
        self.properties = self.defs["properties"]
        xyz, shells, beams = [], [], []
        for s in self.defs["structures"]:
            nodes, blocks = parse_inp(s["inp"])
            ids = sorted(nodes)
            index = {n: k + len(xyz) for k, n in enumerate(ids)}
            xyz.extend(nodes[n] for n in ids)
            for b in blocks:
                beam = b["elset"].endswith("_CAP")
                pat = rf"EB(.*)_{re.escape(s['name'])}_\d+_\d+_CAP$" if beam else rf"E(.*)_{re.escape(s['name'])}_\d+$"
                m = re.match(pat, b["elset"])
                if not m:
                    raise SystemExit(f"unrecognised element set {b['elset']}")
                part = m.group(1)
                prop = s["parts"][part]["cap" if beam else "prop"]
                if prop is None:
                    raise SystemExit(f"{s['name']}:{part} has no {'cap ' if beam else ''}property")
                if b["type"] not in ("S6", "B32", "B32R"):
                    raise SystemExit(f"element type {b['type']} not supported (need high-order elements)")
                target = beams if beam else shells
                for c in b["conn"]:
                    target.append((s["name"], part, prop, [index[n] for n in c]))
        self.xyz = np.array(xyz, dtype=float)
        self.shell_struct = np.array([e[0] for e in shells], dtype=str)
        self.shell_part = np.array([e[1] for e in shells], dtype=str)
        self.shell_prop = np.array([e[2] for e in shells], dtype=str)
        self.shell_conn = np.array([e[3] for e in shells], dtype=int).reshape(-1, 6)
        self.beam_struct = np.array([e[0] for e in beams], dtype=str)
        self.beam_part = np.array([e[1] for e in beams], dtype=str)
        self.beam_prop = np.array([e[2] for e in beams], dtype=str)
        self.beam_conn = np.array([e[3] for e in beams], dtype=int).reshape(-1, 3)
        self._geometry()

    def _geometry(self):
        c = self.xyz[self.shell_conn[:, :3]]
        nrm = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        self.shell_area = 0.5 * np.linalg.norm(nrm, axis=1)
        self.shell_normal = nrm / np.maximum(2.0 * self.shell_area, 1e-30)[:, None]
        self.shell_centroid = c.mean(axis=1)
        am = {p: self.areal_mass(p) for p in set(self.shell_prop)}
        th = {p: self.thickness(p) for p in am}
        self.shell_thickness = np.array([th[p] for p in self.shell_prop], dtype=float)
        self.shell_mass = self.shell_area * np.array([am[p] for p in self.shell_prop], dtype=float)
        b = self.xyz[self.beam_conn]
        t = b[:, 2] - b[:, 0]
        self.beam_length = np.linalg.norm(t, axis=1)
        self.beam_dir = t / np.maximum(self.beam_length, 1e-30)[:, None]
        self.beam_centroid = b[:, 1]
        bm = {p: self.beam_area(p) * self.materials[self.properties[p]["material"]]["rho"] for p in set(self.beam_prop)}
        self.beam_mass = self.beam_length * np.array([bm[p] for p in self.beam_prop], dtype=float)

    def areal_mass(self, prop):
        return sum(t * self.materials[m]["rho"] for m, t, _ in self.properties[prop]["layers"])

    def thickness(self, prop):
        return sum(t for _, t, _ in self.properties[prop]["layers"])

    def beam_area(self, prop):
        p = self.properties[prop]
        d = p["dims"]
        if p["section"] == "RECT":
            return d[0] * d[1]
        if p["section"] == "CIRC":
            return np.pi * d[0] ** 2
        if p["section"] == "PIPE":
            return np.pi * (d[0] ** 2 - d[1] ** 2)
        if p["section"] == "BOX":
            return d[0] * d[1] - (d[0] - 2.0 * d[3]) * (d[1] - 2.0 * d[2])
        return p["area"]

    def element_groups(self):
        cache = {}
        def map_pairs(structs, parts):
            return np.array([cache.setdefault((s, p), part_group(s, p)) for s, p in zip(structs, parts)], dtype=str)
        return map_pairs(self.shell_struct, self.shell_part), map_pairs(self.beam_struct, self.beam_part)

    def nodal_mass(self):
        m = np.zeros(len(self.xyz))
        np.add.at(m, self.shell_conn[:, 3:], (self.shell_mass / 3.0)[:, None])
        if len(self.beam_conn):
            np.add.at(m, self.beam_conn[:, [0, 2]], (self.beam_mass / 6.0)[:, None])
            np.add.at(m, self.beam_conn[:, 1], self.beam_mass * 2.0 / 3.0)
        return m

    def nodes_of(self, struct=None, part=None, part_prefix=None, beams=False):
        sets = [(self.shell_struct, self.shell_part, self.shell_conn)]
        if beams and len(self.beam_conn):
            sets.append((self.beam_struct, self.beam_part, self.beam_conn))
        chunks = []
        for st, pt, conn in sets:
            sel = np.ones(len(conn), bool)
            if struct is not None:
                sel &= st == struct
            if part is not None:
                sel &= pt == part
            if part_prefix is not None:
                sel &= np.char.startswith(pt, part_prefix)
            if sel.any():
                chunks.append(conn[sel].ravel())
        return np.unique(np.concatenate(chunks)).astype(int) if chunks else np.empty(0, dtype=int)
