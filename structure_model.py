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
BUILD_VERSION = 1
MESH_VERSION = 2

_vsp = None

def vsp():
    global _vsp
    if _vsp is None:
        sys.path[:0] = [os.path.join(OPENVSP_PYTHON, d) for d in ("openvsp", "openvsp_config", "degen_geom", "utilities")]
        import openvsp # type: ignore
        openvsp.VSPCheckSetup()
        _vsp = openvsp
    return _vsp

def parms(cont):
    v = vsp()
    out = {}
    for p in v.FindContainerParmIDs(cont):
        out.setdefault(v.GetParmName(p), v.GetParmVal(p))
    return out

def set_parm(cont, name, value):
    v = vsp()
    for p in v.FindContainerParmIDs(cont):
        if v.GetParmName(p) == name:
            v.SetParmVal(p, value)
            return
    raise KeyError(f"{name} not in {cont}")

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
            props[pid] = dict(name=v.GetContainerName(pid), kind="shell", material=mat, layers=layers)
        else:
            xs = {v.FEA_XSEC_RECT: "RECT", v.FEA_XSEC_CIRC: "CIRC", v.FEA_XSEC_PIPE: "PIPE",
                  v.FEA_XSEC_BOX: "BOX"}.get(int(p["CrossSectType"]), "GENERAL")
            props[pid] = dict(name=v.GetContainerName(pid), kind="beam", material=mat, section=xs,
                              dims=[p[f"Dim{i}_FEM"] for i in range(1, 7)], area=p["CrossSecArea_FEM"])
    structs = []
    for sid in v.GetFeaStructIDVec():
        parts = {}
        for part in v.GetFeaPartIDVec(sid):
            pp = parms(part)
            parts[v.GetFeaPartName(part)] = dict(
                prop=props.get(v.GetFeaPartPropertyID(part), {}).get("name"),
                cap=props.get(v.GetFeaPartCapPropertyID(part), {}).get("name"),
                elements=int(pp.get("IncludedElements", -1)))
        structs.append(dict(name=v.GetFeaStructNameByID(sid), id=sid, geom=v.GetGeomName(v.GetFeaStructParentGeomID(sid)),
                            parts=parts))
    return dict(materials=mats, properties={p["name"]: p for p in props.values()}, structures=structs)

def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def ensure_built(inputs_path=DEFAULT_INPUTS, out_path=DEFAULT_VSP3, force=False, model_override=None):
    import build_structure as bs
    cfg = bs.load_inputs(inputs_path)
    model_path = os.path.abspath(model_override) if model_override else cfg["_model_path"]
    if not os.path.isfile(model_path):
        raise SystemExit(f"OML model file not found: {model_path}")
    out_path = os.path.abspath(out_path)
    manifest = os.path.join(os.path.dirname(out_path), "build_manifest.json")
    key = f"{file_md5(inputs_path)}-{file_md5(model_path)}-{BUILD_VERSION}"
    if not force and os.path.isfile(out_path) and os.path.isfile(manifest):
        m = json.load(open(manifest))
        if m.get("key") == key and os.path.abspath(m.get("out", "")) == out_path:
            return out_path
    bs.build(inputs_path, out_path, model_override=model_override)
    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    json.dump(dict(key=key, inputs=os.path.abspath(inputs_path), model=model_path, out=out_path),
              open(manifest, "w"), indent=1)
    return out_path


def mesh(vsp3=None, force=False, inputs_path=DEFAULT_INPUTS, force_build=False):
    if vsp3 is None:
        vsp3 = ensure_built(inputs_path, DEFAULT_VSP3, force=force_build)
    d = os.path.join(WORK, "mesh")
    manifest = os.path.join(d, "manifest.json")
    key = f"{file_md5(vsp3)}-{MESH_VERSION}"
    if not force and os.path.isfile(manifest):
        m = json.load(open(manifest))
        if m.get("key") == key and all(os.path.isfile(s["inp"]) for s in m["structures"]):
            return m
    os.makedirs(d, exist_ok=True)
    v = vsp()
    v.ClearVSPModel()
    v.ReadVSPFile(vsp3)
    veh = v.FindContainer("Vehicle", 0)
    set_parm(veh, "StructModelUnit", v.LEN_M)
    set_parm(veh, "StructUnit", v.SI_UNIT)
    defs = read_definitions()
    for s in defs["structures"]:
        g = v.GetFeaStructParentGeomID(s["id"])
        i = v.GetFeaStructIndex(s["id"])
        set_parm(s["id"], "HighOrderElementFlag", 1)
        set_parm(s["id"], "ConvertToQuadsFlag", 0)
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
    json.dump(defs, open(manifest, "w"), indent=1)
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
    def __init__(self, vsp3=None, force_mesh=False, inputs_path=DEFAULT_INPUTS, force_build=False):
        self.defs = mesh(vsp3, force_mesh, inputs_path=inputs_path, force_build=force_build)
        self.materials = self.defs["materials"]
        self.properties = self.defs["properties"]
        xyz, shells, beams = [], [], []
        for s in self.defs["structures"]:
            nodes, blocks = parse_inp(s["inp"])
            ids = np.array(sorted(nodes))
            index = {n: k + len(xyz) for k, n in enumerate(ids)}
            xyz.extend(nodes[n] for n in ids)
            for b in blocks:
                beam = b["elset"].endswith("_CAP")
                if beam:
                    m = re.match(rf"EB(.*)_{re.escape(s['name'])}_\d+_\d+_CAP$", b["elset"])
                else:
                    m = re.match(rf"E(.*)_{re.escape(s['name'])}_\d+$", b["elset"])
                if not m:
                    raise SystemExit(f"unrecognised element set {b['elset']}")
                part = m.group(1)
                prop = s["parts"][part]["cap" if beam else "prop"]
                if prop is None:
                    raise SystemExit(f"{s['name']}:{part} has no {'cap ' if beam else ''}property")
                if b["type"] not in ("S6", "B32", "B32R"):
                    raise SystemExit(f"element type {b['type']} not supported (need high-order elements)")
                for c in b["conn"]:
                    (beams if beam else shells).append((s["name"], part, prop, [index[n] for n in c]))
        self.xyz = np.array(xyz)
        self.shell_struct = np.array([e[0] for e in shells])
        self.shell_part = np.array([e[1] for e in shells])
        self.shell_prop = np.array([e[2] for e in shells])
        self.shell_conn = np.array([e[3] for e in shells], dtype=int).reshape(-1, 6)
        self.beam_struct = np.array([e[0] for e in beams])
        self.beam_part = np.array([e[1] for e in beams])
        self.beam_prop = np.array([e[2] for e in beams])
        self.beam_conn = np.array([e[3] for e in beams], dtype=int).reshape(-1, 3)
        self._geometry()

    def _geometry(self):
        c = self.xyz[self.shell_conn[:, :3]]
        nrm = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        self.shell_area = 0.5 * np.linalg.norm(nrm, axis=1)
        self.shell_normal = nrm / np.maximum(2.0 * self.shell_area, 1e-30)[:, None]
        self.shell_centroid = c.mean(axis=1)
        self.shell_areal_mass = np.array([self.areal_mass(p) for p in self.shell_prop])
        self.shell_mass = self.shell_area * self.shell_areal_mass
        b = self.xyz[self.beam_conn]
        t = b[:, 2] - b[:, 0]
        self.beam_length = np.linalg.norm(t, axis=1)
        self.beam_dir = t / np.maximum(self.beam_length, 1e-30)[:, None]
        self.beam_centroid = b[:, 1] if len(b) else np.zeros((0, 3))
        self.beam_mass = self.beam_length * np.array([self.beam_area(p) * self.materials[self.properties[p]["material"]]["rho"]
                                                      for p in self.beam_prop])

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

    def nodal_mass(self):
        m = np.zeros(len(self.xyz))
        np.add.at(m, self.shell_conn[:, 3:], (self.shell_mass / 3.0)[:, None] * np.ones((1, 3)))
        if len(self.beam_conn):
            np.add.at(m, self.beam_conn[:, [0, 2]], (self.beam_mass / 6.0)[:, None] * np.ones((1, 2)))
            np.add.at(m, self.beam_conn[:, 1], self.beam_mass * 2.0 / 3.0)
        return m

    def nodes_of(self, struct=None, part_prefix=None, beams=False):
        sel = np.ones(len(self.shell_conn), bool)
        if struct is not None:
            sel &= self.shell_struct == struct
        if part_prefix is not None:
            sel &= np.char.startswith(self.shell_part.astype(str), part_prefix)
        out = set(self.shell_conn[sel].ravel())
        if beams and len(self.beam_conn):
            sb = np.ones(len(self.beam_conn), bool)
            if struct is not None:
                sb &= self.beam_struct == struct
            if part_prefix is not None:
                sb &= np.char.startswith(self.beam_part.astype(str), part_prefix)
            out |= set(self.beam_conn[sb].ravel())
        return np.array(sorted(out), dtype=int)

def part_group(struct, part):
    base = re.sub(r"(_[xyz]m?[\d.]+|_m?[\d.]+deg)$", "", part)
    return f"{struct.replace('_Structure', '')}:{base}"