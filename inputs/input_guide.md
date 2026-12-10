# `inputs.json` Reference Guide

This tool takes two inputs in `inputs/`:

1. An OML-only OpenVSP geometry file (`inputs/model.vsp3`).
2. `inputs/inputs.json`, which defines the flight conditions, aircraft parameters, body mapping, materials, structural cross-sections, and internal structure for each body.

`build_structure.py` reads `inputs/inputs.json` and the OML `.vsp3`, builds all OpenVSP FEA materials, properties, structures, ribs, spars, bulkheads, frames, longerons, trims, and cutouts, and writes the structural model to `work/model_structure.vsp3`.

---

## Units Convention

All units are explicit in key names so there are no hidden conversions:

| Quantity | Unit | Key suffix / examples |
| --- | --- | --- |
| Aircraft coordinates, spans, lengths, mesh sizes, altitude | meters (`m`) | `_m` (`cg_x_m`, `pos_m`, `x_m`, `base_len_m`, `altitude_m`) |
| Reference area | square meters (`m²`) | `_m2` (`S_ref_m2`) |
| Ply thickness, sheet thickness, beam cross-section dimensions | millimeters (`mm`) | `_mm` (`t_mm`, `height_mm`, `width_mm`, `wall_mm`) |
| Mass | kilograms (`kg`) | `_kg` (`mtow_kg`) |
| Density | `kg/m³` | `_kg_m3` (`rho_kg_m3`) |
| Elastic moduli & strength allowables | megapascals (`MPa`) | `_MPa` (`E_MPa`, `E1_MPa`, `G12_MPa`, `Xt_MPa`, `S_MPa`) |
| Angles | degrees (`deg`) | `_deg` (`angle_deg`, `alpha_max_deg`, `angles_deg`) |
| Normalized span / chord / fuselage station | dimensionless `0.0–1.0` | `eta`, `x_over_c`, `x_frac`, `chord_frac` |

---

## Top-Level Sections

```json
{
  "model": "model.vsp3",
  "aircraft": {},
  "loads": {},
  "flight_conditions": [],
  "bodies": {},
  "materials": {},
  "sections": {},
  "structures": {}
}
```

### 1. `model`

Path to the OML-only OpenVSP `.vsp3` file (relative to `inputs.json`, or absolute). Any existing FEA structures or custom materials/properties inside the file are cleared before building, so the output is always reproducible.

---

### 2. `aircraft`

| Field | Required | Description |
| --- | --- | --- |
| `mtow_kg` | Yes | Maximum takeoff weight in `kg`. Non-structural mass (`mtow_kg - structural_mass`) is distributed across fuselage bulkheads/frames to achieve `cg_x_m`. |
| `cg_x_m` | Yes | Target aircraft longitudinal CG coordinate (global `x` in `m`). |
| `reference` | Optional | Aerodynamic reference values for VSPAERO: `S_ref_m2`, `c_ref_m`, `b_ref_m`. Any field set to `null` (or if `reference` is omitted) is automatically computed from the main `wing` geometry. |

---

### 3. `loads`

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `load_factors` | Yes | — | List of limit load factors `n` to evaluate at every flight condition (e.g. `[6.0, -3.0]` for an aerobatic/supersonic UAV, or `[2.5, -1.0]` for a transport aircraft). |
| `fos` | Yes | — | Factor of safety from limit to ultimate load (typically `1.5`). |
| `alpha_max_deg` | Yes | — | Maximum ±angle of attack in degrees for trim and stall-line capping on the V-n diagram. |
| `alpha_start_deg` | Optional | `[0.0, 2.0]` | Two starting angles of attack (deg) used by the secant trim solver. |
| `roll` | Optional | `null` | Asymmetric rolling maneuver using an `SS_CONTROL` subsurface (`elevon`, `aileron`, `elevator`, or `rudder`) in `model.vsp3`: `{ "surface": "elevon", "load_factors": [0.0, 4.0], "deflection_deg": 15.0 }` or `"deflection_schedule": [[mach, deg], ...]`. |
| `pitch_check` | Optional | `null` | Longitudinal pitch-check maneuver using an `SS_CONTROL` subsurface: `{ "surface": "elevon", "deflection_max_deg": 25.0, "cases": [{ "name": "pitch_up", "n": 1.0, "q_dot_rad_s2": 10.0 }] }` (each case accepts `q_dot_rad_s2` or fixed `deflection_deg`). |
| `sideslip` | Optional | `null` | Lateral sideslip / yaw maneuver for fixed vertical tails (no rudder): `{ "load_factors": [1.0], "gust_eas_m_s": 15.24, "beta_max_deg": 15.0 }`, or constant `"beta_deg": 10.0`, or `"beta_schedule": [[mach, deg], ...]`. |

---

### 4. `flight_conditions`

List of Mach and ISA altitude points to analyze (replaces `input.csv`):

```json
{
  "flight_conditions": [
    { "mach": 0.3, "altitude_m": 0 },
    { "mach": 0.8, "altitude_m": 10000 }
  ]
}
```

Each flight condition is run for every load factor in `loads.load_factors`.

---

### 5. `bodies`

Maps logical body IDs to the exact OpenVSP **Geom names** inside `model.vsp3`. Any body set to `null` (or omitted) is excluded. Non-structural OML geoms in `model.vsp3` (inlets, cowls, pods, ducts, etc.) are simply left out of `bodies` and ignored.

```json
{
  "bodies": {
    "fuselage": { "geom": "Fuselage", "type": "fuselage", "aero": false, "attach_to": null },
    "wing":     { "geom": "Wing",     "type": "wing",     "aero": true,  "attach_to": "fuselage" },
    "htail":    { "geom": "HTail",    "type": "htail",    "aero": true,  "attach_to": "fuselage" },
    "vtail":    { "geom": "VTail",    "type": "vtail",    "aero": false, "attach_to": "fuselage" }
  }
}
```

| Field | Required | Allowed values / Description |
| --- | --- | --- |
| `geom` | Yes | Exact Geom name in `model.vsp3` (case-sensitive). |
| `type` | Yes | `"fuselage"`, `"wing"`, `"htail"`, `"vtail"`, `"canard"`, `"boom"`, or `"pod"`. Determines whether the body uses lifting-surface structure (`wing`/`htail`/`vtail`/`canard`) or fuselage-style structure (`fuselage`/`boom`/`pod`). |
| `aero` | Optional | `true` / `false` (default: `true` for `wing`/`htail`/`canard`, `false` for `fuselage`/`vtail`/`boom`/`pod`). Controls whether VSPAERO includes this geom in its lifting set and maps panel loads onto it. Set `false` on supersonic vertical tails where VSPAERO returns NaN. |
| `attach_to` | Optional | Key of another body in `bodies` to which this body's root is tied in FEA (e.g. `"fuselage"`, or `"vtail"` for a T-tail), or `null` for the primary body / standalone flying wing. |

#### Configuration examples

- **Wing + Fuselage only (2 bodies):** define `fuselage` and `wing`; set `htail: null`, `vtail: null`.
- **Tailless + Fin (3 bodies):** define `fuselage`, `wing`, `vtail`; set `htail: null`.
- **Conventional (4 bodies):** define `fuselage`, `wing`, `htail`, `vtail`.
- **T-Tail:** set `htail.attach_to = "vtail"` and `vtail.attach_to = "fuselage"`.
- **Canard aircraft:** add `"canard": { "geom": "Canard", "type": "canard", "aero": true, "attach_to": "fuselage" }`.
- **Flying wing:** define only `"wing"` with `"attach_to": null`.

---

### 6. `materials`

Defines all elastic properties (written into OpenVSP / CalculiX) and failure allowables (used during FEA post-processing).

#### Isotropic material (metals, foams, pultruded/isotropic beams)

```json
{
  "Al_7075_T6": {
    "type": "isotropic",
    "rho_kg_m3": 2810,
    "E_MPa": 71700,
    "nu": 0.33,
    "failure": { "criterion": "von_mises", "Xt_MPa": 503, "Xc_MPa": 503 }
  }
}
```

#### Orthotropic material (woven or UD composite plies)

```json
{
  "CF_UD": {
    "type": "orthotropic",
    "rho_kg_m3": 1550,
    "E1_MPa": 125000, "E2_MPa": 8500, "E3_MPa": 8500,
    "G12_MPa": 4500, "G13_MPa": 4500, "G23_MPa": 3000,
    "nu12": 0.30, "nu13": 0.30, "nu23": 0.45,
    "failure": { "criterion": "tsai_wu", "Xt_MPa": 2000, "Xc_MPa": 1200, "Yt_MPa": 50, "Yc_MPa": 200, "S_MPa": 80 }
  }
}
```

> Out-of-plane orthotropic properties (`E3_MPa`, `G13_MPa`, `G23_MPa`, `nu13`, `nu23`) default to transverse-isotropic equivalents (`E2_MPa`, `G12_MPa`, `nu12`) if omitted.

#### Supported `failure.criterion` values

| Criterion | Typical use | Required strength keys (`MPa`) |
| --- | --- | --- |
| `"tsai_wu"` | Composite woven / UD plies | `Xt_MPa`, `Xc_MPa`, `Yt_MPa`, `Yc_MPa`, `S_MPa` |
| `"core"` | Sandwich foam / honeycomb cores | `Xt_MPa`, `Xc_MPa`, `S_MPa` (checks transverse shear and in-plane tension/compression) |
| `"von_mises"` | Isotropic metals / sheets | `Xt_MPa`, `Xc_MPa` (or single `Sy_MPa`) |
| `"axial"` | Beam caps, frames, longerons | `Xt_MPa`, `Xc_MPa` |

---

### 7. `sections` (Cross-Section Types & Layups)

Reusable structural properties assigned to skins, spars, ribs, bulkheads, frames, and longerons. Every structural part simply assigns `"section": "<name>"`, and the section's `kind` automatically determines whether OpenVSP creates shell elements, beam elements, or shell webs + upper/lower beam caps.

#### A. Single-layer shell (`"kind": "shell"`)

Solid isotropic sheet (e.g. aluminum skin, solid metal web, rib, or bulkhead).

```json
{
  "Al_Sheet_1mm": {
    "kind": "shell",
    "material": "Al_7075_T6",
    "t_mm": 1.0
  }
}
```

#### B. Composite laminate / sandwich (`"kind": "laminate"`)

Ordered stack of plies (and optional foam/honeycomb core). Used for composite skins, solid-laminate webs, sandwich spars/ribs, and bulkheads.

```json
{
  "Wing_Rib": {
    "kind": "laminate",
    "plies": [
      { "material": "CF_Woven",    "t_mm": 0.22, "angle_deg": 45 },
      { "material": "Foam_PMI_71", "t_mm": 3.00, "angle_deg": 0 },
      { "material": "CF_Woven",    "t_mm": 0.22, "angle_deg": 45 }
    ]
  }
}
```

- `angle_deg` is optional (defaults to `0.0`).

#### C. Built-up I-beam / C-channel (`"kind": "i_beam"` or `"kind": "c_channel"`)

Models a full-depth spar, rib, or bulkhead with a **shell shear web** (`web`, referencing a `shell` or `laminate` section) plus **upper and lower flange caps** (`cap`, referencing a `beam` section) placed automatically along the intersections with the upper and lower skins. The spar/rib depth follows the local airfoil thickness automatically.

```json
{
  "Main_Spar_IBeam": {
    "kind": "i_beam",
    "web": "Wing_Spar_Web",
    "cap": "Spar_Cap_UD"
  }
}
```

`c_channel` uses the same `web` + `cap` format (thin-walled flange-and-web idealization).

#### D. Beam cross-sections (`"kind": "beam"`)

Used as caps inside `i_beam`/`c_channel` sections, or assigned directly to beam-only parts (fuselage frames, longerons, cap-only ribs/spars).

Orientation convention: `height_mm` (`Dim1`) is normal to the skin (radial/depth direction), and `width_mm` (`Dim2`) is tangent to the skin (flange/circumferential direction).

| `shape` | Description | Dimension fields (`mm`) |
| --- | --- | --- |
| `"rect"` | Solid rectangular bar / cap / strip | `height_mm`, `width_mm` |
| `"circ"` | Solid circular rod | `radius_mm` |
| `"pipe"` | Hollow circular tube | `outer_radius_mm`, `wall_mm` |
| `"box"` | Hollow rectangular box | `height_mm`, `width_mm`, and either uniform `wall_mm` or separate `t_flange_mm` & `t_web_mm` |

Examples:

```json
{
  "Longeron":   { "kind": "beam", "shape": "rect", "material": "CF_Pultruded", "height_mm": 6.0,  "width_mm": 3.0 },
  "Tube_Cap":   { "kind": "beam", "shape": "pipe", "material": "CF_Pultruded", "outer_radius_mm": 8.0, "wall_mm": 1.5 },
  "Box_Frame":  { "kind": "beam", "shape": "box",  "material": "Al_7075_T6",   "height_mm": 15.0, "width_mm": 10.0, "t_flange_mm": 1.5, "t_web_mm": 1.5 },
  "Carbon_Rod": { "kind": "beam", "shape": "circ", "material": "CF_Pultruded", "radius_mm": 4.0 }
}
```

#### Summary: How section `kind` maps to OpenVSP FEA elements

| Assigned section `kind` | OpenVSP elements created | Typical usage |
| --- | --- | --- |
| `shell` / `laminate` | Shell elements only (`CreateBeamElements=0`) | Skins, sandwich spars/ribs, solid shear webs, bulkheads |
| `i_beam` / `c_channel` | Shell web + upper/lower beam caps (`CreateBeamElements=1, MarkDelShellElements=0`) | I-beam / C-channel spars and flanged ribs |
| `beam` | Beam elements only along skin intersection (`CreateBeamElements=1, MarkDelShellElements=1`) | Fuselage frames, longerons, cap-only ribs/spars |

> Note: You can also pass an optional `"cap": "<beam_section>"` override directly on any individual spar, rib, bulkhead, or frame that uses a `shell`/`laminate` section.

---

### 8. `structures`

Contains one entry per active (non-`null`) body declared in `bodies`.

#### Shared optional `mesh` block (any body)

Controls OpenVSP FEA triangulation density (high-order S6 shells and B32R beams are always enabled):

```json
{
  "mesh": {
    "base_len_m": 0.020,
    "min_len_m": 0.003,
    "max_gap_m": 0.001,
    "grow_ratio": 1.3
  }
}
```

If omitted, defaults are automatically scaled from the body's bounding box (`base_len_m ≈ 3%` of body length/span).

---

#### A. Lifting Surface Structure (`wing`, `htail`, `vtail`, `canard`)

```json
{
  "wing": {
    "mesh": { "base_len_m": 0.020, "min_len_m": 0.003, "max_gap_m": 0.001, "grow_ratio": 1.3 },
    "skin": "Wing_Skin_4ply",
    "remove_root_cap": false,
    "remove_tip_cap": false,
    "root_trim": "auto",
    "cutouts": [
      { "name": "Elevon_Cutout", "eta_start": 0.433, "eta_end": 0.939, "chord_frac": 0.25, "edge": "trailing" }
    ],
    "spars": [],
    "ribs": {}
  }
}
```

- **`skin`** *(required)*: name of a `shell` or `laminate` section.
- **`remove_root_cap` / `remove_tip_cap`** *(optional, default `false`)*: removes OpenVSP's root/tip closing skin caps.
- **`root_trim`** *(optional, default `null`)*: trims away the portion of the wing/tail buried inside its `attach_to` body (creates an OpenVSP `Fuselage_Cut` subsurface):
  - `"auto"`: automatically detects where the lifting surface exits its `attach_to` body.
  - `{ "pos_m": 0.070 }`: trim inboard of span position `0.070 m` (`y` for horizontal surfaces, `z` for vertical tails).
  - `{ "eta": 0.275 }`: trim inboard of normalized semispan `eta = 0.275`.
  - `null`: no root trim.
- **`cutouts`** *(optional list)*: deletes skin in control-surface regions (`SS_CONTROL` subsurface):
  - `name`: subsurface name (e.g. `"Aileron_Cutout"`, `"Elevon_Cutout"`, `"Rudder_Cutout"`).
  - `eta_start`, `eta_end`: normalized span range (`0.0–1.0`).
  - `chord_frac` (or separate `chord_frac_start` & `chord_frac_end`): chord fraction removed (`0.25` = aft 25% of chord).
  - `edge`: `"trailing"` (default) or `"leading"`.

##### Spars (`spars`)

Optional list built as OpenVSP `FEA_POLY_SPAR` parts (follows multi-section, kinked, and blended wings accurately). Each spar supports an optional `"cap": "<beam_section>"` override, and can be specified in three ways:

1. **Constant `% chord`** (simplest — optional `eta_start` defaults to `root_trim` eta or `0.0`, `eta_end` defaults to `1.0`):

   ```json
   { "name": "Front_Spar", "x_over_c": 0.25, "section": "Main_Spar_IBeam" }
   ```

2. **Linearly varying `% chord`** (swept/tapered spar):

   ```json
   { "name": "Rear_Spar", "x_over_c_start": 0.65, "x_over_c_end": 0.75, "eta_start": 0.12, "eta_end": 0.95, "section": "Wing_Spar_Heavy" }
   ```

3. **Multi-point polyline** (kinked/cranked spar — each point is `[eta, x_over_c]`):

   ```json
   { "name": "Kinked_Spar", "points": [[0.126, 0.68], [0.367, 0.77], [0.424, 0.75]], "section": "Wing_Spar_Heavy" }
   ```

##### Ribs (`ribs`)

Optional object specifying a default `section` plus either **uniform spacing**, **explicit stations**, or both.

1. **Uniform spacing** (you can also use `pos_start_m` / `pos_end_m` instead of `eta_start` / `eta_end`; defaults are `root_trim` to `0.95`):

   ```json
   {
     "ribs": {
       "section": "Wing_Rib",
       "count": 8,
       "eta_start": 0.15,
       "eta_end": 0.95
     }
   }
   ```

2. **Explicit stations** (full per-rib control):

   ```json
   {
     "ribs": {
       "section": "Wing_Rib_Heavy",
       "stations": [
         { "pos_m": 0.070, "section": "Root_Rib_Heavy" },
         { "eta": 0.35 },
         { "pos_m": 0.310, "x_over_c_end": 0.75 },
         { "eta": 0.80, "x_over_c_start": 0.20, "x_over_c_end": 0.75 }
       ]
     }
   }
   ```

Each rib station accepts:

- `pos_m` (absolute span coordinate in `m`) **or** `eta` (`0.0–1.0`).
- Optional `name` (auto-named `Rib_y0.140` / `Rib_z0.130` if omitted).
- Optional `section` / `cap` override.
- Optional `x_over_c_start` / `x_over_c_end` (creates a partial-chord rib, e.g. stopping at a hinge line or between two spars).
- Optional `angle_deg` (rotated/swept rib angle in degrees; full-chord ribs only).

---

#### B. Fuselage / Body Structure (`fuselage`, `boom`, `pod`)

```json
{
  "fuselage": {
    "mesh": { "base_len_m": 0.030, "min_len_m": 0.004, "max_gap_m": 0.0015, "grow_ratio": 1.3 },
    "skin": "Fuse_Skin",
    "remove_nose_cap": false,
    "remove_tail_cap": true,
    "bulkheads": { "section": "Bulkhead", "stations": [{ "x_m": 0.05 }, { "x_frac": 0.50 }] },
    "frames":    { "section": "Frame",    "count": 6, "x_frac_start": 0.65, "x_frac_end": 0.96 },
    "longerons": { "section": "Longeron", "angles_deg": [0, 45, 90, 135] }
  }
}
```

- **`skin`** *(required)*: name of a `shell` or `laminate` section.
- **`remove_nose_cap` / `remove_tail_cap`** *(optional, default `false` / `false`)*: removes OpenVSP's front/aft fuselage end caps (set `remove_tail_cap: true` for an open engine exhaust or open tailcone).
- **`bulkheads`** *(optional)*: full-cross-section transverse YZ shear walls (typically a `shell`, `laminate`, or `i_beam`/`c_channel` section). Supports:
  - Uniform spacing: `count`, plus `x_frac_start` / `x_frac_end` (`0.0` = nose, `1.0` = tail) or `x_start_m` / `x_end_m` (global aircraft X in `m`).
  - Explicit `stations`: list of `{ "x_m": ... }` (global aircraft X) or `{ "x_frac": ... }` (`0.0–1.0`), with optional per-station `name`, `section`, `cap`.
- **`frames`** *(optional)*: transverse YZ circumferential ring frames (typically a `beam` section). Uses the exact same uniform / `stations` format as `bulkheads`.
  - Both `bulkheads` and `frames` automatically act as non-structural mass-carrying stations during FEA inertia relief.
- **`longerons`** *(optional)*: longitudinal beams running along the fuselage skin:
  - `section`: beam section name.
  - `angles_deg`: list of slice plane angles in degrees around the X axis (`0` = vertical plane giving top + bottom longerons, `90` = horizontal plane giving left + right longerons, `45` / `135` = diagonal pairs). Each plane creates **2 opposite longerons** (`[0, 45, 90, 135]` → 8 longerons).
  - Alternative shorthand: `"count": 8` (must be even; automatically generates `count / 2` evenly spaced planes from `0°` to `180°`).
  - Optional `center_offset_m`: small offset from exact fuselage centerline to avoid OpenVSP's `y = 0` / `z = 0` NURBS surface seam (auto-computed as ~2% of fuselage half-width if omitted).

---

## Minimal Example: Conventional Aluminum Aircraft

Below is a compact complete example for a conventional 4-body metal airplane using uniform rib/frame spacing, I-beam spars, and auto root trimming:

```json
{
  "model": "model.vsp3",
  "aircraft": { "mtow_kg": 45.0, "cg_x_m": 1.10 },
  "loads": { "load_factors": [4.4, -1.76], "fos": 1.5, "alpha_max_deg": 14.0 },
  "flight_conditions": [
    { "mach": 0.15, "altitude_m": 0 },
    { "mach": 0.30, "altitude_m": 3000 }
  ],
  "bodies": {
    "fuselage": { "geom": "Fuselage", "type": "fuselage", "aero": false, "attach_to": null },
    "wing":     { "geom": "MainWing", "type": "wing",     "aero": true,  "attach_to": "fuselage" },
    "htail":    { "geom": "HStab",    "type": "htail",    "aero": true,  "attach_to": "fuselage" },
    "vtail":    { "geom": "VStab",    "type": "vtail",    "aero": false, "attach_to": "fuselage" }
  },
  "materials": {
    "Al_7075": {
      "type": "isotropic", "rho_kg_m3": 2810, "E_MPa": 71700, "nu": 0.33,
      "failure": { "criterion": "von_mises", "Xt_MPa": 503, "Xc_MPa": 503 }
    }
  },
  "sections": {
    "Skin_1mm":   { "kind": "shell",  "material": "Al_7075", "t_mm": 1.0 },
    "Web_1.5mm":  { "kind": "shell",  "material": "Al_7075", "t_mm": 1.5 },
    "Cap_Rect":   { "kind": "beam",   "shape": "rect", "material": "Al_7075", "height_mm": 4.0, "width_mm": 16.0 },
    "Spar_IBeam": { "kind": "i_beam", "web": "Web_1.5mm", "cap": "Cap_Rect" },
    "Frame_Box":  { "kind": "beam",   "shape": "box",  "material": "Al_7075", "height_mm": 18.0, "width_mm": 12.0, "wall_mm": 1.5 },
    "Stringer":   { "kind": "beam",   "shape": "rect", "material": "Al_7075", "height_mm": 8.0,  "width_mm": 3.0 }
  },
  "structures": {
    "fuselage": {
      "skin": "Skin_1mm",
      "bulkheads": { "section": "Web_1.5mm", "stations": [{ "x_frac": 0.15 }, { "x_frac": 0.45 }] },
      "frames":    { "section": "Frame_Box", "count": 6, "x_frac_start": 0.55, "x_frac_end": 0.95 },
      "longerons": { "section": "Stringer",  "count": 8 }
    },
    "wing": {
      "skin": "Skin_1mm",
      "root_trim": "auto",
      "spars": [
        { "name": "Front_Spar", "x_over_c": 0.25, "section": "Spar_IBeam" },
        { "name": "Rear_Spar",  "x_over_c": 0.65, "section": "Web_1.5mm" }
      ],
      "ribs": { "section": "Skin_1mm", "count": 10 }
    },
    "htail": {
      "skin": "Skin_1mm",
      "root_trim": "auto",
      "spars": [{ "name": "HTail_Spar", "x_over_c": 0.35, "section": "Spar_IBeam" }],
      "ribs":  { "section": "Skin_1mm", "count": 5 }
    },
    "vtail": {
      "skin": "Skin_1mm",
      "root_trim": "auto",
      "spars": [{ "name": "VTail_Spar", "x_over_c": 0.35, "section": "Web_1.5mm" }],
      "ribs":  { "section": "Skin_1mm", "count": 4 }
    }
  }
}
```

---

## Running `build_structure.py`

```text
py -3.13 build_structure.py [--inputs inputs/inputs.json] [--model inputs/model.vsp3] [--out work/model_structure.vsp3]
```

- `--inputs`: path to JSON config (default: `inputs/inputs.json`).
- `--model`: optional override for the OML `.vsp3` path in `inputs/inputs.json`.
- `--out`: optional override for the output structural `.vsp3` (default: `work/model_structure.vsp3`).
