# Structural Design

## Files

- `inputs/model.vsp3`: OML-only OpenVSP geometry of the aircraft (no FEA structures or custom materials required).
- `inputs/inputs.json`: configuration defining flight conditions (Mach and altitude), aircraft mass/CG/reference geometry, limit load factors, body-to-geom mapping (fuselage, wing, htail, vtail, etc.), materials and allowables, shell/laminate/beam/rib/spar cross-sections, and internal structure layout. See `inputs/input_guide.md` for full documentation.
- `build_structure.py`: reads `inputs/model.vsp3` and `inputs/inputs.json`, builds all OpenVSP FEA materials, properties, structures, spars, ribs, bulkheads, frames, longerons, root trims, and cutouts, and writes `work/model_structure.vsp3` (automatically invoked when `inputs/inputs.json` or `inputs/model.vsp3` changes).
- `structure_model.py`: shared mesh/model layer. Meshes every FEA structure in OpenVSP using high-order S6 shells and B32R beams (cached in `work/mesh/`), merges the meshes, and computes element areas, masses, and lumped nodal masses.
- `maneuvers/`: maneuver definitions (`balance.py`, `roll.py`, `pitch_check.py`, `sideslip.py`) that generate flight cases and trim AoA / control surface deflections.
- `analysis/`: modular pipeline stages (`config.py`, `aero.py`, `fe_model.py`, `calculix.py`, `postprocess.py`) handling flight conditions, VSPAERO execution, FE ties/slivers/inertia relief, CalculiX solving & failure criteria, and reporting/plotting.
- `mass_properties.py`: structural mass, CG and inertia from `inputs/inputs.json`, with breakdowns by structure, part type, part, material, and layup/beam section. Writes `results/mass_properties.txt`.
- `structural_run.py`: CLI orchestrator that builds/meshes the structure, runs VSPAERO loads across configured maneuvers, solves CalculiX FEA, and writes reports/plots.

Python 3.13 is required, because OpenVSP 3.57.1 does not load under 3.14. Run from this folder:

```text
py -3.13 build_structure.py [--inputs inputs/inputs.json] [--model inputs/model.vsp3] [--out work/model_structure.vsp3]
py -3.13 mass_properties.py [--inputs inputs/inputs.json] [--mtow 20] [--rebuild] [--remesh]
py -3.13 structural_run.py [--inputs inputs/inputs.json] [--cases all|M1.2|M1.2_n+6_h11|sym|roll|pitch|yaw,...]
                           [--fos 1.5] [--mtow 20] [--cg-x 0.755] [--jobs 3] [--threads 4]
                           [--plots critical|all|none] [--aero-only] [--rebuild] [--rerun-aero] [--rerun-fea] [--remesh]
```

Both `mass_properties.py` and `structural_run.py` automatically rebuild `work/model_structure.vsp3` and re-mesh whenever `inputs/inputs.json` or `inputs/model.vsp3` changes. `--cases` accepts `all` or comma-separated case names, `M<mach>` filters, or maneuver names/aliases (`balance`/`sym`, `roll`, `pitch_check`/`pitch`). Results are cached by case (`M<Mach>_<maneuver>_h<altitude km>`); VSPAERO points are cached per alpha and control deflection in `work/vspaero/`.

## Method

1. **Structure build.** `build_structure.py` loads the OML geometry from `inputs/model.vsp3` and constructs all materials, laminates, beam cross-sections (`rect`, `circ`, `pipe`, `box`), built-up `i_beam`/`c_channel` profiles, and body structures (lifting-surface spars, ribs, root trims, cutouts; fuselage bulkheads, frames, longerons) declared in `inputs/inputs.json`.
2. **Aero loads.** VSPAERO VLM runs on every body marked `"aero": true` in `inputs/inputs.json` (e.g. wing only for supersonic cases where fins return NaN, or wing + htail for conventional aircraft), at each Mach/altitude condition (ISA, Reynolds number from `aircraft.reference.c_ref_m`, auto-computed from the main wing if omitted).
   - Limit load factors come from `loads.load_factors` in `inputs/inputs.json` (e.g. `[6.0, -3.0]`). For each, alpha is found by secant iteration from `loads.alpha_start_deg` until `n_limit = Fz / W` is within `N_TOL` (0.01).
   - Optional `loads.roll` and `loads.pitch_check` maneuvers deflect pre-existing OpenVSP `SS_CONTROL` subsurfaces (`elevon`, `aileron`, `elevator`, or `rudder`), trimming alpha for `roll` and solving coupled `(alpha, deflection)` via Broyden iteration for `pitch_check` (`q_dot_rad_s2` targets), with linear superposition fallback if large control deflections fail in VSPAERO.
   - Alpha is capped at ±`loads.alpha_max_deg`. Where the limit cannot be reached at the cap (low q), the case runs at the cap and is flagged `alpha_capped`.
   - When a supersonic point gives NaN, the run retries with Mach nudged ±0.03, ±0.06 or ±0.1. The Mach actually used is reported as `vspaero_mach`.
   - Panel forces are F = −ΔCp·q·A·n, read from `aero.fem2d`.
3. **Mapping.** Each panel force is mapped to the 6 nearest skin nodes in plan view by inverse-distance weighting across the active aero bodies (and onto the fuselage skin inboard of each surface's root trim). Total force is conserved exactly. All aero loads are multiplied by `loads.fos`.
4. **Mass and inertia relief.**
   - Non-structural mass (`aircraft.mtow_kg` minus structural mass) is distributed over bulkhead and frame stations on the primary body (or ribs on a flying wing) with a linear weighting that puts the aircraft CG at `aircraft.cg_x_m`.
   - Rigid-body linear and angular accelerations are solved from the aero force and moment and the 3×3 inertia tensor; the resulting D'Alembert nodal loads balance the aero loads exactly.
   - A 3-2-1 statically determinate support removes rigid-body motion; support reactions are reported and should be near zero.
5. **CalculiX model.**
   - Composite `*SHELL SECTION`s are built per laminate/sheet, ply by ply, with orientations: ply 0° along the projected global x axis, or global y on surfaces facing x.
   - Beams support `*BEAM SECTION` with `RECT`, `CIRC`, `PIPE`, and `BOX` cross-sections, with `Dim1` (`height_mm`) oriented normal to the skin (radial on fuselages, vertical on horizontal wings/tails, lateral on vertical tails).
   - Child body root nodes are tied to their `attach_to` parent body skin using S6 quadratic shape functions (rigid-body invariant).
6. **Mesh clean-up.** OpenVSP gives sliver triangles where spars and ribs run out at the leading and trailing edges, which CalculiX rejects (nonpositive jacobian).
   - Curved-skin slivers are deleted and their free nodes constrained onto the opposite edge by quadratic interpolation.
   - Planar web parts get their exact plane normal through `*NORMAL`.
   - Shells shorter than 0.5 × their laminate thickness are left out of the failure assessment (drawn grey in plots and counted in `max_FI_raw`).
7. **Failure.** Material strength allowables and criteria are read from `materials.<name>.failure` in `inputs/inputs.json`:
   - `tsai_wu` (woven/UD plies): Tsai-Wu inverse strength ratio.
   - `core` (foam/honeycomb): worst of transverse shear/S, tension/Xt, and compression/Xc.
   - `von_mises` (isotropic shells): von Mises stress against allowable.
   - `axial` (beams): axial stress against Xt/Xc.
   - FI ≥ 1 means failure at ultimate load, since FoS is already applied.

## Outputs (`results/fea/`)

- `summary.txt` / `summary.csv`: per case, the trimmed alpha, n_limit, n_ult (n_limit × FoS from the inertia relief), loads, tip deflections, support reactions, and the maximum FI per part group. Also the critical case for each group.
- `failure_index_by_group.png`: maximum FI per part group across the cases.
- `vn_diagram.png`: limit n against equivalent airspeed. The envelope is the ±limit load factors, capped by the stall line (lift at ±`ALPHA_MAX` using the lowest-Mach VSPAERO lift slope) and closed at the highest q of the flight conditions. The analysed cases are plotted on it, coloured by max FI; alpha-capped cases are squares and FI ≥ 1 is ringed.
- `cases/<case>/`, for the 3 most critical cases (or all of them with `--plots all`):
  - top and side FI maps (webs and beams are drawn as lines);
  - displacement maps;
  - a `.vtu` for ParaView, with FI, FI_face, FI_core, U, applied loads, the group index (listed in `_groups.txt`) and an assessed flag.

## Limitations

- **Loads:** VSPAERO is linear (no shock or separation effects), and rudder deflection is not modelled (lateral fin loads come from sideslip $\beta$ when `vtail.aero` and `loads.sideslip` are enabled).
- **Not checked:** buckling of skins and webs, and joint and fastener strength. Stresses at the wing-fuselage ties are local and depend on how the joint is idealised.
