# Structural Design

## Files

- `inputs/model.vsp3`: OML-only OpenVSP geometry of the aircraft (no FEA structures or custom materials required).
- `inputs/inputs.json`: configuration defining flight conditions (Mach and altitude), aircraft mass/CG/reference geometry, limit load factors, body-to-geom mapping (fuselage, wing, htail, vtail, etc.), materials and allowables, shell/laminate/beam/rib/spar cross-sections, and internal structure layout. See `inputs/input_guide.md` for full documentation.
- `build_structure.py`: reads `inputs/model.vsp3` and `inputs/inputs.json`, builds all OpenVSP FEA materials, properties, structures, spars, ribs, bulkheads, frames, longerons, root trims, and cutouts, and writes `work/model_structure.vsp3`.
- `structure_model.py`: shared module. It meshes every FEA structure in the vsp3 with OpenVSP, using high-order S6 shells and B32R beams. Meshes are cached in `work/mesh/`. It also merges the meshes and works out element areas, masses and lumped nodal masses.
- `mass_properties.py`: structural mass, CG and inertia, with breakdowns by structure, part type, part, material and layup. Writes `results/mass_properties.txt`.
- `structural_run.py`: VSPAERO loads at the limit load factors and CalculiX FEA for each Mach/altitude flight condition.

Python 3.13 is required, because OpenVSP 3.57.1 does not load under 3.14. Run from this folder:

```text
py -3.13 build_structure.py [--inputs inputs/inputs.json] [--model inputs/model.vsp3] [--out work/model_structure.vsp3]
py -3.13 mass_properties.py [work/model_structure.vsp3] [--mtow 20]
py -3.13 structural_run.py [--vsp3 work/model_structure.vsp3] [--cases all|M1.2|M1.2_n+6_h11,...]
                           [--fos 1.5] [--mtow 20] [--cg-x 0.755] [--jobs 3] [--threads 4]
                           [--plots critical|all|none] [--aero-only] [--rerun-aero] [--rerun-fea] [--remesh]
```

Results are cached by case. A rerun only solves cases that are missing, or whose mesh, settings (FoS, MTOW, CG) or trimmed alpha changed. Case names are `M<Mach>_n<limit load factor>_h<altitude km>`; VSPAERO points are cached per alpha in `work/vspaero/M<Mach>_a<alpha>_h<km>/`.

## Method

1. **Aero loads.** VSPAERO VLM runs on the wing only, at each Mach/altitude of the CFD points (ISA, Reynolds number from the reference chord). With the fin included VSPAERO returns NaN when supersonic.
   - The limit load factors are `N_POS = +6` and `N_NEG = -3` at the top of `structural_run.py`. For each, alpha is found by secant iteration from 0° and 2° until n_limit = wing Fz / W is within `N_TOL` (0.01). VSPAERO is linear, so this takes one extra run per case.
   - Alpha is capped at ±`ALPHA_MAX` (12°, the highest CFD alpha). Where the limit cannot be reached at the cap (low q), the case runs at the cap and is flagged `alpha_capped`, so that point is stall-limited rather than at the full load factor.
   - When a supersonic point gives NaN, the run retries with Mach nudged ±0.03, ±0.06 or ±0.1. The Mach actually used is reported as `vspaero_mach`; M1.2 runs at 1.17.
   - Panel forces are F = −ΔCp·q·A·n, read from `aero.fem2d`.
2. **Mapping.** Each panel force is spread to the 6 nearest skin nodes in plan view by inverse-distance weighting. Wing skin takes panels with |y| ≥ 0.07; fuselage skin takes the panels inside the fuselage. Total force is conserved exactly. All aero loads are multiplied by the FoS (1.5).
3. **Mass and inertia relief.**
   - The non-structural mass (MTOW minus structure) is spread over the bulkhead and frame rings, with a linear weighting that puts the aircraft CG at `--cg-x`.
   - The rigid-body linear and angular accelerations are solved from the aero force and moment and the 3×3 inertia tensor. The resulting D'Alembert nodal loads balance the aero loads exactly.
   - A 3-2-1 statically determinate support removes rigid-body motion. Support reactions are reported, and should be near zero; they are about 1–10 N against 700–2500 N of applied lift.
4. **CalculiX model.**
   - Composite `*SHELL SECTION`s are built per laminate, ply by ply, with orientations: ply 0° along the projected global x axis, or global y on surfaces facing x.
   - Beams are `*BEAM SECTION RECT`, with the first dimension (Dim1) radial.
   - Wing-root and fin-root nodes are tied to the fuselage skin at their projection onto the nearest fuselage element, using S6 shape functions. This keeps the tie rigid-body invariant.
5. **Mesh clean-up.** OpenVSP gives sliver triangles where spars and ribs run out at the leading and trailing edges, which CalculiX rejects (nonpositive jacobian).
   - Curved-skin slivers are deleted. Their free nodes are constrained onto the opposite edge by quadratic interpolation, so the skin stays conforming.
   - Planar web parts get their exact plane normal through `*NORMAL`.
   - Shells shorter than 0.5 × their laminate thickness are left out of the failure assessment. Their stresses are not meaningful. They are drawn grey in the plots and counted in `max_FI_raw`.
6. **Failure.**
   - Woven plies: Tsai-Wu, reported as the inverse strength ratio.
   - Foam core: the worst of transverse shear/S, tension/Xt and compression/Xc.
   - Beams: axial stress against the allowable.
   - FI ≥ 1 means failure at ultimate load, since the FoS is already applied. The allowables are placeholders, in `STRENGTH` at the top of `structural_run.py`.

## Outputs (`results/fea/`)

- `summary.txt` / `summary.csv`: per case, the trimmed alpha, n_limit, n_ult (n_limit × FoS from the inertia relief), loads, tip deflections, support reactions, and the maximum FI per part group. Also the critical case for each group.
- `failure_index_by_group.png`: maximum FI per part group across the cases.
- `vn_diagram.png`: limit n against equivalent airspeed. The envelope is the ±limit load factors, capped by the stall line (lift at ±`ALPHA_MAX` using the lowest-Mach VSPAERO lift slope) and closed at the highest q of the flight conditions. The analysed cases are plotted on it, coloured by max FI; alpha-capped cases are squares and FI ≥ 1 is ringed.
- `cases/<case>/`, for the 3 most critical cases (or all of them with `--plots all`):
  - top and side FI maps (webs and beams are drawn as lines);
  - displacement maps;
  - a `.vtu` for ParaView, with FI, FI_face, FI_core, U, applied loads, the group index (listed in `_groups.txt`) and an assessed flag.

## Limitations

- **Loads:** the fin carries no aero load (side-slip and rudder cases are not modelled), and VSPAERO is linear (no shock or separation effects).
- **Not checked:** buckling of skins and webs, and joint and fastener strength. Stresses at the wing-fuselage ties are local and depend on how the joint is idealised.
