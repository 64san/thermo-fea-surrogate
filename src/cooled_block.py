import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import gmsh
import numpy as np

# ==========================================
# 1. FIXED CONSTANTS (Consistent Units: mm, N, MPa, mW, °C)
# ==========================================
W, D, T_BOT = 24.0, 20.0, 4.0      # Block width, depth, bottom ligament (mm)
E, NU = 128_000.0, 0.33            # CuCrZr elastic properties (MPa, -)
K_COND = 320.0                     # Thermal conductivity (mW/(mm·K))
ALPHA = 1.67e-5                    # Thermal expansion coeff (1/°C)
H_CONV = 40.0                      # Coolant convection coeff: 40 kW/m²·K = 40 mW/mm²·K
T_COOL = 50.0                      # Bulk coolant temperature (°C)
T_REF = 50.0                       # Stress-free reference temperature (°C)

CCX_PATH = r"C:\FEA\PrePoMax\Solver\ccx_dynamic.exe"
ROOT_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# 2. PARAMETRIC CAD (BOOLEAN CUT) & C3D10 MESH
# ==========================================
def build_mesh(t_top: float, R: float, mesh_size: float = 2.5):
    H = T_BOT + 2.0 * R + t_top
    zc = T_BOT + R

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cooled_block")

        # Box minus circular coolant pipe running along Y
        box = gmsh.model.occ.addBox(0.0, 0.0, 0.0, W, D, H)
        cyl = gmsh.model.occ.addCylinder(W / 2.0, -1.0, zc, 0.0, D + 2.0, 0.0, R)
        gmsh.model.occ.cut([(3, box)], [(3, cyl)])
        gmsh.model.occ.synchronize()

        # Curved C3D10 mesh refined automatically around the circular pipe
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.8)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
        gmsh.model.mesh.generate(3)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = node_coords.reshape(-1, 3)
        nodes = {int(tag): coords[i] for i, tag in enumerate(node_tags)}

        elem_tags, elem_node_tags = gmsh.model.mesh.getElementsByType(11)
        conn = elem_node_tags.reshape(-1, 10).astype(int)
        conn[:, [8, 9]] = conn[:, [9, 8]]  # Gmsh -> CalculiX C3D10 node order
        elements = {int(tag): conn[i] for i, tag in enumerate(elem_tags)}
    finally:
        gmsh.finalize()

    return nodes, elements, H


# ==========================================
# 3. BOUNDARY FACE DETECTION & .inp WRITER
# ==========================================
def write_nset(f, name: str, node_ids: list[int], per_line: int = 10):
    f.write(f"*NSET, NSET={name}\n")
    for i in range(0, len(node_ids), per_line):
        chunk = ", ".join(str(nid) for nid in node_ids[i : i + per_line])
        f.write(f"{chunk}\n")


def find_boundary_faces(nodes: dict, elements: dict, H: float, R: float, tol: float = 1e-3):
    # CalculiX C3D10 face definitions: (face_num, corner_indices, mid_edge_indices)
    face_defs = [
        (1, (0, 1, 2), (4, 5, 6)),
        (2, (0, 3, 1), (7, 8, 4)),
        (3, (1, 3, 2), (8, 9, 5)),
        (4, (2, 3, 0), (9, 7, 6)),
    ]

    # Exterior faces belong to exactly 1 tetrahedron (interior faces belong to 2)
    face_counts = Counter()
    for nlist in elements.values():
        for _, v_idx, _ in face_defs:
            key = tuple(sorted((nlist[v_idx[0]], nlist[v_idx[1]], nlist[v_idx[2]])))
            face_counts[key] += 1

    xc, zc = W / 2.0, T_BOT + R
    top_faces = []
    channel_faces = []

    for eid, nlist in elements.items():
        for fnum, v_idx, m_idx in face_defs:
            c_ids = (nlist[v_idx[0]], nlist[v_idx[1]], nlist[v_idx[2]])
            if face_counts[tuple(sorted(c_ids))] != 1:
                continue

            # Heated top face (z = H) -> uses S1..S4 for *DFLUX
            if all(abs(nodes[nid][2] - H) < tol for nid in c_ids):
                top_faces.append((eid, f"S{fnum}"))
            # Cooled circular pipe wall (r = R) -> uses F1..F4 for *FILM
            elif all(
                abs(np.hypot(nodes[nid][0] - xc, nodes[nid][2] - zc) - R) < tol
                for nid in c_ids
            ):
                m_ids = (nlist[m_idx[0]], nlist[m_idx[1]], nlist[m_idx[2]])
                channel_faces.append((eid, f"F{fnum}", c_ids, m_ids))

    return top_faces, channel_faces


def write_inp(
    inp_path: Path,
    nodes: dict,
    elements: dict,
    H: float,
    R: float,
    q_flux: float,
):
    tol = 1e-3
    bot_nodes = [nid for nid, c in nodes.items() if abs(c[2]) < tol]
    x_walls = [nid for nid, c in nodes.items() if abs(c[0]) < tol or abs(c[0] - W) < tol]
    y_walls = [nid for nid, c in nodes.items() if abs(c[1]) < tol or abs(c[1] - D) < tol]
    top_faces, channel_faces = find_boundary_faces(nodes, elements, H, R, tol)

    with open(inp_path, "w") as f:
        f.write("*HEADING\nParametric 3D Cooled-Channel Block (CuCrZr)\n")

        f.write("*NODE, NSET=NALL\n")
        for nid, (x, y, z) in nodes.items():
            f.write(f"{nid}, {x:.6f}, {y:.6f}, {z:.6f}\n")

        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for eid, nlist in elements.items():
            f.write(f"{eid}, " + ", ".join(map(str, nlist)) + "\n")

        write_nset(f, "BOT", bot_nodes)
        write_nset(f, "XWALLS", x_walls)
        write_nset(f, "YWALLS", y_walls)

        # CuCrZr thermo-mechanical properties
        f.write("*MATERIAL, NAME=CUCRZR\n")
        f.write("*ELASTIC\n")
        f.write(f"{E}, {NU}\n")
        f.write(f"*EXPANSION, ZERO={T_REF}\n")
        f.write(f"{ALPHA}\n")
        f.write("*CONDUCTIVITY\n")
        f.write(f"{K_COND}\n")
        f.write("*DENSITY\n")
        f.write("8.9e-9\n")
        f.write("*SPECIFIC HEAT\n")
        f.write("3.9e8\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=CUCRZR\n")

        # Initial stress-free temperature
        f.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\n")
        f.write(f"NALL, {T_REF}\n")

        # Mechanical BCs: bottom rollers (u_z=0), side symmetry walls (u_x=0, u_y=0)
        f.write("*BOUNDARY\n")
        f.write("BOT, 3, 3, 0.0\n")
        f.write("XWALLS, 1, 1, 0.0\n")
        f.write("YWALLS, 2, 2, 0.0\n")

        # Steady-State Coupled Thermal-Stress Step
        f.write("*STEP\n")
        f.write("*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n")
        f.write("1.0, 1.0\n")

        # Top surface heat flux
        f.write("*DFLUX\n")
        for eid, slabel in top_faces:
            f.write(f"{eid}, {slabel}, {q_flux}\n")

        # Internal pipe convective cooling: element, F-face, sink temp, h
        f.write("*FILM\n")
        for eid, flabel, _, _ in channel_faces:
            f.write(f"{eid}, {flabel}, {T_COOL}, {H_CONV}\n")

        f.write("*NODE FILE\n")
        f.write("U, NT\n")
        f.write("*EL FILE\n")
        f.write("S\n")
        f.write("*END STEP\n")

    return top_faces, channel_faces


# ==========================================
# 4. HEADLESS SOLVER & .frd PARSER (BOILERPLATE)
# ==========================================
def run_calculix(work_dir: Path, job_name: str):
    result = subprocess.run(
        [CCX_PATH, "-i", job_name],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"CalculiX failed for {job_name}!")


def parse_frd(frd_path: Path):
    disp, temp, stress = {}, {}, {}
    section = None

    with open(frd_path, "r") as f:
        for line in f:
            if line.startswith(" -4  DISP"):
                section = "DISP"
                continue
            elif line.startswith(" -4  NDTEMP"):
                section = "TEMP"
                continue
            elif line.startswith(" -4  STRESS"):
                section = "STRESS"
                continue
            elif line.startswith(" -3"):
                section = None
                continue

            if not line.startswith(" -1"):
                continue

            nid = int(line[3:13])
            if section == "DISP":
                disp[nid] = (float(line[13:25]), float(line[25:37]), float(line[37:49]))
            elif section == "TEMP":
                temp[nid] = float(line[13:25])
            elif section == "STRESS":
                stress[nid] = (
                    float(line[13:25]),
                    float(line[25:37]),
                    float(line[37:49]),
                    float(line[49:61]),
                    float(line[61:73]),
                    float(line[73:85]),
                )

    return disp, temp, stress


def von_mises(s):
    sxx, syy, szz, sxy, syz, szx = s
    return float(
        np.sqrt(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy**2 + syz**2 + szx**2)
        )
    )


# ==========================================
# 5. REUSABLE PARAMETRIC SOLVER ENTRYPOINT
# ==========================================
def run_cooled_block(
    t_top: float = 5.0,
    R: float = 4.5,
    q_flux_mw_m2: float = 5.0,
    mesh_size: float = 2.5,
    work_dir: Path | None = None,
    job_name: str = "cooled_block",
    keep_files: bool = True,
) -> dict:
    if t_top <= 0.5 or R <= 0.5 or 2.0 * R >= W - 4.0:
        raise ValueError(f"Invalid geometry: t_top={t_top}, R={R}")

    t0 = time.perf_counter()
    q_flux = q_flux_mw_m2 * 1000.0  # MW/m² -> mW/mm²

    if work_dir is None:
        work_dir = ROOT_DIR / "runs" / job_name
    work_dir.mkdir(parents=True, exist_ok=True)

    nodes, elements, H = build_mesh(t_top, R, mesh_size)
    top_faces, channel_faces = write_inp(
        work_dir / f"{job_name}.inp", nodes, elements, H, R, q_flux
    )
    run_calculix(work_dir, job_name)
    disp, temp, stress = parse_frd(work_dir / f"{job_name}.frd")

    # Area-weighted average channel wall temperature (exact 3-pt quadratic triangle rule)
    area_sum, temp_area_sum = 0.0, 0.0
    for _, _, c_ids, m_ids in channel_faces:
        p0, p1, p2 = nodes[c_ids[0]], nodes[c_ids[1]], nodes[c_ids[2]]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        t_face = (temp[m_ids[0]] + temp[m_ids[1]] + temp[m_ids[2]]) / 3.0
        area_sum += area
        temp_area_sum += area * t_face

    T_wall_avg = temp_area_sum / area_sum
    T_wall_exact = T_COOL + (q_flux * W) / (2.0 * np.pi * R * H_CONV)
    energy_err_pct = abs(T_wall_avg - T_wall_exact) / T_wall_exact * 100.0

    T_max = max(temp.values())
    T_min = min(temp.values())
    vm_max = max(von_mises(s) for s in stress.values())
    elapsed = time.perf_counter() - t0

    if not keep_files:
        shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "t_top": t_top,
        "R": R,
        "q_flux_mw_m2": q_flux_mw_m2,
        "H": H,
        "T_wall_avg": T_wall_avg,
        "T_wall_exact": T_wall_exact,
        "energy_err_pct": energy_err_pct,
        "T_max": T_max,
        "T_min": T_min,
        "vm_max": vm_max,
        "n_nodes": len(nodes),
        "n_elems": len(elements),
        "n_top_faces": len(top_faces),
        "n_channel_faces": len(channel_faces),
        "solve_time_s": elapsed,
    }


# ==========================================
# 6. BASELINE VERIFICATION RUN
# ==========================================
if __name__ == "__main__":
    print("Running Session 4 Baseline: t_top=5.0 mm, R=4.5 mm, q=5.0 MW/m²...")
    res = run_cooled_block(
        t_top=5.0,
        R=4.5,
        q_flux_mw_m2=5.0,
        mesh_size=2.5,
        work_dir=ROOT_DIR / "runs" / "baseline",
        job_name="cooled_block",
        keep_files=True,
    )

    T_1d_lower = res["T_wall_exact"] + (5000.0 * 5.0) / K_COND

    print(
        f"Mesh: {res['n_nodes']:,} nodes, {res['n_elems']:,} C3D10 elements "
        f"({res['n_top_faces']} top faces, {res['n_channel_faces']} channel faces)"
    )
    print("\n" + "=" * 62)
    print("  SESSION 4: PARAMETRIC COOLED-CHANNEL BASELINE CHECK")
    print("=" * 62)
    print(f"{'Metric':<28} {'Theory / Check':>14} {'FEA (C3D10)':>14}")
    print("-" * 62)
    print(f"{'Avg Channel Wall Temp (°C)':<28} {res['T_wall_exact']:>14.2f} {res['T_wall_avg']:>14.2f}")
    print(f"{'Energy Balance Error (%)':<28} {'< 1.00%':>14} {res['energy_err_pct']:>13.4f}%")
    print(f"{'Peak Temperature T_max (°C)':<28} {f'> {T_1d_lower:.1f}':>14} {res['T_max']:>14.2f}")
    print(f"{'Peak von Mises Stress (MPa)':<28} {'3D FEA Target':>14} {res['vm_max']:>14.2f}")
    print(f"{'Total Solve Time (s)':<28} {'< 15.0 s':>14} {res['solve_time_s']:>13.2f}s")
    print("=" * 62)
    print(f"\nPrePoMax file saved -> {ROOT_DIR / 'runs' / 'baseline' / 'cooled_block.frd'}")