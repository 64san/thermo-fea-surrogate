import subprocess
from pathlib import Path
import gmsh
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. PARAMETERS (Consistent Units: mm, N, MPa, mW, °C)
# ==========================================
W, D, H = 20.0, 20.0, 10.0         # Block dimensions (mm)
E, nu = 210_000.0, 0.3             # Structural steel (MPa, -)
k = 50.0                           # Thermal conductivity (mW/(mm·K))
alpha = 1.2e-5                     # Thermal expansion coeff (1/°C)
q_flux = 500.0                     # Top heat flux: 0.5 MW/m² = 500 mW/mm²
T_bot = 50.0                       # Fixed bottom coolant temp (°C)
T_ref = 50.0                       # Stress-free reference temp (°C)
MESH_SIZE = 2.5                    # Element size (mm)

CCX_PATH = r"C:\FEA\PrePoMax\Solver\ccx_dynamic.exe"
ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = Path(__file__).resolve().parent / "run_thermal_stress"
WORK_DIR.mkdir(exist_ok=True)
JOB_NAME = "thermal_stress"


# ==========================================
# 2. GENERATE 3D C3D10 MESH IN GMSH
# ==========================================
def build_mesh(mesh_size: float):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("thermal_block")

    gmsh.model.occ.addBox(0, 0, 0, W, D, H)
    gmsh.model.occ.synchronize()

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.model.mesh.generate(3)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords.reshape(-1, 3)
    nodes = {int(tag): coords[i] for i, tag in enumerate(node_tags)}

    elem_tags, elem_node_tags = gmsh.model.mesh.getElementsByType(11)
    conn = elem_node_tags.reshape(-1, 10).astype(int)
    conn[:, [8, 9]] = conn[:, [9, 8]]  # Gmsh -> CalculiX C3D10 node order
    elements = {int(tag): conn[i] for i, tag in enumerate(elem_tags)}

    gmsh.finalize()
    return nodes, elements


# ==========================================
# 3. WRITE COUPLED THERMO-MECHANICAL .inp
# ==========================================
def write_nset(f, name: str, node_ids: list[int], per_line: int = 10):
    f.write(f"*NSET, NSET={name}\n")
    for i in range(0, len(node_ids), per_line):
        chunk = ", ".join(str(nid) for nid in node_ids[i : i + per_line])
        f.write(f"{chunk}\n")


def find_top_faces(nodes: dict, elements: dict, z_target: float, tol: float = 1e-4):
    # CalculiX tetrahedral face vertex definitions (0-indexed into C3D10 connectivity)
    face_defs = [
        ("S1", (0, 1, 2)),
        ("S2", (0, 3, 1)),
        ("S3", (1, 3, 2)),
        ("S4", (2, 3, 0)),
    ]
    top_faces = []
    for eid, nlist in elements.items():
        for label, v_idx in face_defs:
            if all(abs(nodes[nlist[i]][2] - z_target) < tol for i in v_idx):
                top_faces.append((eid, label))
    return top_faces


def write_inp(inp_path: Path, nodes: dict, elements: dict):
    tol = 1e-4
    bot_nodes = [nid for nid, c in nodes.items() if abs(c[2]) < tol]
    top_nodes = [nid for nid, c in nodes.items() if abs(c[2] - H) < tol]
    x_walls = [nid for nid, c in nodes.items() if abs(c[0]) < tol or abs(c[0] - W) < tol]
    y_walls = [nid for nid, c in nodes.items() if abs(c[1]) < tol or abs(c[1] - D) < tol]
    top_faces = find_top_faces(nodes, elements, H, tol)

    with open(inp_path, "w") as f:
        f.write("*HEADING\nBenchmark #2: 3D Coupled Thermal-Stress Validation\n")

        f.write("*NODE, NSET=NALL\n")
        for nid, (x, y, z) in nodes.items():
            f.write(f"{nid}, {x:.6f}, {y:.6f}, {z:.6f}\n")

        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for eid, nlist in elements.items():
            f.write(f"{eid}, " + ", ".join(map(str, nlist)) + "\n")

        write_nset(f, "BOT", bot_nodes)
        write_nset(f, "TOP", top_nodes)
        write_nset(f, "XWALLS", x_walls)
        write_nset(f, "YWALLS", y_walls)

        # Thermo-mechanical material properties
        f.write("*MATERIAL, NAME=STEEL\n")
        f.write("*ELASTIC\n")
        f.write(f"{E}, {nu}\n")
        f.write(f"*EXPANSION, ZERO={T_ref}\n")
        f.write(f"{alpha}\n")
        f.write("*CONDUCTIVITY\n")
        f.write(f"{k}\n")
        f.write("*DENSITY\n")
        f.write("7.85e-9\n")
        f.write("*SPECIFIC HEAT\n")
        f.write("4.6e8\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n")

        # Initial stress-free temperature everywhere
        f.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\n")
        f.write(f"NALL, {T_ref}\n")

        # Mechanical BCs: bottom rollers (u_z=0), side walls clamped (u_x=0, u_y=0)
        f.write("*BOUNDARY\n")
        f.write("BOT, 3, 3, 0.0\n")
        f.write("XWALLS, 1, 1, 0.0\n")
        f.write("YWALLS, 2, 2, 0.0\n")

        # Steady-State Coupled Thermal-Stress Step
        f.write("*STEP\n")
        f.write("*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n")
        f.write("1.0, 1.0\n")

        # Thermal BC: fixed coolant temp (DOF 11) on bottom face
        f.write("*BOUNDARY\n")
        f.write(f"BOT, 11, 11, {T_bot}\n")

        # Thermal Load: uniform surface heat flux on top face
        f.write("*DFLUX\n")
        for eid, face_label in top_faces:
            f.write(f"{eid}, {face_label}, {q_flux}\n")

        # Request Displacements (U), Temperatures (NT), and Stresses (S)
        f.write("*NODE FILE\n")
        f.write("U, NT\n")
        f.write("*EL FILE\n")
        f.write("S\n")
        f.write("*END STEP\n")

    return top_nodes, len(top_faces)


# ==========================================
# 4. RUN CALCULIX & PARSE .frd OUTPUT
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
        raise RuntimeError("CalculiX failed! Check output above.")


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
                    float(line[13:25]),  # sxx
                    float(line[25:37]),  # syy
                    float(line[37:49]),  # szz
                    float(line[49:61]),  # sxy
                    float(line[61:73]),  # syz
                    float(line[73:85]),  # szx
                )

    return disp, temp, stress


def von_mises(s):
    sxx, syy, szz, sxy, syz, szx = s
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy**2 + syz**2 + szx**2)
    )


# ==========================================
# 5. EXECUTE, VALIDATE & PLOT PROFILES
# ==========================================
if __name__ == "__main__":
    print(f"Meshing 3D block (size = {MESH_SIZE} mm)...")
    nodes, elements = build_mesh(MESH_SIZE)

    inp_file = WORK_DIR / f"{JOB_NAME}.inp"
    top_nodes, n_faces = write_inp(inp_file, nodes, elements)
    print(f"Generated {len(nodes):,} nodes, {len(elements):,} C3D10 elements, {n_faces} heated top faces.")

    print("Running CalculiX coupled thermo-mechanical solver...")
    run_calculix(WORK_DIR, JOB_NAME)

    disp, temp, stress = parse_frd(WORK_DIR / f"{JOB_NAME}.frd")

    # Analytical baselines at top face (z = H)
    dT_theory = (q_flux * H) / k
    T_max_theory = T_bot + dT_theory
    sxx_theory = -E * alpha * dT_theory / (1.0 - nu)
    vm_theory = abs(sxx_theory)
    uz_theory = ((1.0 + nu) / (1.0 - nu)) * alpha * (dT_theory / 2.0) * H

    # FEA averages across top face (z = H)
    T_max_fea = np.mean([temp[nid] for nid in top_nodes])
    sxx_fea = np.mean([stress[nid][0] for nid in top_nodes])
    vm_fea = np.mean([von_mises(stress[nid]) for nid in top_nodes])
    uz_fea = np.mean([disp[nid][2] for nid in top_nodes])

    metrics = [
        ("Peak Temp T_max (°C)", T_max_theory, T_max_fea, ".2f"),
        ("Stress Sxx (MPa)", sxx_theory, sxx_fea, ".2f"),
        ("von Mises (MPa)", vm_theory, vm_fea, ".2f"),
        ("Expansion uz (mm)", uz_theory, uz_fea, ".5f"),
    ]

    print("\n" + "=" * 58)
    print("  BENCHMARK #2: COUPLED THERMAL-STRESS VALIDATION")
    print("=" * 58)
    print(f"{'Metric (z = 10 mm)':<22} {'Theory':>10} {'FEA':>10} {'Error':>10}")
    print("-" * 58)
    for label, th, fea, fmt in metrics:
        err = abs(fea - th) / abs(th) * 100.0
        print(f"{label:<22} {th:>10{fmt}} {fea:>10{fmt}} {err:>9.4f}%")
    print("=" * 58)

    # Save through-thickness validation plot (FEA nodes vs. analytical line)
    z_all = np.array([nodes[nid][2] for nid in nodes])
    T_all = np.array([temp[nid] for nid in nodes])
    sxx_all = np.array([stress[nid][0] for nid in nodes])
    z_line = np.linspace(0, H, 100)
    T_line = T_bot + (q_flux / k) * z_line
    sxx_line = -E * alpha * (T_line - T_ref) / (1.0 - nu)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)

    ax1.plot(T_line, z_line, "k-", lw=2, label="1D Fourier Theory")
    ax1.scatter(T_all[::4], z_all[::4], s=14, alpha=0.65, color="#d62728", label="CalculiX C3D10")
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Height z (mm)")
    ax1.set_title("Through-Thickness Temperature")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(sxx_line, z_line, "k-", lw=2, label="Thermoelastic Theory")
    ax2.scatter(sxx_all[::4], z_all[::4], s=14, alpha=0.65, color="#1f77b4", label="CalculiX C3D10")
    ax2.set_xlabel("In-Plane Stress σ_xx (MPa)")
    ax2.set_ylabel("Height z (mm)")
    ax2.set_title("Biaxial Compressive Thermal Stress")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    plt.suptitle("Benchmark #2: Coupled Thermal-Stress Validation (q = 0.5 MW/m²)", fontweight="bold")
    plt.tight_layout()
    plot_path = ROOT_DIR / "plots" / "thermal_stress_profile.png"
    plt.savefig(plot_path)
    print(f"\nSaved validation plot -> {plot_path}")