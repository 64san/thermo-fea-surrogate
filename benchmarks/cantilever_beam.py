import subprocess
from pathlib import Path
import gmsh
import numpy as np

# ==========================================
# 1. PARAMETERS (Consistent Units: mm, N, MPa)
# ==========================================
L, b, h = 100.0, 10.0, 10.0       # Beam dimensions (mm)
E, nu = 210_000.0, 0.3            # Structural steel (MPa, -)
P = 100.0                         # Downward tip load (N)
MESH_SIZE = 3.0                   # Element size (mm)

CCX_PATH = r"C:\FEA\PrePoMax\Solver\ccx_dynamic.exe"
WORK_DIR = Path(__file__).parent / "run_cantilever"
WORK_DIR.mkdir(exist_ok=True)
JOB_NAME = "cantilever"


# ==========================================
# 2. GENERATE 3D C3D10 MESH IN GMSH
# ==========================================
def build_mesh(mesh_size: float):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)  # Quiet output
    gmsh.model.add("cantilever")

    # Create 3D box from (0,0,0) to (L,b,h)
    gmsh.model.occ.addBox(0, 0, 0, L, b, h)
    gmsh.model.occ.synchronize()

    # Use 2nd-order tetrahedra (C3D10) to avoid bending shear locking
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.model.mesh.generate(3)

    # Extract all nodes: {node_id: [x, y, z]}
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords.reshape(-1, 3)
    nodes = {int(tag): coords[i] for i, tag in enumerate(node_tags)}

    # Extract 10-node tetrahedra (Gmsh element type 11)
    elem_tags, elem_node_tags = gmsh.model.mesh.getElementsByType(11)
    conn = elem_node_tags.reshape(-1, 10).astype(int)

    # Swap Gmsh mid-edge nodes 8 & 9 to match CalculiX C3D10 convention
    conn[:, [8, 9]] = conn[:, [9, 8]]
    elements = {int(tag): conn[i] for i, tag in enumerate(elem_tags)}

    gmsh.finalize()
    return nodes, elements


# ==========================================
# 3. WRITE CALCULIX INPUT DECK (.inp)
# ==========================================
def write_nset(f, name: str, node_ids: list[int], per_line: int = 10):
    f.write(f"*NSET, NSET={name}\n")
    for i in range(0, len(node_ids), per_line):
        chunk = ", ".join(str(nid) for nid in node_ids[i : i + per_line])
        f.write(f"{chunk}\n")


def write_inp(inp_path: Path, nodes: dict, elements: dict):
    tol = 1e-4
    fixed_nodes = [nid for nid, c in nodes.items() if abs(c[0]) < tol]
    tip_nodes = [nid for nid, c in nodes.items() if abs(c[0] - L) < tol]
    load_per_node = -P / len(tip_nodes)

    with open(inp_path, "w") as f:
        f.write("*HEADING\n3D Cantilever Beam Validation (mm, N, MPa)\n")

        # Nodes
        f.write("*NODE, NSET=NALL\n")
        for nid, (x, y, z) in nodes.items():
            f.write(f"{nid}, {x:.6f}, {y:.6f}, {z:.6f}\n")

        # Elements
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for eid, nlist in elements.items():
            f.write(f"{eid}, " + ", ".join(map(str, nlist)) + "\n")

        # Node Sets
        write_nset(f, "FIXED", fixed_nodes)
        write_nset(f, "TIP", tip_nodes)

        # Material & Section
        f.write("*MATERIAL, NAME=STEEL\n")
        f.write("*ELASTIC\n")
        f.write(f"{E}, {nu}\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n")

        # Boundary Conditions: Fix x, y, z (DOFs 1 to 3) on root face
        f.write("*BOUNDARY\n")
        f.write("FIXED, 1, 3, 0.0\n")

        # Static Analysis Step
        f.write("*STEP\n")
        f.write("*STATIC\n")
        f.write("*CLOAD\n")
        f.write(f"TIP, 3, {load_per_node:.8f}\n")
        f.write("*NODE FILE\n")
        f.write("U\n")
        f.write("*EL FILE\n")
        f.write("S\n")
        f.write("*END STEP\n")

    return fixed_nodes, tip_nodes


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
    disp, stress = {}, {}
    section = None

    with open(frd_path, "r") as f:
        for line in f:
            if line.startswith(" -4  DISP"):
                section = "DISP"
                continue
            elif line.startswith(" -4  STRESS"):
                section = "STRESS"
                continue
            elif line.startswith(" -3"):
                section = None
                continue

            # Fixed-width 12-char Fortran floats (safe when negative values touch)
            if section == "DISP" and line.startswith(" -1"):
                nid = int(line[3:13])
                ux = float(line[13:25])
                uy = float(line[25:37])
                uz = float(line[37:49])
                disp[nid] = (ux, uy, uz)
            elif section == "STRESS" and line.startswith(" -1"):
                nid = int(line[3:13])
                sxx = float(line[13:25])
                syy = float(line[25:37])
                szz = float(line[37:49])
                sxy = float(line[49:61])
                syz = float(line[61:73])
                szx = float(line[73:85])
                stress[nid] = (sxx, syy, szz, sxy, syz, szx)

    return disp, stress


# ==========================================
# 5. EXECUTE & COMPARE AGAINST THEORY
# ==========================================
if __name__ == "__main__":
    print(f"Meshing 3D beam (size = {MESH_SIZE} mm)...")
    nodes, elements = build_mesh(MESH_SIZE)
    print(f"Generated {len(nodes):,} nodes and {len(elements):,} C3D10 elements.")

    inp_file = WORK_DIR / f"{JOB_NAME}.inp"
    _, tip_nodes = write_inp(inp_file, nodes, elements)

    print("Running CalculiX solver...")
    run_calculix(WORK_DIR, JOB_NAME)

    disp, stress = parse_frd(WORK_DIR / f"{JOB_NAME}.frd")

    # Analytical values
    I = (b * h**3) / 12.0
    delta_theory = (P * L**3) / (3.0 * E * I)

    # FEA Tip Deflection (average vertical displacement at x = L)
    delta_fea = abs(np.mean([disp[nid][2] for nid in tip_nodes]))
    err_disp = abs(delta_fea - delta_theory) / delta_theory * 100.0

    # Mid-span Top Surface Bending Stress (nodes on z = h near x = L/2)
    mid_top = [
        nid for nid, c in nodes.items()
        if abs(c[2] - h) < 1e-4 and abs(c[0] - L / 2.0) <= MESH_SIZE / 2.0
    ]
    sxx_fea = np.mean([stress[nid][0] for nid in mid_top])
    sxx_theory = np.mean([(P * (L - nodes[nid][0]) * (h / 2.0)) / I for nid in mid_top])
    err_stress = abs(sxx_fea - sxx_theory) / sxx_theory * 100.0

    print("\n" + "=" * 54)
    print("  BENCHMARK #1: 3D CANTILEVER BEAM VALIDATION")
    print("=" * 54)
    print(f"{'Metric':<22} {'Theory':>10} {'FEA':>10} {'Error':>8}")
    print("-" * 54)
    print(f"{'Tip Deflection (mm)':<22} {delta_theory:>10.5f} {delta_fea:>10.5f} {err_disp:>7.2f}%")
    print(f"{'Mid-Span Sxx (MPa)':<22} {sxx_theory:>10.3f} {sxx_fea:>10.3f} {err_stress:>7.2f}%")
    print("=" * 54)