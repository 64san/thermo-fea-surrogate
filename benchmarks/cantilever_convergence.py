import subprocess
from pathlib import Path
import gmsh
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# PARAMETERS (mm, N, MPa)
# ==========================================
L, b, h = 100.0, 10.0, 10.0
E, nu = 210_000.0, 0.3
P = 100.0

I = (b * h**3) / 12.0
DELTA_THEORY = (P * L**3) / (3.0 * E * I)

CCX_PATH = r"C:\FEA\PrePoMax\Solver\ccx_dynamic.exe"
ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = Path(__file__).parent / "run_convergence"
WORK_DIR.mkdir(exist_ok=True)


def run_case(mesh_size: float, order: int):
    ccx_type = "C3D4" if order == 1 else "C3D10"
    gmsh_type = 4 if order == 1 else 11
    n_per_elem = 4 if order == 1 else 10
    job = f"beam_{ccx_type}_h{str(mesh_size).replace('.', 'p')}"

    # 1. Mesh in Gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(job)
    gmsh.model.occ.addBox(0, 0, 0, L, b, h)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.model.mesh.generate(3)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords.reshape(-1, 3)
    nodes = {int(t): coords[i] for i, t in enumerate(node_tags)}

    elem_tags, elem_node_tags = gmsh.model.mesh.getElementsByType(gmsh_type)
    conn = elem_node_tags.reshape(-1, n_per_elem).astype(int)
    if order == 2:
        conn[:, [8, 9]] = conn[:, [9, 8]]
    elements = {int(t): conn[i] for i, t in enumerate(elem_tags)}
    gmsh.finalize()

    # 2. Write .inp
    tol = 1e-4
    fixed = [nid for nid, c in nodes.items() if abs(c[0]) < tol]
    tip = [nid for nid, c in nodes.items() if abs(c[0] - L) < tol]
    load_per_node = -P / len(tip)

    inp_path = WORK_DIR / f"{job}.inp"
    with open(inp_path, "w") as f:
        f.write(f"*HEADING\n{job}\n*NODE, NSET=NALL\n")
        for nid, (x, y, z) in nodes.items():
            f.write(f"{nid}, {x:.6f}, {y:.6f}, {z:.6f}\n")
        f.write(f"*ELEMENT, TYPE={ccx_type}, ELSET=EALL\n")
        for eid, nlist in elements.items():
            f.write(f"{eid}, " + ", ".join(map(str, nlist)) + "\n")

        for name, nids in [("FIXED", fixed), ("TIP", tip)]:
            f.write(f"*NSET, NSET={name}\n")
            for i in range(0, len(nids), 10):
                f.write(", ".join(map(str, nids[i : i + 10])) + "\n")

        f.write(
            f"*MATERIAL, NAME=STEEL\n*ELASTIC\n{E}, {nu}\n"
            "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
            "*BOUNDARY\nFIXED, 1, 3, 0.0\n"
            "*STEP\n*STATIC\n*CLOAD\n"
            f"TIP, 3, {load_per_node:.8f}\n"
            "*NODE FILE\nU\n*END STEP\n"
        )

    # 3. Solve with CalculiX
    res = subprocess.run([CCX_PATH, "-i", job], cwd=WORK_DIR, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CalculiX failed on {job}:\n{res.stdout}\n{res.stderr}")

    # 4. Parse tip displacement from .frd
    disp = {}
    in_disp = False
    with open(WORK_DIR / f"{job}.frd", "r") as f:
        for line in f:
            if line.startswith(" -4  DISP"):
                in_disp = True
                continue
            elif line.startswith(" -3"):
                in_disp = False
                continue
            if in_disp and line.startswith(" -1"):
                disp[int(line[3:13])] = float(line[37:49])

    delta_fea = abs(np.mean([disp[nid] for nid in tip]))
    err_pct = abs(delta_fea - DELTA_THEORY) / DELTA_THEORY * 100.0
    return {
        "element_type": ccx_type,
        "mesh_size_mm": mesh_size,
        "nodes": len(nodes),
        "elements": len(elements),
        "delta_fea_mm": round(delta_fea, 5),
        "error_pct": round(err_pct, 3),
    }


if __name__ == "__main__":
    mesh_sizes = [10.0, 5.0, 3.0, 2.0]
    rows = []

    for order, label in [(1, "C3D4"), (2, "C3D10")]:
        for h_size in mesh_sizes:
            print(f"Running {label} | mesh = {h_size} mm...")
            rows.append(run_case(h_size, order))

    df = pd.DataFrame(rows)
    csv_path = ROOT_DIR / "data" / "cantilever_convergence.csv"
    df.to_csv(csv_path, index=False)

    print("\n" + df.to_string(index=False))

    # Plot convergence comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for etype, marker, color in [("C3D4", "o", "#d62728"), ("C3D10", "s", "#1f77b4")]:
        sub = df[df["element_type"] == etype]
        ax.plot(
            sub["nodes"],
            sub["error_pct"],
            marker=marker,
            linewidth=2.2,
            markersize=7,
            color=color,
            label=f"{etype} ({'Linear' if etype == 'C3D4' else 'Quadratic'})",
        )

    ax.axhline(2.0, color="gray", linestyle="--", linewidth=1.2, label="2% Validation Target")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Nodes (log scale)", fontsize=11)
    ax.set_ylabel("Tip Deflection Error vs. Euler-Bernoulli (%)", fontsize=11)
    ax.set_title("3D Cantilever Beam: Mesh Convergence & Shear Locking", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(frameon=True)
    plt.tight_layout()

    plot_path = ROOT_DIR / "plots" / "cantilever_convergence.png"
    plt.savefig(plot_path)
    print(f"\nSaved data -> {csv_path}")
    print(f"Saved plot -> {plot_path}")
