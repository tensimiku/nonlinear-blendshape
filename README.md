# Interactive Facial Expression Editing with Non-linear Blendshape Interpolation

C++ / Eigen / Dear ImGui implementation of the Eurographics 2022 short paper:

> **Interactive Facial Expression Editing with Non-linear Blendshape Interpolation**
> Ji Hyun Roh, Seong Uk Kim, Hanyoung Jang, Yeongho Seol, Jongmin Kim
> *Eurographics 2022 (Short Paper)* — DOI: [`10.2312/egs.20221035`](https://doi.org/10.2312/egs.20221035)

The system combines direct manipulation of facial blendshapes with non-linear deformation-gradient interpolation in real time using a **two-step quadratic optimization**, plus lip-region BVH self-collision handling.

---

## Method Overview

Given a neutral face mesh $\mathbf{x}_0 \in \mathbb{R}^{3N}$, blendshape delta matrix $\mathbf{B} \in \mathbb{R}^{3N \times M}$ (columns $= \mathbf{x}_i - \mathbf{x}_0$), and weights $\mathbf{w} \in [0, 1]^M$:

1. **Step 1 — Direct Manipulation Weights (EG 2022 Eq. 2)**
   Given pinned vertex displacements $\mathbf{m}$ from the neutral pose and previous-frame weights $\mathbf{w}_0$:
   $$\mathbf{w}^* = \arg\min_{0 \le \mathbf{w} \le 1} \|\bar{\mathbf{B}}\mathbf{w} - \mathbf{m}\|_2^2 + \alpha \|\mathbf{w} - \mathbf{w}_0\|_2^2 + \mu \|\mathbf{w}\|_2^2, \qquad (\alpha = 0.1,\; \mu = 0.001)$$
   Solved via an unconstrained $\mathrm{LDL}^\top$ fast path and projected Gauss–Seidel for the box constraints $0 \le \mathbf{w} \le 1$.

2. **Step 2 — Non-linear Feature-Space Reconstruction (EG 2022 Eq. 3–5)**
   Each triangle's deformation gradient relative to neutral (using the perpendicular 4th-vertex augmentation) is polar-decomposed into rotation and stretch/shear ($\mathbf{A}_{ij} = \mathbf{R}_{ij}\mathbf{S}_{ij}$), and precomputed as $\{\log \mathbf{R}_{ij};\, \mathbf{S}_{ij} - \mathbf{I}\}$. At runtime, per-triangle target deformation gradients are blended non-linearly:
   $$\mathbf{T}_j(\mathbf{w}) = \exp\!\left(\sum_{i=1}^{M} w_i \log \mathbf{R}_{ij}\right) \cdot \left(\bar{w}\mathbf{I} + \sum_{i=1}^{M} w_i \mathbf{S}_{ij}\right) = \exp\!\left(\sum_{i=1}^{M} w_i \log \mathbf{R}_{ij}\right) \cdot \left(\mathbf{I} + \sum_{i=1}^{M} w_i (\mathbf{S}_{ij} - \mathbf{I})\right)$$
   with $\bar{w} = 1 - \sum_{i=1}^M w_i$. Unlike iterative joint solvers, the final mesh vertices $\mathbf{x}^*$ are reconstructed in a **single linear solve**:
   $$\mathbf{x}^* = \arg\min_{\mathbf{x}} \|\mathbf{G}\mathbf{x} - \mathbf{T}(\mathbf{w})\|_2^2 \quad \text{s.t.} \quad \mathbf{C}\mathbf{x} = \mathbf{b}$$
   Because each triangle's augmented 4th vertex is unconstrained and orthogonal to the neutral triangle plane, its analytic Schur complement reduces the system to a single separable **$N \times N$ sparse Cholesky (`SimplicialLLT`)** factorization reused across all frames, with triangle area weighting $\omega_j = A_j / A_{\text{median}}$ preserving exact example reproduction while stabilizing near-degenerate mouth-corner triangles.

3. **Lip-Region BVH Self-Collision Handling (EG 2022 Sec. 3, Fig. 1)**
   After the first Eq. (5) solve, an AABB BVH (`src/bvh.h`) detects newly penetrating non-adjacent triangle pairs in the lip region. Collided vertices $\{x_i\}$ are constrained to their linear blendshape positions $\{x_i = (\mathbf{x}_0 + \mathbf{B}\mathbf{w})_i\}$ in Eq. (5) and resolved via a second pass reusing the pre-analyzed Cholesky sparsity pattern.

---

## Repository Structure

```text
├── CMakeLists.txt
├── src/
│   ├── mesh.h          # TriMesh OBJ loader/writer
│   ├── bvh.h           # Lip-region AABB BVH & exact triangle intersection/distance
│   ├── blendshape.h    # NLBlendshape interface
│   └── blendshape.cpp  # Two-step solver, 4th-vertex Schur complement, BVH collision pass
└── apps/
    ├── cli.cpp         # Verification suite, sweeps, timing & OBJ export
    └── viewer.cpp      # Interactive Dear ImGui + GLFW + OpenGL 3.3 dual-viewport viewer
```

---

## Requirements & Build

- CMake $\ge 3.20$, C++17 compiler
- Eigen 3.3+ (auto-detected via `find_package(Eigen3)`, local `third_party/eigen` if present, or fetched via `FetchContent`)
- For the interactive viewer (`-DNLBS_VIEWER=ON`): OpenGL 3.3+, GLEW, `pkg-config`, and internet access on first configure if GLFW 3.4 / Dear ImGui `v1.93.1-docking` are fetched via `FetchContent`

```bash
# Core library + CLI verification tool
cmake -B build -G Ninja
cmake --build build

# Interactive dual-viewport viewer
cmake -B build-viewer -G Ninja -DNLBS_VIEWER=ON
cmake --build build-viewer
```

---

## Dataset Preparation (ICT-FaceKit)

Clone the official [ICT-FaceKit](https://github.com/USC-ICT/ICT-FaceKit) repository:

```bash
git clone https://github.com/USC-ICT/ICT-FaceKit.git
```

`ICT-FaceKit/FaceXModel/` ships full-head quad meshes (26,719 vertices including back-of-head, eyes, teeth, and inner mouth), whereas this codebase operates on the triangulated **facial mask ("narrow face area")**:
- First **6,706 vertices** (`verts[:6706]`, 1-based `1..6706`)
- First **6,560 quad faces** (`faces[:6560]`), triangulated as `(v0, v1, v2)` and `(v0, v2, v3)` → **13,120 triangles**

Extract the facial-mask subset using Python 3:

```python
# extract_ict_face_mask.py
import pathlib, sys

src = pathlib.Path(sys.argv[1])  # e.g., ICT-FaceKit/FaceXModel
dst = pathlib.Path(sys.argv[2])  # e.g., ict_face_only
(dst / "shapes").mkdir(parents=True, exist_ok=True)

N_VERTS, N_FACES = 6706, 6560

def extract_obj(in_path: pathlib.Path, out_path: pathlib.Path):
    verts, tris = [], []
    with in_path.open() as f:
        for line in f:
            if line.startswith("v ") and len(verts) < N_VERTS:
                verts.append(line.strip())
            elif line.startswith("f ") and len(tris) < N_FACES * 2:
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    tris.append(f"f {idx[0]} {idx[k]} {idx[k + 1]}")
    assert len(verts) == N_VERTS and len(tris) == N_FACES * 2, (in_path, len(verts), len(tris))
    out_path.write_text("\n".join(verts + tris) + "\n")

extract_obj(src / "generic_neutral_mesh.obj", dst / "generic_neutral_mesh.obj")

shapes_src = (src / "shapes") if (src / "shapes").is_dir() else src
for p in sorted(shapes_src.glob("*.obj")):
    if p.name == "generic_neutral_mesh.obj" or p.name.startswith("identity"):
        continue
    extract_obj(p, dst / "shapes" / p.name)
```

```bash
python3 extract_ict_face_mask.py ICT-FaceKit/FaceXModel ict_face_only
```

This creates the expected dataset layout:

```text
ict_face_only/
├── generic_neutral_mesh.obj
└── shapes/
    ├── browDown_L.obj
    ├── ...
    └── noseSneer_R.obj
```

---

## Usage

Expects a dataset directory prepared as above (or following the [ICT-FaceKit](https://github.com/USC-ICT/ICT-FaceKit) `generic_neutral_mesh.obj` + `shapes/*.obj` layout):

```bash
# Run verification suite & export OBJ sweeps
./build/nlbs_cli <ict_dataset_dir> [out_dir]

# Launch interactive side-by-side viewer (Linear vs Our method)
./build-viewer/nlbs_viewer <ict_dataset_dir>
```

### Interactive Viewer Controls

- **Left-click** on mesh: place candidate pin (yellow) → **`Q`**: confirm pin (orange) → **`W`**: remove last pin
- **Left-drag** on confirmed pin: direct manipulation in camera image plane
- **Right-drag**: orbit camera · **Scroll wheel**: zoom · **`R`**: reset camera · **`Z`**: zero weights
- **Solver parameters (Eq. 2 & 5)** panel:
  - `beta (pin)`: Eq. (5) pin constraint weight ($\beta$)
  - `Resolve lip collisions (Eq. 5 BVH)`: toggle BVH self-collision pass
  - `Exact collision equality (Dirichlet)` / `beta_col` / `col eps`: switch between exact equality constraints and soft penalty weight
  - `Lip linear blend (526 verts)` / `lip weight (x1000)`: optional fixed 526-vertex lip soft linear-blend constraint ($\lambda = 1000 \cdot w_{\text{lip}}$)
  - `alpha (Eq. 2)`, `mu (Eq. 2)`: direct-manipulation temporal inertia and weight regularization

---

## Verification Summary (ICT-FaceKit: 6,706 vertices, 13,120 triangles, 57 blendshapes)

| Check | Result |
|---|---|
| Neutral reconstruction `NL(0)` RMS | `0.00000000` |
| All 57 blendshapes `NL(e_i)` max RMS | `0.00000000` |
| Translation invariance RMS (`shift = (100, -50, 25)`) | `0.00000000` |
| Non-linear solve time (BVH ON, 1 active / 8 active) | `2.04 ms` / `7.96 ms` per frame |
| Extreme composite stress (`sum(w) = 7.34`, 14 active shapes) | `278 -> 0` penetrating lip pairs (`9.56 ms` / frame) |
| Direct manipulation box-QP (`jawOpen = 0.5` pin recovery) | `0.500` (`in_box = yes`) |

---

## Citation

```bibtex
@inproceedings{roh2022interactive,
  title     = {Interactive Facial Expression Editing with Non-linear Blendshape Interpolation},
  author    = {Roh, Ji Hyun and Kim, Seong Uk and Jang, Hanyoung and Seol, Yeongho and Kim, Jongmin},
  booktitle = {Eurographics 2022 - Short Papers},
  year      = {2022},
  doi       = {10.2312/egs.20221035}
}
```

## License

MIT License — see [LICENSE](LICENSE).
