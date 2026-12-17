#!/usr/bin/env python3
"""Extract the triangulated ICT-FaceKit facial mask (6,706 verts, 13,120 tris)."""

import pathlib
import sys

N_VERTS = 6706
N_FACES = 6560


def extract_obj(in_path: pathlib.Path, out_path: pathlib.Path) -> None:
    """Slice first N_VERTS vertices and first N_FACES quads (triangulated)."""
    verts, tris = [], []
    with in_path.open() as f:
        for line in f:
            if line.startswith("v ") and len(verts) < N_VERTS:
                verts.append(line.strip())
            elif line.startswith("f ") and len(tris) < N_FACES * 2:
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    tris.append(f"f {idx[0]} {idx[k]} {idx[k + 1]}")
    if len(verts) != N_VERTS or len(tris) != N_FACES * 2:
        raise RuntimeError(
            f"Unexpected geometry in {in_path}: {len(verts)} verts, {len(tris)} tris"
        )
    out_path.write_text("\n".join(verts + tris) + "\n")


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <ICT-FaceKit/FaceXModel> <out_dir>", file=sys.stderr)
        return 1

    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2])
    (dst / "shapes").mkdir(parents=True, exist_ok=True)

    extract_obj(src / "generic_neutral_mesh.obj", dst / "generic_neutral_mesh.obj")

    shapes_src = (src / "shapes") if (src / "shapes").is_dir() else src
    count = 0
    for p in sorted(shapes_src.glob("*.obj")):
        if p.name == "generic_neutral_mesh.obj" or p.name.startswith("identity"):
            continue
        extract_obj(p, dst / "shapes" / p.name)
        count += 1

    print(f"Extracted neutral + {count} blendshapes -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
