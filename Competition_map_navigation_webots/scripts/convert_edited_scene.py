#!/usr/bin/env python3
"""Convert edited_lab_mesh.ply (OptiTrack Motive Y-up) to Webots OBJ+MTL+PNG (Crazyflie Z-up).

Coordinate transform (proper SO(3) rotation, det = +1, matches setpoints.json / axis_calibration_6.json):
    x_cf = -x_motive
    y_cf = +z_motive
    z_cf = +y_motive

Because Webots' PBR/Phong shaders do not render per-vertex colors, each face's average
RGB color is mapped to a texel center in a 512x512 RGB color-cube atlas PNG (64x64x64).
"""

import struct
import zlib
from pathlib import Path

import numpy as np

SOURCE_PLY = Path(
    "/Users/tlala/work/RoboticsSpecialization-UPenn-AerialRobotics/"
    "realsense_3d_reconstruction/captures/session_20261130_225715/"
    "slam_optitrack_3cm/edited/edited_lab_mesh.ply"
)
OUT_DIR = Path(__file__).resolve().parents[1] / "meshes" / "edited_lab"


def write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB array as a standard PNG using only stdlib."""
    h, w, c = rgb.shape
    assert c == 3 and rgb.dtype == np.uint8

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def build_color_cube_atlas() -> np.ndarray:
    """Build a 512x512 RGB image packing a 64x64x64 color cube (8x8 tiles of 64x64)."""
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    ramp = np.round(np.arange(64) * 255.0 / 63.0).astype(np.uint8)
    for b6 in range(64):
        tx = b6 % 8
        ty = b6 // 8
        y0, x0 = ty * 64, tx * 64
        img[y0 : y0 + 64, x0 : x0 + 64, 0] = ramp[None, :]  # R along X
        img[y0 : y0 + 64, x0 : x0 + 64, 1] = ramp[:, None]  # G along Y
        img[y0 : y0 + 64, x0 : x0 + 64, 2] = ramp[b6]       # B per tile
    return img


def load_ply(path: Path):
    with path.open("rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii")
            header.append(line.strip())
            if line.strip() == "end_header":
                break
        n_verts = int([h for h in header if h.startswith("element vertex")][0].split()[-1])
        n_faces = int([h for h in header if h.startswith("element face")][0].split()[-1])
        v_dtype = np.dtype([
            ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
            ("nx", "<f8"), ("ny", "<f8"), ("nz", "<f8"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        verts = np.frombuffer(f.read(n_verts * v_dtype.itemsize), dtype=v_dtype)
        f_dtype = np.dtype([("cnt", "u1"), ("i0", "<u4"), ("i1", "<u4"), ("i2", "<u4")])
        faces = np.frombuffer(f.read(n_faces * f_dtype.itemsize), dtype=f_dtype)
    assert np.all(faces["cnt"] == 3), "Expected triangular mesh"
    return verts, faces


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verts, faces = load_ply(SOURCE_PLY)

    # Transform Motive Y-up -> Crazyflie Z-up: x_cf = -x_m, y_cf = +z_m, z_cf = +y_m
    xyz = np.column_stack([-verts["x"], verts["z"], verts["y"]])
    nrm = np.column_stack([-verts["nx"], verts["nz"], verts["ny"]])
    nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nrm_len > 1e-9, nrm / np.maximum(nrm_len, 1e-9), np.array([0.0, 0.0, 1.0]))

    rgb = np.column_stack([verts["r"], verts["g"], verts["b"]]).astype(np.int32)
    i0 = faces["i0"]
    i1 = faces["i1"]
    i2 = faces["i2"]

    # Average RGB per triangle, quantize to 6-bit (0..63)
    face_rgb = (rgb[i0] + rgb[i1] + rgb[i2] + 1) // 3
    r6 = np.clip(np.round(face_rgb[:, 0] * 63.0 / 255.0).astype(np.int32), 0, 63)
    g6 = np.clip(np.round(face_rgb[:, 1] * 63.0 / 255.0).astype(np.int32), 0, 63)
    b6 = np.clip(np.round(face_rgb[:, 2] * 63.0 / 255.0).astype(np.int32), 0, 63)

    # Deduplicate used color codes to keep vt table compact
    codes = (b6 << 12) | (g6 << 6) | r6
    unique_codes, face_vt_idx = np.unique(codes, return_inverse=True)

    # Write 512x512 RGB color atlas PNG
    png_path = OUT_DIR / "edited_lab_colors.png"
    write_png_rgb(png_path, build_color_cube_atlas())

    # Write MTL
    mtl_path = OUT_DIR / "edited_lab_mesh.mtl"
    mtl_path.write_text(
        "# Material for edited_lab_mesh.obj\n"
        "newmtl edited_lab_mat\n"
        "Ka 0.25 0.25 0.25\n"
        "Kd 1.00 1.00 1.00\n"
        "Ks 0.00 0.00 0.00\n"
        "Ns 10.0\n"
        "d 1.0\n"
        "illum 1\n"
        "map_Kd edited_lab_colors.png\n",
        encoding="utf-8",
    )

    # Write OBJ
    obj_path = OUT_DIR / "edited_lab_mesh.obj"
    with obj_path.open("w", encoding="utf-8") as f:
        f.write("# Converted from edited_lab_mesh.ply (Motive Y-up -> Crazyflie Z-up)\n")
        f.write("mtllib edited_lab_mesh.mtl\n")
        f.write("o edited_lab_mesh\n")
        f.write("usemtl edited_lab_mat\n")

        # Vertices (1 mm precision on 3 cm TSDF scan; compact for GitHub web UI)
        v_lines = [f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in xyz]
        f.writelines(v_lines)

        # UVs (one per unique quantized color)
        u_r6 = unique_codes & 63
        u_g6 = (unique_codes >> 6) & 63
        u_b6 = (unique_codes >> 12) & 63
        px = (u_b6 % 8) * 64 + u_r6
        py = (u_b6 // 8) * 64 + u_g6
        us = (px + 0.5) / 512.0
        vs = 1.0 - (py + 0.5) / 512.0
        vt_lines = [f"vt {u:.5f} {v:.5f}\n" for u, v in zip(us, vs)]
        f.writelines(vt_lines)

        # Faces (1-indexed; Webots CadShape/Assimp computes normals from winding)
        f_lines = [
            f"f {a + 1}/{t + 1} {b + 1}/{t + 1} {c + 1}/{t + 1}\n"
            for a, b, c, t in zip(i0, i1, i2, face_vt_idx)
        ]
        f.writelines(f_lines)

    print(f"Wrote {obj_path} ({obj_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {mtl_path} and {png_path} ({png_path.stat().st_size / 1e3:.1f} KB)")
    print(f"Vertices: {len(xyz)}, Faces: {len(i0)}, Unique colors: {len(unique_codes)}")
    print(f"CF Z-up bounds: min={xyz.min(axis=0).round(3)}, max={xyz.max(axis=0).round(3)}")


if __name__ == "__main__":
    main()
