"""
Mesh editor — trimesh-pohjainen 3D-mallien muokkaustoiminnot
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh  # type: ignore


# ────────────────────────────────────────────────────────────────────────────
# Basic transforms
# ────────────────────────────────────────────────────────────────────────────

def scale_mesh(mesh: trimesh.Trimesh, sx: float, sy: float, sz: float) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_scale([sx, sy, sz])
    return m


def translate_mesh(mesh: trimesh.Trimesh, tx: float, ty: float, tz: float) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_translation([tx, ty, tz])
    return m


def rotate_mesh(mesh: trimesh.Trimesh, rx: float, ry: float, rz: float) -> trimesh.Trimesh:
    """Rotate by Euler angles (degrees) around X, Y, Z axes."""
    m = mesh.copy()
    for angle, axis in [(rx, [1, 0, 0]), (ry, [0, 1, 0]), (rz, [0, 0, 1])]:
        if angle != 0:
            mat = trimesh.transformations.rotation_matrix(math.radians(angle), axis)
            m.apply_transform(mat)
    return m


def center_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_translation(-m.centroid)
    return m


def normalize_mesh(mesh: trimesh.Trimesh, target_size: float = 2.0) -> trimesh.Trimesh:
    m = mesh.copy()
    extents = m.bounding_box.extents
    max_ext = max(extents)
    if max_ext > 0:
        m.apply_scale(target_size / max_ext)
    return center_mesh(m)


def flip_normals(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.faces = m.faces[:, ::-1]
    m.fix_normals()
    return m


def smooth_mesh(mesh: trimesh.Trimesh, iterations: int = 3) -> trimesh.Trimesh:
    m = mesh.copy()
    trimesh.smoothing.filter_laplacian(m, lamb=0.5, iterations=iterations)
    return m


def simplify_mesh(mesh: trimesh.Trimesh, face_count: int) -> trimesh.Trimesh:
    """Reduce polygon count. Requires open3d or pyfqmr."""
    try:
        import open3d as o3d  # type: ignore
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
        simplified = o3d_mesh.simplify_quadric_decimation(face_count)
        return trimesh.Trimesh(
            vertices=np.asarray(simplified.vertices),
            faces=np.asarray(simplified.triangles),
        )
    except ImportError:
        print("[Warning] open3d ei ole asennettu — yksinkertaistus ei käytössä.")
        return mesh


# ────────────────────────────────────────────────────────────────────────────
# AI command parser
# ────────────────────────────────────────────────────────────────────────────

_NUMBER = r"[-+]?\d*\.?\d+"


def ai_edit(mesh: trimesh.Trimesh, command: str) -> tuple[trimesh.Trimesh, str]:
    """
    Parse a natural-language edit command (Finnish or English) and apply it.
    Returns (edited_mesh, human_readable_description).
    """
    cmd = command.lower().strip()

    # ── Scale ──────────────────────────────────────────────────────────────
    m = re.search(r"(suurenn|bigger|larger|scale up|kasvat)", cmd)
    if m:
        nums = re.findall(_NUMBER, cmd)
        factor = float(nums[0]) if nums else 1.5
        return scale_mesh(mesh, factor, factor, factor), f"Skaalattu ×{factor}"

    m = re.search(r"(pienenn|smaller|scale down|pienist)", cmd)
    if m:
        nums = re.findall(_NUMBER, cmd)
        factor = float(nums[0]) if nums else 0.7
        return scale_mesh(mesh, factor, factor, factor), f"Skaalattu ×{factor}"

    # Axis-specific scale
    m = re.search(r"(venytä|stretch|elongate|pidennä).*(x|y|z)", cmd)
    if m:
        axis = m.group(2)
        nums = re.findall(_NUMBER, cmd)
        factor = float(nums[0]) if nums else 2.0
        sx, sy, sz = (factor if a == axis else 1.0 for a in "xyz")
        return scale_mesh(mesh, sx, sy, sz), f"Venytetty {axis.upper()}-akselilla ×{factor}"

    # ── Rotate ─────────────────────────────────────────────────────────────
    m = re.search(r"(käänä|pyöritä|rotate|turn|spin).*(x|y|z)?", cmd)
    if m:
        axis = m.group(2) or "y"
        nums = re.findall(_NUMBER, cmd)
        angle = float(nums[0]) if nums else 45.0
        rx = angle if axis == "x" else 0
        ry = angle if axis == "y" else 0
        rz = angle if axis == "z" else 0
        return rotate_mesh(mesh, rx, ry, rz), f"Pyöritetty {axis.upper()}-akselilla {angle}°"

    # ── Smooth ─────────────────────────────────────────────────────────────
    if re.search(r"(smooth|tasoita|pehmen)", cmd):
        nums = re.findall(_NUMBER, cmd)
        iters = int(nums[0]) if nums else 3
        return smooth_mesh(mesh, iters), f"Tasoitettu {iters} kierroksella"

    # ── Center ─────────────────────────────────────────────────────────────
    if re.search(r"(center|keskitä|keskust)", cmd):
        return center_mesh(mesh), "Keskitetty origoon"

    # ── Normalize ──────────────────────────────────────────────────────────
    if re.search(r"(normaliz|normali|tasap|fit)", cmd):
        return normalize_mesh(mesh), "Normalisoitu kokoon 2.0"

    # ── Flip ───────────────────────────────────────────────────────────────
    if re.search(r"(flip|käännä norma|invert norm)", cmd):
        return flip_normals(mesh), "Normaalit käännetty"

    # ── Simplify ───────────────────────────────────────────────────────────
    m = re.search(r"(yksinkertaist|simplify|reduce|reduc)", cmd)
    if m:
        nums = re.findall(_NUMBER, cmd)
        target = int(nums[0]) if nums else max(100, len(mesh.faces) // 2)
        return simplify_mesh(mesh, target), f"Yksinkertaistettu {target} kolmioon"

    return mesh, "Komentoa ei tunnistettu. Kokeile: 'suurenna 2x', 'pyöritä y 45', 'tasoita'."
