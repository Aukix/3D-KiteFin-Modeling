"""
Exporter — muuntaa trimesh-mallin eri formaatteihin
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import trimesh  # type: ignore
import numpy as np


FORMATS = {
    "GLB / glTF": "glb",
    "OBJ": "obj",
    "STL": "stl",
    "PLY": "ply",
}


def export_mesh(mesh: trimesh.Trimesh, fmt: str, out_dir: Optional[Path] = None) -> Path:
    """Export mesh to file. Returns path to exported file."""
    ext = FORMATS.get(fmt, fmt.lower())
    if out_dir is None:
        out_dir = Path(tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"model.{ext}"

    if ext == "glb":
        scene = trimesh.scene.Scene(geometry={"mesh": mesh})
        data = scene.export(file_type="glb")
        out_path.write_bytes(data)
    elif ext == "obj":
        data = trimesh.exchange.obj.export_obj(mesh)
        out_path.write_text(data if isinstance(data, str) else data.decode())
    elif ext == "stl":
        data = trimesh.exchange.stl.export_stl(mesh)
        out_path.write_bytes(data)
    elif ext == "ply":
        data = trimesh.exchange.ply.export_ply(mesh)
        out_path.write_bytes(data)
    else:
        raise ValueError(f"Tuntematon formaatti: {fmt}")

    return out_path


def mesh_info(mesh: trimesh.Trimesh) -> dict:
    """Return basic statistics about the mesh."""
    return {
        "Verteksejä": len(mesh.vertices),
        "Kolmioita": len(mesh.faces),
        "Tilavuus": f"{mesh.volume:.4f}" if mesh.is_watertight else "N/A (ei vesitiivis)",
        "Vesitiivis": "✅ Kyllä" if mesh.is_watertight else "❌ Ei",
        "Rajauslaatikko": " × ".join(f"{v:.3f}" for v in mesh.bounding_box.extents),
    }
