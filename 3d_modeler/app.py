"""
3D Modeler & Kite Fin CAD Studio — Gradio UI
Parametrinen kite-eväsuunnittelu, 3D-mallien tuonti ja muokkaus sekä sisäänrakennettu G-code Slicer
"""
from __future__ import annotations

import base64
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import gradio as gr
import numpy as np
import trimesh  # type: ignore

# ─── Local modules ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from editor import ai_edit, scale_mesh, rotate_mesh, translate_mesh, center_mesh, smooth_mesh
from exporter import export_mesh, mesh_info, FORMATS
from slicer import (
    slice_to_gcode, estimate_print_time,
    MATERIALS, PROFILES, PRINTERS,
)
from cad_tools import (
    generate_kite_fin, calculate_fin_metrics, FIN_PRESETS,
)


# ─── Session state & Directories ──────────────────────────────────────────
_session: dict = {"mesh": None}

EXPORT_DIR = Path(__file__).parent / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)


# ─── Helpers ─────────────────────────────────────────────────────────────

def _empty_viewer_html() -> str:
    return """
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:470px;background:radial-gradient(circle at 50% 35%, #1e293b 0%, #0a0f1d 100%);border-radius:12px;border:1px dashed #334155;color:#94a3b8;text-align:center;padding:24px;">
        <div style="font-size:46px;margin-bottom:12px">🏄</div>
        <div style="font-weight:600;font-size:16px;color:#f1f5f9;margin-bottom:6px">Kite-evä tai 3D-malli valmiina luotavaksi</div>
        <div style="font-size:13px;max-width:440px;line-height:1.5;color:#64748b">
            Valitse haluamasi evämalli alta ja klikkaa <b>🚀 Luo mittatarkka evä (CAD)</b>, tai tuo valmis STL/OBJ/GLB-malli <b>📂 Tuo malli</b> -välilehdellä!
        </div>
    </div>
    """


def _make_viewer_html(glb_bytes: bytes) -> str:
    b64 = base64.b64encode(glb_bytes).decode("ascii")
    return f"""
    <div style="position:relative;width:100%;height:470px;background:radial-gradient(circle at 50% 35%, #1e293b 0%, #0a0f1d 100%);border-radius:12px;overflow:hidden;border:1px solid #334155;box-shadow:inset 0 1px 0 rgba(255,255,255,0.1), 0 10px 25px rgba(0,0,0,0.5);">
        <model-viewer
            src="data:model/gltf-binary;base64,{b64}"
            camera-controls
            auto-rotate
            rotation-per-second="20deg"
            shadow-intensity="1.5"
            shadow-softness="0.8"
            exposure="1.15"
            environment-image="neutral"
            style="width:100%;height:100%;outline:none;"
        >
            <div slot="poster" style="display:flex;align-items:center;justify-content:center;height:100%;color:#94a3b8;font-size:14px">
                🌀 Ladataan 3D-katselinta…
            </div>
        </model-viewer>
        <div style="position:absolute;bottom:12px;left:14px;display:flex;gap:8px;z-index:10;pointer-events:none;">
            <span style="background:rgba(15,23,42,0.85);backdrop-filter:blur(8px);color:#94a3b8;border:1px solid rgba(255,255,255,0.1);border-radius:6px;padding:4px 10px;font-size:11px;font-weight:500;">
                🖱️ Vasen: Pyöritä • Oikea / Shift: Siirrä • Rulla: Zoomaa
            </span>
        </div>
    </div>
    """


def _mesh_to_viewer_data(mesh: trimesh.Trimesh) -> tuple[str, str, str]:
    """Generates centered GLB for viewing, HTML model-viewer base64, and flat-bottom STL for 3D printing."""
    m_view = mesh.copy()
    try:
        m_view.apply_translation(-m_view.centroid)
        m_view.fix_normals()
        _ = m_view.vertex_normals
        m_view.visual.material = trimesh.visual.material.PBRMaterial(
            roughnessFactor=0.45,
            metallicFactor=0.15,
            doubleSided=True,
        )
    except Exception as e:
        print(f"[Preview] Mesh prep note: {e}", flush=True)

    for old in EXPORT_DIR.glob("preview_*.glb"):
        try:
            old.unlink(missing_ok=True)
        except Exception:
            pass

    timestamp = int(time.time() * 1000)
    glb_path = EXPORT_DIR / f"preview_{timestamp}.glb"
    try:
        glb_bytes = trimesh.exchange.gltf.export_glb(m_view, include_normals=True)
    except Exception:
        scene = trimesh.scene.Scene(geometry={"mesh": m_view})
        glb_bytes = scene.export(file_type="glb")
    glb_path.write_bytes(glb_bytes)

    m_print = mesh.copy()
    try:
        z_min = m_print.bounds[0, 2]
        if abs(z_min) > 1e-4:
            m_print.apply_translation([0.0, 0.0, -z_min])
    except Exception:
        pass
    stl_path = EXPORT_DIR / f"model_{timestamp}.stl"
    try:
        stl_path.write_bytes(trimesh.exchange.stl.export_stl(m_print))
    except Exception:
        pass

    mv_html = _make_viewer_html(glb_bytes)
    return str(glb_path), mv_html, str(stl_path)


def _update_viewer_outputs(mesh: trimesh.Trimesh) -> tuple:
    """Returns 5 values: viewer (Model3D), mv_viewer (HTML), info_html (table), dl_stl (path), dl_glb (path)."""
    glb_path, mv_html, stl_path = _mesh_to_viewer_data(mesh)
    info_table = _info_html(mesh)
    return glb_path, mv_html, info_table, stl_path, glb_path


def _info_html(mesh: trimesh.Trimesh) -> str:
    info = mesh_info(mesh)
    rows = "".join(
        f"<tr><td style='padding:4px 12px 4px 4px;color:#aaa'>{k}</td>"
        f"<td style='padding:4px;font-weight:600'>{v}</td></tr>"
        for k, v in info.items()
    )
    return f"<table style='font-size:13px;border-collapse:collapse'>{rows}</table>"


# ─── CAD Fin Generator Handler ───────────────────────────────────────────

def generate_fin_ui(
    h, chord_base, chord_tip, thick, thick_tip,
    sweep, cant, toe, tip_bend, bend_start, bend_direction, rake_curve,
    prof_type, tip_shape, mirror_side,
    holes, spacing, hole_offset_x, hole_d, hole_depth, hole_style,
):
    """Parametric CAD Fin Generation with NACA math, full angle control and CSG booleans."""
    try:
        mesh = generate_kite_fin(
            height_mm=float(h),
            chord_base_mm=float(chord_base),
            chord_tip_mm=float(chord_tip),
            thickness_mm=float(thick),
            thickness_tip_mm=float(thick_tip),
            sweep_deg=float(sweep),
            cant_deg=float(cant),
            toe_deg=float(toe),
            tip_bend_deg=float(tip_bend),
            bend_start_mm=float(bend_start),
            bend_direction=bend_direction,
            rake_curve=rake_curve,
            profile_type=prof_type,
            tip_shape=tip_shape,
            mirror_side=mirror_side,
            hole_count=int(holes),
            hole_spacing_mm=float(spacing),
            hole_offset_x_mm=float(hole_offset_x),
            hole_diameter_mm=float(hole_d),
            hole_depth_mm=float(hole_depth),
            hole_style=hole_style,
        )
        _session["mesh"] = mesh

        glb_path, mv_html, stl_path = _mesh_to_viewer_data(mesh)
        metrics = calculate_fin_metrics(mesh)

        rows = "".join(
            f"<tr><td style='padding:4px 12px 4px 4px;color:#aaa'>{k}</td>"
            f"<td style='padding:4px;font-weight:600'>{v}</td></tr>"
            for k, v in metrics.items()
        )
        info_table = f"<table style='font-size:13px;border-collapse:collapse'>{rows}</table>"

        cant_label = f", Cant {cant}°" if abs(float(cant)) > 0.01 else ""
        toe_label = f", Toe-in {toe}°" if abs(float(toe)) > 0.01 else ""
        orca_label = f", 🐋 Orca-kärkitaivutus {tip_bend}° ({bend_direction})" if abs(float(tip_bend)) > 0.01 else ""
        side_label = f" ({mirror_side})" if mirror_side != "symmetric" else ""

        status_html = (
            f"<div class='info-card' style='border-left:4px solid #10b981;padding:12px;margin-top:10px'>"
            f"<div style='color:#34d399;font-weight:700;font-size:14px;margin-bottom:4px'>"
            f"✅ Mittatarkka CAD Kite-evä luotu onnistuneesti!{side_label}"
            f"</div>"
            f"<div style='color:#94a3b8;font-size:12px'>"
            f"Korkeus {h}mm, Viistous {sweep}°{cant_label}{toe_label}{orca_label}. "
            f"Pultinreiät (d={hole_d}mm @ {spacing}mm) on keskitetty turvallisesti profiilin keskelle ilman puhkeamista. "
            f"Pohja on tasainen (tarttuu tulostusalustaan ilman tukirakenteita). "
            f"Voit ladata STL-tiedoston suoraan tai siirtyä <b>🖨️ Slicer</b> -välilehdelle tulostusta varten."
            f"</div>"
            f"</div>"
        )
        return glb_path, mv_html, info_table, stl_path, glb_path, status_html
    except Exception as e:
        err = f"<div style='color:#f87171;padding:8px'>Virhe luotaessa evää: {e}</div>"
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), err


def on_preset_select(preset_name):
    p = FIN_PRESETS.get(preset_name)
    if not p:
        return [gr.skip()] * 21
    return (
        p["height_mm"],
        p["chord_base_mm"],
        p["chord_tip_mm"],
        p["thickness_mm"],
        p["thickness_tip_mm"],
        p["sweep_deg"],
        p["cant_deg"],
        p["toe_deg"],
        p.get("tip_bend_deg", 0.0),
        p.get("bend_start_mm", 18.0),
        p.get("bend_direction", "heel"),
        p["rake_curve"],
        p["profile_type"],
        p["tip_shape"],
        p["mirror_side"],
        p["hole_count"],
        p["hole_spacing_mm"],
        p["hole_offset_x_mm"],
        p["hole_diameter_mm"],
        p["hole_depth_mm"],
        p["hole_style"],
    )


def mirror_toggle(current_side):
    """Vaihda evän puoli (vasen <-> oikea) peilatun parin tekemiseksi."""
    if current_side == "right":
        return "left"
    elif current_side == "left":
        return "right"
    else:
        return "right"


# ─── Model Import & Editing Handlers ─────────────────────────────────────

def load_existing_model(file):
    if file is None:
        return gr.skip(), gr.skip(), "<span style='color:orange'>⚠ Valitse tiedosto.</span>", None, None, ""
    try:
        mesh = trimesh.load(file.name, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        _session["mesh"] = mesh
        return _update_viewer_outputs(mesh) + ("<span style='color:#34d399'>✅ Malli ladattu!</span>",)
    except Exception as e:
        return gr.skip(), gr.skip(), f"<span style='color:red'>Virhe ladattaessa: {e}</span>", None, None, ""


def apply_ai_command(command: str):
    mesh = _session.get("mesh")
    if mesh is None:
        return gr.skip(), gr.skip(), "<span style='color:red'>⚠ Luo tai lataa malli ensin.</span>", None, None, "–"
    if not command.strip():
        return _update_viewer_outputs(mesh) + ("–",)
    try:
        new_mesh, desc = ai_edit(mesh, command)
        _session["mesh"] = new_mesh
        return _update_viewer_outputs(new_mesh) + (desc,)
    except Exception as e:
        return _update_viewer_outputs(mesh) + (f"Virhe: {e}",)


def apply_transforms(sx, sy, sz, tx, ty, tz, rx, ry, rz):
    mesh = _session.get("mesh")
    if mesh is None:
        return gr.skip(), gr.skip(), "<span style='color:red'>⚠ Luo tai lataa malli ensin.</span>", None, None
    try:
        m = scale_mesh(mesh, sx, sy, sz)
        m = translate_mesh(m, tx, ty, tz)
        m = rotate_mesh(m, rx, ry, rz)
        _session["mesh"] = m
        return _update_viewer_outputs(m)
    except Exception as e:
        return gr.skip(), gr.skip(), f"Virhe: {e}", None, None


def apply_smooth(iterations):
    mesh = _session.get("mesh")
    if mesh is None:
        return gr.skip(), gr.skip(), "<span style='color:red'>⚠ Luo tai lataa malli ensin.</span>", None, None
    try:
        m = smooth_mesh(mesh, int(iterations))
        _session["mesh"] = m
        return _update_viewer_outputs(m)
    except Exception as e:
        return gr.skip(), gr.skip(), f"Virhe: {e}", None, None


def do_center():
    mesh = _session.get("mesh")
    if mesh is None:
        return gr.skip(), gr.skip(), "<span style='color:red'>⚠ Luo tai lataa malli ensin.</span>", None, None
    m = center_mesh(mesh)
    _session["mesh"] = m
    return _update_viewer_outputs(m)


def do_export(fmt: str):
    mesh = _session.get("mesh")
    if mesh is None:
        return None, "<span style='color:red'>⚠ Ei mallia vietäväksi.</span>"
    try:
        path = export_mesh(mesh, fmt, EXPORT_DIR)
        return str(path), f"<span style='color:#4ade80'>✅ Viety: {path.name}</span>"
    except Exception as e:
        return None, f"<span style='color:red'>Virhe: {e}</span>"


# ─── Slicer Handlers ──────────────────────────────────────────────────────

def _get_effective_params(
    mat_name, prof_name,
    layer_height, infill_pct, wall_count, top_bottom,
    nozzle_temp, bed_temp, print_speed,
):
    mat = MATERIALS[mat_name]
    prof = PROFILES[prof_name]
    preset_speed = round(mat.print_speed * prof.speed_factor)

    lh = float(layer_height) if layer_height else prof.layer_height
    inf = int(infill_pct) if infill_pct is not None else prof.infill_percent
    wc = max(1, int(wall_count)) if wall_count is not None else prof.wall_count
    tb = max(1, int(top_bottom)) if top_bottom is not None else prof.top_bottom_layers
    noz = int(nozzle_temp) if nozzle_temp else mat.nozzle_temp
    bed = int(bed_temp) if bed_temp is not None else mat.bed_temp
    spd = float(print_speed) if print_speed else float(preset_speed)

    is_custom = (
        abs(lh - prof.layer_height) > 0.001
        or inf != prof.infill_percent
        or wc != prof.wall_count
        or tb != prof.top_bottom_layers
        or noz != mat.nozzle_temp
        or bed != mat.bed_temp
        or abs(spd - preset_speed) > 1.0
    )

    ov = {
        "layer_height": lh,
        "infill_percent": inf,
        "wall_count": wc,
        "top_bottom_layers": tb,
        "nozzle_temp": noz,
        "bed_temp": bed,
        "print_speed": spd,
    }
    return ov, is_custom


def update_estimate(
    mat_name, prof_name, printer_name,
    layer_height, infill_pct, wall_count, top_bottom,
    nozzle_temp, bed_temp, print_speed,
):
    """Live estimate update when user changes settings."""
    mesh = _session.get("mesh")
    if mesh is None:
        return "<div class='info-card' style='color:#aaa'>⚠ Luo kite-evä tai tuo 3D-malli ensin nähdäksesi arviot.</div>"
    try:
        import copy
        mat = copy.copy(MATERIALS[mat_name])
        prof = copy.copy(PROFILES[prof_name])
        printer = PRINTERS.get(printer_name, next(iter(PRINTERS.values())))

        ov, is_custom = _get_effective_params(
            mat_name, prof_name,
            layer_height, infill_pct, wall_count, top_bottom,
            nozzle_temp, bed_temp, print_speed,
        )
        stats = estimate_print_time(mesh, mat, prof, printer, overrides=ov)
        mat_info = MATERIALS[mat_name]
        prof_info = PROFILES[prof_name]

        badge_style = (
            f"background:{mat_info.color_hex}22;color:{mat_info.color_hex};"
            f"border:1px solid {mat_info.color_hex}44;border-radius:6px;padding:3px 10px;"
            f"font-size:12px;font-weight:700"
        )
        status_tag = (
            "<span style='background:#f59e0b22;color:#f59e0b;border:1px solid #f59e0b44;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:600'>✏️ Omat asetukset käytössä</span>"
            if is_custom else
            "<span style='background:#10b98122;color:#34d399;border:1px solid #10b98144;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:600'>📋 Profiilin oletusarvot</span>"
        )

        rows = "".join(
            f"<tr><td style='padding:4px 14px 4px 4px;color:#aaa'>{k}</td>"
            f"<td style='padding:4px;font-weight:600'>{v}</td></tr>"
            for k, v in stats.items()
        )

        return (
            f"<div class='info-card'>"
            f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:8px'>"
            f"<div><span style='{badge_style}'>{mat_info.name}</span> &nbsp; "
            f"<span style='font-size:13px;font-weight:600'>{prof_info.icon} {prof_info.name}</span></div>"
            f"<div>{status_tag}</div>"
            f"</div>"
            f"<div style='color:#aaa;font-size:11px;margin-bottom:8px'>{prof_info.description}</div>"
            f"<table style='font-size:13px;border-collapse:collapse;width:100%'>{rows}</table>"
            f"</div>"
        )
    except Exception as e:
        return f"<div class='info-card' style='color:red'>Virhe: {e}</div>"


def do_slice(
    mat_name, prof_name, printer_name,
    custom_bed_x, custom_bed_y,
    layer_height, infill_pct, wall_count, top_bottom,
    nozzle_temp, bed_temp, print_speed,
    progress=gr.Progress(),
):
    mesh = _session.get("mesh")
    if mesh is None:
        return None, "<div class='info-card' style='color:#f87171'>⚠ Luo kite-evä tai lataa malli ensin.</div>"

    out_path = EXPORT_DIR / "model.gcode"
    ov, is_custom = _get_effective_params(
        mat_name, prof_name,
        layer_height, infill_pct, wall_count, top_bottom,
        nozzle_temp, bed_temp, print_speed,
    )

    def _cb(p, msg):
        progress(p, desc=msg)

    try:
        bx = float(custom_bed_x) if custom_bed_x else None
        by = float(custom_bed_y) if custom_bed_y else None
        gcode, stats = slice_to_gcode(
            mesh, mat_name, prof_name, printer_name,
            custom_bed_x=bx, custom_bed_y=by,
            overrides=ov,
            progress_cb=_cb,
        )
        out_path.write_text(gcode, encoding="utf-8")
        rows = "".join(
            f"<tr><td style='padding:4px 14px 4px 4px;color:#aaa'>{k}</td>"
            f"<td style='font-weight:600'>{v}</td></tr>"
            for k, v in stats.items()
        )
        status_tag = (
            "<div style='color:#fbbf24;font-size:11px;margin-top:6px'>⚙️ Slicattu mukautetuilla arvoilla</div>"
            if is_custom else
            "<div style='color:#34d399;font-size:11px;margin-top:6px'>📋 Slicattu profiilin oletusarvoilla</div>"
        )
        status_html = (
            f"<div class='info-card'>"
            f"<div style='color:#4ade80;font-weight:700;margin-bottom:6px'>✅ Slicing valmis! (G-code ladattavissa)</div>"
            f"<table style='font-size:13px;border-collapse:collapse;width:100%'>{rows}</table>"
            f"{status_tag}"
            f"</div>"
        )
        return str(out_path), status_html
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        return None, f"<div class='info-card' style='color:#f87171'>Virhe: {e}<br><pre style='font-size:10px'>{tb}</pre></div>"


def on_material_change(mat_name, prof_name, printer_name, lh, inf, wc, tb):
    mat = MATERIALS[mat_name]
    prof = PROFILES[prof_name]
    spd = round(mat.print_speed * prof.speed_factor)
    est = update_estimate(mat_name, prof_name, printer_name, lh, inf, wc, tb, mat.nozzle_temp, mat.bed_temp, spd)
    return mat.nozzle_temp, mat.bed_temp, spd, est


def on_profile_change(mat_name, prof_name, printer_name, noz, bed):
    mat = MATERIALS[mat_name]
    prof = PROFILES[prof_name]
    spd = round(mat.print_speed * prof.speed_factor)
    est = update_estimate(mat_name, prof_name, printer_name, prof.layer_height, prof.infill_percent, prof.wall_count, prof.top_bottom_layers, noz, bed, spd)
    return prof.layer_height, prof.infill_percent, prof.wall_count, prof.top_bottom_layers, spd, est


def on_reset_click(mat_name, prof_name, printer_name):
    mat = MATERIALS[mat_name]
    prof = PROFILES[prof_name]
    spd = round(mat.print_speed * prof.speed_factor)
    est = update_estimate(mat_name, prof_name, printer_name, prof.layer_height, prof.infill_percent, prof.wall_count, prof.top_bottom_layers, mat.nozzle_temp, mat.bed_temp, spd)
    return prof.layer_height, prof.infill_percent, prof.wall_count, prof.top_bottom_layers, mat.nozzle_temp, mat.bed_temp, spd, est


# ─── CSS ──────────────────────────────────────────────────────────────────

CSS = """
:root {
    --primary: #6366f1;
    --primary-dark: #4f46e5;
    --bg: #0b0f19;
    --surface: #131b2e;
    --surface2: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
}

body, .gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

.gr-tab-item, .tabitem { background: var(--surface) !important; }

button.primary {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
}
button.primary:hover { filter: brightness(1.15) !important; transform: translateY(-1px); }

.info-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-top: 8px;
}

label span { color: var(--muted) !important; font-size: 12px !important; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }

.status-badge {
    display: inline-block;
    background: #064e3b;
    color: #34d399;
    border: 1px solid #059669;
    border-radius: 6px;
    padding: 3px 12px;
    font-size: 12px;
    font-weight: 600;
    margin-top: 4px;
}
"""


# ─── UI ───────────────────────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(title="Kite Fin Studio & Slicer") as demo:

        gr.Markdown(
            """
# 🏄 Kite Fin Studio & 3D Slicer
**Parametrinen Kite-evä CAD • 3D-mallien tuonti ja muokkaus • Sisäänrakennettu G-code Slicer**
""",
            elem_id="header",
        )
        gr.HTML("<div class='status-badge'>⚡ Salamannopea CAD-tila aktiivinen • Manifold3D + Trimesh</div>")

        # ── Shared 3D Viewers & Quick Exports ─────────────────────────────
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tabs() as viewer_tabs:
                    with gr.Tab("🌐 3D WebGL (Google Model-Viewer)"):
                        mv_viewer = gr.HTML(value=_empty_viewer_html())
                    with gr.Tab("📐 Gradio Model3D"):
                        viewer = gr.Model3D(
                            label="Gradio 3D Katselin",
                            height=470,
                            display_mode="solid",
                            clear_color=(0.10, 0.10, 0.15, 1.0),
                        )
                with gr.Row():
                    dl_stl = gr.File(label="📥 Lataa STL (3D-tulostus)", interactive=False)
                    dl_glb = gr.File(label="📥 Lataa GLB", interactive=False)

            with gr.Column(scale=1):
                gr.Markdown("#### 📋 Mallin tiedot")
                info_html = gr.HTML("<div class='info-card'>Ei mallia ladattu.</div>")
                to_slicer_btn = gr.Button("🖨️ Avaa Slicerissa", variant="primary", size="lg")

        gr.Markdown("---")

        # ── Tabs ──────────────────────────────────────────────────────────
        with gr.Tabs() as main_tabs:

            # ── Tab 1: Parametrinen Kite-evä (CAD) ────────────────────────
            with gr.Tab("🏄 Kite-evä (Parametrinen CAD)", id="tab_cad"):
                gr.Markdown(
                    "### 🏄 Parametrinen Kiteboard-evä (CAD-tarkkuus)\n"
                    "Generoi **100% vesitiivis (manifold)**, mittatarkka ja aerodynaaminen kiteboard-evä. "
                    "Säädä evän kulmia (**Viistous / Sweep**, **Kallistus / Cant**, **Auraus / Toe-in**), "
                    "mittoja ja kiinnitysreikiä. Pohja on aina tasainen ($z = 0$) ja tarttuu tulostusalustaan ilman tukirakenteita."
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        with gr.Group():
                            gr.Markdown("#### 📋 Valmiit esiasetukset (Presets)")
                            cad_preset = gr.Dropdown(
                                choices=list(FIN_PRESETS.keys()),
                                value="Twintip 50mm (Standardi — paras allround-evä)",
                                label="Valitse valmis evämalli",
                            )

                        with gr.Group():
                            gr.Markdown("#### 📐 1. Evän mitat (Millimetrit)")
                            with gr.Row():
                                cad_h = gr.Slider(20, 100, value=50, step=1, label="📏 Korkeus (mm)")
                                cad_chord_base = gr.Slider(60, 200, value=135, step=1, label="↔️ Tyvipituus (mm)")
                            with gr.Row():
                                cad_chord_tip = gr.Slider(15, 80, value=42, step=1, label="↔️ Kärkipituus (mm)")
                                cad_thick = gr.Slider(4.0, 16.0, value=8.5, step=0.5, label="🧱 Paksuus tyvessä (mm)")
                            with gr.Row():
                                cad_thick_tip = gr.Slider(1.5, 8.0, value=3.2, step=0.2, label="🧱 Paksuus kärjessä (mm)")

                        with gr.Group():
                            gr.Markdown("#### 🔄 2. Evän kulmat & Kärjen taivutus (ORCA Fin -kaarevuus)")
                            with gr.Row():
                                cad_tip_bend = gr.Slider(
                                    0, 60, value=0, step=1,
                                    label="🐋 Kärkitaivutus / Tip Bend (°) — Orca Fin siipikaari",
                                )
                                cad_bend_start = gr.Slider(
                                    10, 35, value=18, step=1,
                                    label="📏 Taivutuksen alkukorkeus (mm) — Pulttien yläpuolelta",
                                )
                            with gr.Row():
                                cad_bend_dir = gr.Radio(
                                    choices=[
                                        ("Kantapään puolelle / Heel-side (Orca Downforce & Pito)", "heel"),
                                        ("Varpaiden puolelle / Toe-side (Lift)", "toe"),
                                    ],
                                    value="heel",
                                    label="🌊 Kärjen taivutussuunta",
                                )
                                cad_sweep = gr.Slider(
                                    10, 50, value=28, step=1,
                                    label="📐 Viistous / Sweep (°) — Taaksepäin kallistus",
                                )
                            with gr.Row():
                                cad_cant = gr.Slider(
                                    -15.0, 15.0, value=0.0, step=0.5,
                                    label="📐 Kallistuskulma / Cant (°) — Sivuttaiskallistus",
                                )
                                cad_toe = gr.Slider(
                                    -10.0, 10.0, value=0.0, step=0.5,
                                    label="📐 Aurauskulma / Toe-in (°) — Suunta keskilinjaan",
                                )
                            with gr.Row():
                                cad_rake_curve = gr.Dropdown(
                                    choices=[
                                        ("Progressiivinen kaari (Sleek curve)", "curved"),
                                        ("Suora viistous (Straight rake)", "straight"),
                                        ("Elliptinen / D-muoto (High-aspect)", "elliptical"),
                                    ],
                                    value="curved",
                                    label="🌊 Viistousmuoto (Rake style)",
                                )
                                cad_mirror = gr.Radio(
                                    choices=[
                                        ("Symmetrinen (Molemmat puolet)", "symmetric"),
                                        ("Vasen evä (Left fin)", "left"),
                                        ("Oikea evä (Right fin / Peilattu)", "right"),
                                    ],
                                    value="symmetric",
                                    label="↔️ Evän puoli (Peilaus)",
                                )
                            with gr.Row():
                                cad_mirror_btn = gr.Button("🪞 Vaihda puoli / Peilaa pari", variant="secondary")

                        with gr.Group():
                            gr.Markdown("#### 🌪️ 3. Siipiprofiili & Kärjen muotoilu")
                            with gr.Row():
                                cad_profile = gr.Dropdown(
                                    choices=[
                                        ("NACA 0014 (Symmetrinen standardi twintip)", "naca0014"),
                                        ("NACA 0012 (Ohut / nopea)", "naca0012"),
                                        ("NACA 0016 (Paksu / vakaa pito kovassa tuulessa)", "naca0016"),
                                        ("NACA 4412 (Cambered / nostetta kehittävä)", "naca4412"),
                                        ("Flat Inside (Toinen puoli suora — Aaltolauta)", "flat_inside"),
                                    ],
                                    value="naca0014",
                                    label="Siipiprofiili (Airfoil)",
                                )
                                cad_tip_shape = gr.Dropdown(
                                    choices=[
                                        ("Pyöristetty kärki (Allround)", "rounded"),
                                        ("Terävä / Kapea kärki (Racing)", "pointed"),
                                        ("Katkaistu kärki (Speed / Slalom)", "chopped"),
                                    ],
                                    value="rounded",
                                    label="Kärjen muoto",
                                )

                        with gr.Group():
                            gr.Markdown("#### 🔩 4. Kiinnitysreiät (Universal 38.1mm M5)")
                            gr.HTML(
                                "<div style='color:#a5b4fc;background:#6366f115;border:1px solid #6366f133;"
                                "border-radius:6px;padding:6px 10px;font-size:12px;margin-bottom:8px'>"
                                "💡 <b>Automaattinen keskitys:</b> Pultinreiät keskitetään aina automaattisesti siipiprofiilin "
                                "keskiviivan sisään (myös kaarevalla NACA 4412 -profiililla), ja pulttialue pysyy pystysuorassa, "
                                "jotta pultit eivät koskaan puhkea evän kyljistä ulos.</div>"
                            )
                            with gr.Row():
                                cad_holes = gr.Radio([2, 1, 0], value=2, label="Reikien määrä")
                                cad_spacing = gr.Slider(20.0, 70.0, value=38.1, step=0.1, label="Reikäväli (mm) — 38.1 mm = 1.5\" standardi")
                            with gr.Row():
                                cad_hole_offset_x = gr.Slider(-30.0, 30.0, value=0.0, step=1.0, label="Reikien siirto pituussuunnassa (X-offset mm)")
                                cad_hole_d = gr.Slider(3.0, 7.0, value=5.0, step=0.1, label="Reiän halkaisija (mm) — 5.0 mm = M5 ruuville")
                            with gr.Row():
                                cad_hole_depth = gr.Slider(0, 50, value=18, step=1, label="Reiän syvyys (mm) — 18mm standardi M5-ruuville, 0 = Läpireikä")
                                cad_hole_style = gr.Dropdown(
                                    choices=[
                                        ("Normaali lieriöreikä (Standard)", "standard"),
                                        ("Upotusviiste tasakantaruuville (Countersink)", "countersink"),
                                        ("Pultti-/mutteriupotus (Counterbore 9.5mm)", "counterbore"),
                                        ("Messinkikierreholkille (Heat-set brass insert)", "insert"),
                                    ],
                                    value="standard",
                                    label="Reiän kanta / Kiinnitystyyppi",
                                )

                        with gr.Row():
                            cad_generate_btn = gr.Button("🚀 Luo mittatarkka evä (CAD)", variant="primary", size="lg", scale=3)
                            cad_to_slicer_btn = gr.Button("🖨️ Siirry Sliceriin tulostamaan tämä evä", variant="secondary", size="lg", scale=2)
                        cad_status = gr.HTML()

                    with gr.Column(scale=1):
                        gr.Markdown("#### 💡 Evän kulmien vaikutus ajoon")
                        gr.HTML(
                            "<div class='info-card'>"
                            "<ul style='margin:0;padding-left:18px;font-size:12px;line-height:1.7;color:#cbd5e1'>"
                            "<li><b>🐋 Orca Fin -kärkitaivutus:</b> 35–45° taivutus kantapään puolelle luo voimakkaan hydrodynaamisen downforcen ("
                            "imee laudan kantin veteen), eliminoiden luiston ja antaen maksimaalisen kanttauksen Big Air -ponnistukseen!</li>"
                            "<li><b>Viistous (Sweep / Rake):</b> Suuri kulma (30–35°) antaa suuntavakautta ja estää kaislojen tarttumista. Pieni kulma (20–25°) tekee laudasta ketterämmän.</li>"
                            "<li><b>Kallistuskulma (Cant):</b> Kallistus ulospäin (3–7°) antaa paremman kanttauskulman aaltolaudoissa.</li>"
                            "<li><b>Aurauskulma (Toe-in):</b> Evän kääntäminen 1–3° kohti keulan keskilinjaa tehostaa käännösten aloitusta.</li>"
                            "<li><b>Pohjan tasoitus:</b> Pohja pysyy tasaisena ($z = 0$) kulmista huolimatta, joten evä tulostuu suoraan tulostusalustalta ilman tukiainetta!</li>"
                            "<li><b>Suositeltu materiaali:</b> <b>PETG</b> tai <b>TPU (95A)</b>. Käytä <b>Kestävä (80% infill, 5 seinämää)</b> -asetusta.</li>"
                            "</ul>"
                            "</div>"
                        )

                cad_preset.change(
                    on_preset_select,
                    inputs=[cad_preset],
                    outputs=[
                        cad_h, cad_chord_base, cad_chord_tip,
                        cad_thick, cad_thick_tip, cad_sweep,
                        cad_cant, cad_toe, cad_tip_bend, cad_bend_start, cad_bend_dir,
                        cad_rake_curve, cad_profile, cad_tip_shape, cad_mirror,
                        cad_holes, cad_spacing, cad_hole_offset_x,
                        cad_hole_d, cad_hole_depth, cad_hole_style,
                    ],
                )

                cad_mirror_btn.click(
                    mirror_toggle,
                    inputs=[cad_mirror],
                    outputs=[cad_mirror],
                )

                _cad_inputs = [
                    cad_h, cad_chord_base, cad_chord_tip,
                    cad_thick, cad_thick_tip, cad_sweep,
                    cad_cant, cad_toe, cad_tip_bend, cad_bend_start, cad_bend_dir,
                    cad_rake_curve, cad_profile, cad_tip_shape, cad_mirror,
                    cad_holes, cad_spacing, cad_hole_offset_x,
                    cad_hole_d, cad_hole_depth, cad_hole_style,
                ]
                cad_generate_btn.click(
                    generate_fin_ui,
                    inputs=_cad_inputs,
                    outputs=[viewer, mv_viewer, info_html, dl_stl, dl_glb, cad_status],
                )

            # ── Tab 2: Tuo malli ──────────────────────────────────────────
            with gr.Tab("📂 Tuo malli", id="tab_load"):
                gr.Markdown(
                    "### 📂 Tuo valmis 3D-malli\n"
                    "Lataa olemassa oleva 3D-malli muokattavaksi tai suoraan tulostettavaksi Slicerissa."
                )
                file_input = gr.File(
                    label="Lataa OBJ / GLB / STL / PLY / FBX",
                    file_types=[".obj", ".glb", ".gltf", ".stl", ".ply", ".fbx"],
                )
                load_btn = gr.Button("📂 Lataa malli", variant="primary")
                load_status = gr.HTML()
                load_btn.click(
                    load_existing_model,
                    inputs=[file_input],
                    outputs=[viewer, mv_viewer, info_html, dl_stl, dl_glb, load_status],
                )

            # ── Tab 3: Muokkaus ───────────────────────────────────────────
            with gr.Tab("✏️ Mallin muokkaus", id="tab_edit"):
                gr.Markdown("### ✏️ Muokkaa aktiivista 3D-mallia")
                with gr.Accordion("🤖 Tekstikomennot", open=True):
                    with gr.Row():
                        ai_cmd = gr.Textbox(
                            label="Komento",
                            placeholder="esim. 'suurenna 2x', 'pyöritä y 90', 'tasoita', 'venytä z 3'…",
                            scale=4,
                        )
                        ai_btn = gr.Button("▶ Aja", variant="primary", scale=1)
                    ai_result = gr.Textbox(label="Tulos", interactive=False)
                    ai_btn.click(
                        apply_ai_command,
                        inputs=[ai_cmd],
                        outputs=[viewer, mv_viewer, info_html, dl_stl, dl_glb, ai_result],
                    )

                with gr.Accordion("⚙️ Manuaaliset muunnokset", open=False):
                    gr.Markdown("**Skaalaus**")
                    with gr.Row():
                        sx = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Skaalaus X")
                        sy = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Skaalaus Y")
                        sz = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Skaalaus Z")
                    gr.Markdown("**Siirto (mm)**")
                    with gr.Row():
                        tx = gr.Slider(-50.0, 50.0, value=0.0, step=1.0, label="Siirto X (mm)")
                        ty = gr.Slider(-50.0, 50.0, value=0.0, step=1.0, label="Siirto Y (mm)")
                        tz = gr.Slider(-50.0, 50.0, value=0.0, step=1.0, label="Siirto Z (mm)")
                    gr.Markdown("**Pyöritys (astetta)**")
                    with gr.Row():
                        rx = gr.Slider(-180, 180, value=0, step=5, label="Pyöritys X (°)")
                        ry = gr.Slider(-180, 180, value=0, step=5, label="Pyöritys Y (°)")
                        rz = gr.Slider(-180, 180, value=0, step=5, label="Pyöritys Z (°)")
                    transform_btn = gr.Button("▶ Sovella muunnokset", variant="primary")
                    transform_btn.click(
                        apply_transforms,
                        inputs=[sx, sy, sz, tx, ty, tz, rx, ry, rz],
                        outputs=[viewer, mv_viewer, info_html, dl_stl, dl_glb],
                    )

                with gr.Accordion("🔧 Geometriatyökalut", open=False):
                    with gr.Row():
                        smooth_iter = gr.Slider(1, 20, value=3, step=1, label="Tasoituskerrat")
                        smooth_btn = gr.Button("✨ Tasoita verkko", variant="secondary")
                    center_btn = gr.Button("📍 Keskitä origoon", variant="secondary")
                    smooth_btn.click(apply_smooth, inputs=[smooth_iter], outputs=[viewer, mv_viewer, info_html, dl_stl, dl_glb])
                    center_btn.click(do_center, outputs=[viewer, mv_viewer, info_html, dl_stl, dl_glb])

            # ── Tab 4: Vienti ─────────────────────────────────────────────
            with gr.Tab("💾 Vienti", id="tab_export"):
                gr.Markdown("### 💾 Vie aktiivinen 3D-malli tiedostona")
                with gr.Row():
                    fmt_radio = gr.Radio(
                        choices=list(FORMATS.keys()),
                        value="STL (3D-tulostus)",
                        label="Formaatti",
                    )
                    export_btn = gr.Button("⬇️ Vie tiedostona", variant="primary")
                export_file = gr.File(label="Ladattava tiedosto", interactive=False)
                export_status = gr.HTML()
                export_btn.click(
                    do_export,
                    inputs=[fmt_radio],
                    outputs=[export_file, export_status],
                )

            # ── Tab 5: Slicer 🖨️ ──────────────────────────────────────────
            with gr.Tab("🖨️ Slicer", id="tab_slicer") as slice_tab:
                gr.Markdown(
                    "### 🖨️ 3D-tulostin Slicer\n"
                    "Valitse materiaali ja profiili tai hienosäädä asetukset itse — generoi G-code suoraan tulostimellesi."
                )

                with gr.Row():
                    # ── Left column: settings ─────────────────────────────
                    with gr.Column(scale=2):

                        with gr.Group():
                            gr.Markdown("#### 🧵 Materiaali")
                            slice_material = gr.Dropdown(
                                choices=list(MATERIALS.keys()),
                                value="PETG",
                                label="Materiaali",
                            )
                            gr.HTML(
                                "<div style='display:flex;gap:8px;flex-wrap:wrap;margin:4px 0'>"
                                + "".join(
                                    f"<span style='background:{m.color_hex}22;color:{m.color_hex};"
                                    f"border:1px solid {m.color_hex}55;border-radius:6px;"
                                    f"padding:2px 8px;font-size:11px;cursor:pointer'>"
                                    f"{m.name} ({m.nozzle_temp}°/{m.bed_temp}°)</span>"
                                    for m in MATERIALS.values()
                                )
                                + "</div>"
                            )

                        with gr.Group():
                            gr.Markdown("#### ⚙️ Tulostusprofiili")
                            slice_profile = gr.Dropdown(
                                choices=list(PROFILES.keys()),
                                value="Kestävä",
                                label="Profiili",
                            )
                            # Profile badges
                            gr.HTML(
                                "<div style='display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:4px 0'>"
                                + "".join(
                                    f"<div style='background:#1a1a24;border:1px solid #2e2e40;"
                                    f"border-radius:8px;padding:8px 10px'>"
                                    f"<span style='font-size:18px'>{p.icon}</span> "
                                    f"<span style='font-weight:600;font-size:13px'>{p.name}</span><br>"
                                    f"<span style='color:#888;font-size:11px'>{p.description}</span>"
                                    f"</div>"
                                    for p in PROFILES.values()
                                )
                                + "</div>"
                            )

                        with gr.Group():
                            gr.Markdown("#### 🖨️ Tulostin")
                            slice_printer = gr.Dropdown(
                                choices=list(PRINTERS.keys()),
                                value="Generic 220×220 (Ender 3 / 3 Pro)",
                                label="Tulostin",
                            )
                            with gr.Row():
                                slice_bed_x = gr.Number(
                                    label="Alustan leveys (mm)",
                                    value=None,
                                    placeholder="Automaattinen",
                                    precision=0,
                                )
                                slice_bed_y = gr.Number(
                                    label="Alustan syvyys (mm)",
                                    value=None,
                                    placeholder="Automaattinen",
                                    precision=0,
                                )

                        with gr.Accordion("🔧 Asetusten hienosäätö (kerros, infill, seinämät, lämmöt, nopeus)", open=True):
                            gr.Markdown(
                                "<span style='color:#aaa;font-size:12px'>"
                                "Muokkaa vapaasti mitä tahansa arvoa alta. Arviot ja G-code päivittyvät valintojesi mukaan!"
                                "</span>"
                            )
                            gr.Markdown("**Tulostuslaatu & Rakenne**")
                            with gr.Row():
                                ov_layer = gr.Slider(
                                    0.05, 0.40, value=0.12, step=0.01,
                                    label="📏 Kerroskorkeus (mm)",
                                )
                                ov_infill = gr.Slider(
                                    0, 100, value=80, step=5,
                                    label="🧱 Infill-tiheys (%) — 80% = Erittäin kestävä",
                                )
                            with gr.Row():
                                ov_walls = gr.Slider(
                                    1, 10, value=5, step=1,
                                    label="🛡️ Seinämät / perimetrit (kpl)",
                                )
                                ov_topbot = gr.Slider(
                                    1, 12, value=5, step=1,
                                    label="📦 Ylä- ja alakerrokset (kpl)",
                                )
                            gr.Markdown("**Lämpötilat & Nopeus**")
                            with gr.Row():
                                ov_nozzle = gr.Slider(
                                    150, 300, value=235, step=5,
                                    label="🔥 Suuttimen lämpötila (°C)",
                                )
                                ov_bed = gr.Slider(
                                    0, 130, value=80, step=5,
                                    label="♨️ Alustan lämpötila (°C)",
                                )
                            with gr.Row():
                                ov_speed = gr.Slider(
                                    10, 150, value=30, step=5,
                                    label="🚀 Tulostusnopeus (mm/s)",
                                )
                                reset_btn = gr.Button("↺ Palauta valitun profiilin arvot", variant="secondary")

                        estimate_btn = gr.Button("🔄 Päivitä arvio", variant="secondary")
                        slice_btn = gr.Button("⚡ Slice! (Generoi G-code)", variant="primary", size="lg")

                    # ── Right column: estimate + download ─────────────────
                    with gr.Column(scale=1):
                        gr.Markdown("#### 📊 Arvio")
                        slice_estimate = gr.HTML(
                            "<div class='info-card' style='color:#888'>Luo tai tuo malli ensin nähdäksesi arviot.</div>"
                        )
                        gr.Markdown("#### 💾 Lataa G-code")
                        slice_file = gr.File(
                            label="G-code tiedosto",
                            interactive=False,
                        )
                        slice_status = gr.HTML()

                _estimate_inputs = [
                    slice_material, slice_profile, slice_printer,
                    ov_layer, ov_infill, ov_walls, ov_topbot,
                    ov_nozzle, ov_bed, ov_speed,
                ]
                _slice_inputs = [
                    slice_material, slice_profile, slice_printer,
                    slice_bed_x, slice_bed_y,
                    ov_layer, ov_infill, ov_walls, ov_topbot,
                    ov_nozzle, ov_bed, ov_speed,
                ]

                # Material change updates nozzle temp, bed temp, speed, and estimate
                slice_material.change(
                    on_material_change,
                    inputs=[slice_material, slice_profile, slice_printer, ov_layer, ov_infill, ov_walls, ov_topbot],
                    outputs=[ov_nozzle, ov_bed, ov_speed, slice_estimate],
                )

                # Profile change updates layer height, infill, walls, top/bottom, speed, and estimate
                slice_profile.change(
                    on_profile_change,
                    inputs=[slice_material, slice_profile, slice_printer, ov_nozzle, ov_bed],
                    outputs=[ov_layer, ov_infill, ov_walls, ov_topbot, ov_speed, slice_estimate],
                )

                # Reset button restores defaults of the currently selected profile
                reset_btn.click(
                    on_reset_click,
                    inputs=[slice_material, slice_profile, slice_printer],
                    outputs=[ov_layer, ov_infill, ov_walls, ov_topbot, ov_nozzle, ov_bed, ov_speed, slice_estimate],
                )

                # Live updates on override sliders
                for comp in [ov_layer, ov_infill, ov_walls, ov_topbot, ov_nozzle, ov_bed, ov_speed]:
                    comp.change(
                        update_estimate,
                        inputs=_estimate_inputs,
                        outputs=[slice_estimate],
                    )

                estimate_btn.click(
                    update_estimate,
                    inputs=_estimate_inputs,
                    outputs=[slice_estimate],
                )

                slice_btn.click(
                    do_slice,
                    inputs=_slice_inputs,
                    outputs=[slice_file, slice_status],
                )

                # Tab switching & Estimate update to Slicer
                def _go_to_slicer(*args):
                    est = update_estimate(*args)
                    return est, gr.update(selected="tab_slicer")

                to_slicer_btn.click(
                    _go_to_slicer,
                    inputs=_estimate_inputs,
                    outputs=[slice_estimate, main_tabs],
                )

                cad_to_slicer_btn.click(
                    _go_to_slicer,
                    inputs=_estimate_inputs,
                    outputs=[slice_estimate, main_tabs],
                )

        gr.Markdown(
            "<div style='text-align:center;color:#555;font-size:12px;margin-top:24px'>"
            "Kite Fin Studio & Slicer • Powered by Manifold3D + Trimesh + Google Model-Viewer + Gradio"
            "</div>"
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        inbrowser=True,
        share=False,
        show_error=True,
        css=CSS,
        head="""
        <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.4.0/model-viewer.min.js"></script>
        """,
        allowed_paths=[str(EXPORT_DIR), str(STATIC_DIR), str(Path(tempfile.gettempdir()))],
        theme=gr.themes.Default(
            primary_hue="indigo",
            neutral_hue="slate",
        ),
    )
