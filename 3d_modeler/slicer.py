"""
slicer.py — Sisäänrakennettu 3D-tulostin slicer
Tuottaa G-code-tiedoston trimesh-mallista.

Tuetut ominaisuudet:
  - Kerrosleikkaus (trimesh.intersections)
  - Ääriviivat (perimeters / walls)
  - Grid-infill (risti, vaihtuva suunta per kerros)
  - Ylä/alakerrokset (solid top/bottom)
  - Materiaaliprofiilit: PLA, PETG, TPU, ABS, ASA
  - Tulostusprofiilit: Perusmalli, Kestävä, Kevyt, Tarkka, Nopea
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import trimesh
import trimesh.intersections


# ═══════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MaterialPreset:
    name: str
    nozzle_temp: int          # °C
    bed_temp: int             # °C
    print_speed: int          # mm/s
    travel_speed: int         # mm/s
    fan_speed: int            # 0–255 (0=off, 255=full)
    retraction_distance: float  # mm
    retraction_speed: int     # mm/s
    first_layer_speed: int    # mm/s
    first_layer_temp_offset: int  # °C added to nozzle_temp for first layer
    description: str
    color_hex: str            # UI badge color


@dataclass
class PrintProfile:
    name: str
    layer_height: float       # mm
    first_layer_height: float # mm
    infill_percent: int       # 0–100
    wall_count: int
    top_bottom_layers: int
    speed_factor: float       # multiplied with material print_speed
    description: str
    icon: str


@dataclass
class PrinterConfig:
    bed_x: float = 220.0      # mm
    bed_y: float = 220.0      # mm
    bed_z: float = 250.0      # mm
    nozzle_diameter: float = 0.4  # mm
    filament_diameter: float = 1.75  # mm
    name: str = "Generic FDM"


# ═══════════════════════════════════════════════════════════════════════════
# PRESETS
# ═══════════════════════════════════════════════════════════════════════════

MATERIALS: dict[str, MaterialPreset] = {
    "PLA": MaterialPreset(
        name="PLA",
        nozzle_temp=215, bed_temp=60,
        print_speed=50, travel_speed=120,
        fan_speed=255, retraction_distance=6.5, retraction_speed=45,
        first_layer_speed=25, first_layer_temp_offset=5,
        description="Helpoin tulostaa. Hyvä tarkkuus, hauras.",
        color_hex="#60a5fa",
    ),
    "PLA+": MaterialPreset(
        name="PLA+",
        nozzle_temp=220, bed_temp=60,
        print_speed=50, travel_speed=120,
        fan_speed=255, retraction_distance=6.5, retraction_speed=45,
        first_layer_speed=25, first_layer_temp_offset=5,
        description="PLA:ta sitkeämpi, yhtä helppo tulostaa.",
        color_hex="#34d399",
    ),
    "PETG": MaterialPreset(
        name="PETG",
        nozzle_temp=235, bed_temp=80,
        print_speed=40, travel_speed=100,
        fan_speed=128, retraction_distance=7.0, retraction_speed=40,
        first_layer_speed=20, first_layer_temp_offset=0,
        description="Vahva ja joustava. Hyvä mekaanisiin osiin.",
        color_hex="#f59e0b",
    ),
    "TPU": MaterialPreset(
        name="TPU",
        nozzle_temp=225, bed_temp=40,
        print_speed=20, travel_speed=60,
        fan_speed=200, retraction_distance=2.0, retraction_speed=25,
        first_layer_speed=15, first_layer_temp_offset=0,
        description="Joustava. Sopii tiivisteisiin ja suojiin.",
        color_hex="#a78bfa",
    ),
    "ABS": MaterialPreset(
        name="ABS",
        nozzle_temp=240, bed_temp=100,
        print_speed=45, travel_speed=120,
        fan_speed=0, retraction_distance=6.0, retraction_speed=40,
        first_layer_speed=20, first_layer_temp_offset=5,
        description="Kestää lämpöä. Vaatii suljetun tulostimen.",
        color_hex="#f87171",
    ),
    "ASA": MaterialPreset(
        name="ASA",
        nozzle_temp=245, bed_temp=100,
        print_speed=45, travel_speed=120,
        fan_speed=0, retraction_distance=6.0, retraction_speed=40,
        first_layer_speed=20, first_layer_temp_offset=5,
        description="UV-kestävä ABS. Ulkokäyttöön.",
        color_hex="#fb923c",
    ),
}

PROFILES: dict[str, PrintProfile] = {
    "Perusmalli": PrintProfile(
        name="Perusmalli",
        layer_height=0.2, first_layer_height=0.3,
        infill_percent=15, wall_count=2, top_bottom_layers=3,
        speed_factor=1.0,
        description="Hyvä tasapaino laadun ja nopeuden välillä.",
        icon="⚖️",
    ),
    "Kestävä": PrintProfile(
        name="Kestävä",
        layer_height=0.12, first_layer_height=0.2,
        infill_percent=80, wall_count=5, top_bottom_layers=6,
        speed_factor=0.65,
        description="Maksimaalinen lujuus. 80% infill, 5 seinämää, ohut kerros.",
        icon="💪",
    ),
    "Kevyt": PrintProfile(
        name="Kevyt",
        layer_height=0.25, first_layer_height=0.35,
        infill_percent=5, wall_count=1, top_bottom_layers=2,
        speed_factor=1.2,
        description="Minimaalinen materiaali. Nopea, mutta heikko.",
        icon="🪶",
    ),
    "Tarkka": PrintProfile(
        name="Tarkka",
        layer_height=0.1, first_layer_height=0.15,
        infill_percent=25, wall_count=3, top_bottom_layers=4,
        speed_factor=0.6,
        description="Korkea resoluutio. Hidas mutta yksityiskohtainen.",
        icon="🔬",
    ),
    "Nopea": PrintProfile(
        name="Nopea",
        layer_height=0.3, first_layer_height=0.4,
        infill_percent=10, wall_count=2, top_bottom_layers=2,
        speed_factor=1.5,
        description="Nopein vaihtoehto. Karkea laatu.",
        icon="⚡",
    ),
}

PRINTERS: dict[str, PrinterConfig] = {
    "Generic 220×220 (Ender 3 / 3 Pro)": PrinterConfig(
        bed_x=220, bed_y=220, bed_z=250, name="Ender 3"
    ),
    "Generic 235×235 (Ender 3 V2/S1)": PrinterConfig(
        bed_x=235, bed_y=235, bed_z=270, name="Ender 3 V2"
    ),
    "Prusa MK3/MK4 (250×210)": PrinterConfig(
        bed_x=250, bed_y=210, bed_z=210, name="Prusa MK3"
    ),
    "Bambu Lab A1 (256×256)": PrinterConfig(
        bed_x=256, bed_y=256, bed_z=256, name="Bambu A1"
    ),
    "Bambu Lab X1/P1 (256×256)": PrinterConfig(
        bed_x=256, bed_y=256, bed_z=256, name="Bambu X1"
    ),
    "Voron 2.4 / Trident 300": PrinterConfig(
        bed_x=300, bed_y=300, bed_z=280, name="Voron 300"
    ),
    "Mukautettu": PrinterConfig(
        bed_x=220, bed_y=220, bed_z=250, name="Mukautettu"
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# SLICER ENGINE
# ═══════════════════════════════════════════════════════════════════════════

def _extrusion_amount(
    length_mm: float,
    layer_height: float,
    line_width: float,
    filament_diameter: float,
) -> float:
    """Calculate filament extrusion amount (mm) for a given line."""
    area = layer_height * line_width
    filament_area = math.pi * (filament_diameter / 2) ** 2
    return (length_mm * area) / filament_area


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _slice_at_height(mesh: trimesh.Trimesh, z: float) -> list[np.ndarray]:
    """Return list of closed contours at height z. Each contour: (N,2) array."""
    plane_origin = np.array([0.0, 0.0, z])
    plane_normal = np.array([0.0, 0.0, 1.0])
    try:
        section = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
    except Exception:
        return []
    if section is None:
        return []
    # Convert to 2D paths
    try:
        path2d, _ = section.to_planar()
    except Exception:
        return []
    contours = []
    for entity in path2d.entities:
        pts = path2d.vertices[entity.points]
        if len(pts) >= 3:
            contours.append(pts.astype(np.float32))
    return contours


def _grid_infill(
    contours: list[np.ndarray],
    layer_idx: int,
    infill_spacing: float,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate grid infill lines clipped to contour bounding box (simplified)."""
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    if not contours:
        return lines

    angle = (layer_idx % 2) * 90.0  # alternate 0° and 90°
    rad = math.radians(angle)

    xmin, ymin = bounds_min[0], bounds_min[1]
    xmax, ymax = bounds_max[0], bounds_max[1]

    if angle == 0:
        # Horizontal lines
        y = ymin + infill_spacing / 2
        while y < ymax:
            lines.append((
                np.array([xmin, y], dtype=np.float32),
                np.array([xmax, y], dtype=np.float32),
            ))
            y += infill_spacing
    else:
        # Vertical lines
        x = xmin + infill_spacing / 2
        while x < xmax:
            lines.append((
                np.array([x, ymin], dtype=np.float32),
                np.array([x, ymax], dtype=np.float32),
            ))
            x += infill_spacing

    return lines


def _is_solid_layer(
    layer_idx: int,
    total_layers: int,
    top_bottom: int,
) -> bool:
    return layer_idx < top_bottom or layer_idx >= total_layers - top_bottom


# ═══════════════════════════════════════════════════════════════════════════
# GCODE BUILDER
# ═══════════════════════════════════════════════════════════════════════════

class GCodeBuilder:
    def __init__(self, mat: MaterialPreset, prof: PrintProfile, printer: PrinterConfig):
        self.mat = mat
        self.prof = prof
        self.printer = printer
        self._buf = io.StringIO()
        self._e = 0.0          # total extrusion
        self._pos = np.array([0.0, 0.0, 0.0])
        self._speed = mat.print_speed * prof.speed_factor

        self.line_width = printer.nozzle_diameter * 1.2
        self.layer_h = prof.layer_height
        self.filament_dia = printer.filament_diameter

    def _w(self, line: str):
        self._buf.write(line + "\n")

    def _move(self, x: float = None, y: float = None, z: float = None,
              speed_mmps: float = None, comment: str = ""):
        parts = ["G1"]
        if x is not None:
            parts.append(f"X{x:.3f}")
            self._pos[0] = x
        if y is not None:
            parts.append(f"Y{y:.3f}")
            self._pos[1] = y
        if z is not None:
            parts.append(f"Z{z:.3f}")
            self._pos[2] = z
        spd = (speed_mmps or self._speed) * 60  # mm/s → mm/min
        parts.append(f"F{spd:.0f}")
        if comment:
            parts.append(f"; {comment}")
        self._w(" ".join(parts))

    def _extrude_line(self, p1: np.ndarray, p2: np.ndarray, speed_mmps: float = None):
        dist = _dist(p1, p2)
        if dist < 0.01:
            return
        e_delta = _extrusion_amount(dist, self.layer_h, self.line_width, self.filament_dia)
        self._e += e_delta
        spd = (speed_mmps or self._speed) * 60
        self._w(f"G1 X{p2[0]:.3f} Y{p2[1]:.3f} E{self._e:.5f} F{spd:.0f}")
        self._pos[0], self._pos[1] = p2[0], p2[1]

    def _travel(self, x: float, y: float, comment: str = ""):
        # Retract
        self._e -= self.mat.retraction_distance
        self._w(f"G1 E{self._e:.5f} F{self.mat.retraction_speed * 60:.0f} ; retract")
        # Travel
        self._move(x=x, y=y, speed_mmps=self.mat.travel_speed, comment=comment)
        # Un-retract
        self._e += self.mat.retraction_distance
        self._w(f"G1 E{self._e:.5f} F{self.mat.retraction_speed * 60:.0f} ; unretract")

    def start_gcode(self, total_layers: int):
        mat, prof, pr = self.mat, self.prof, self.printer
        nozzle_first = mat.nozzle_temp + mat.first_layer_temp_offset
        self._w(f"; ====================================================")
        self._w(f"; 3D Modeler G-Code")
        self._w(f"; Materiaali : {mat.name}")
        self._w(f"; Profiili   : {prof.name}")
        self._w(f"; Tulostin   : {pr.name}")
        self._w(f"; Kerroksia  : {total_layers}")
        self._w(f"; Kerroskorku: {prof.layer_height} mm")
        self._w(f"; Infill     : {prof.infill_percent}%")
        self._w(f"; Seinämät   : {prof.wall_count}")
        self._w(f"; ====================================================")
        self._w(f"G28 ; Home all axes")
        self._w(f"G92 E0 ; Reset extruder")
        self._w(f"M104 S{nozzle_first} ; Preheat nozzle (ei odota)")
        self._w(f"M140 S{mat.bed_temp} ; Preheat bed (ei odota)")
        self._w(f"M190 S{mat.bed_temp} ; Odota bed lämpötila")
        self._w(f"M109 S{nozzle_first} ; Odota nozzle (1. kerros)")
        self._w(f"G92 E0")
        self._w(f"; --- Puhdistusviiva ---")
        self._w(f"G1 Z0.3 F3000")
        self._w(f"G1 X10 Y20 F5000")
        self._w(f"G1 X10 Y180 E15 F1500")
        self._w(f"G1 X10.4 Y180")
        self._w(f"G1 X10.4 Y20 E30 F1500")
        self._w(f"G92 E0")
        self._w(f"M107 ; Fan off (1. kerros)")
        if mat.fan_speed > 0:
            self._w(f"; Fan käynnistyy 2. kerroksella")

    def end_gcode(self):
        mat = self.mat
        self._w(f"; --- Lopetus ---")
        self._w(f"G91 ; Suhteellinen sijainti")
        self._w(f"G1 Z5 F3000 ; Nosta nozzle")
        self._w(f"G90 ; Absoluuttinen sijainti")
        self._w(f"G1 X0 Y{self.printer.bed_y:.0f} F6000 ; Esitä malli")
        self._w(f"M104 S0 ; Sammuta nozzle")
        self._w(f"M140 S0 ; Sammuta bed")
        self._w(f"M84 ; Sammuta moottorit")
        self._w(f"; === Tulostus valmis ===")

    def layer_change(self, z: float, layer_idx: int):
        mat = self.mat
        self._w(f"\n; === Kerros {layer_idx + 1} z={z:.3f} ===")
        self._move(z=z + self.layer_h, speed_mmps=10)
        if layer_idx == 1 and mat.fan_speed > 0:
            self._w(f"M106 S{mat.fan_speed} ; Fan päälle")
        if layer_idx == 1 and mat.nozzle_temp != mat.nozzle_temp + mat.first_layer_temp_offset:
            self._w(f"M104 S{mat.nozzle_temp} ; Normalilämpötila")

    def write_contour(self, contour: np.ndarray, speed_mmps: float = None):
        if len(contour) < 2:
            return
        # Travel to start
        self._travel(contour[0][0], contour[0][1], "perimeter start")
        for pt in contour[1:]:
            self._extrude_line(self._pos[:2], pt, speed_mmps)
        # Close loop
        self._extrude_line(self._pos[:2], contour[0], speed_mmps)

    def write_infill_lines(self, lines: list[tuple], speed_mmps: float = None):
        for p1, p2 in lines:
            self._travel(p1[0], p1[1], "infill travel")
            self._extrude_line(p1, p2, speed_mmps)

    def getvalue(self) -> str:
        return self._buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════
# PUBLIC SLICE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def estimate_print_time(
    mesh: trimesh.Trimesh,
    mat: MaterialPreset,
    prof: PrintProfile,
    printer: PrinterConfig,
    overrides: dict | None = None,
) -> dict:
    """Quick estimate without full slicing. overrides can patch any prof/mat field."""
    import copy, dataclasses
    mat = copy.copy(mat)
    prof = copy.copy(prof)
    ov = overrides or {}

    # Apply overrides
    if ov.get("layer_height"):
        prof.layer_height = float(ov["layer_height"])
    if ov.get("infill_percent") is not None:
        prof.infill_percent = int(ov["infill_percent"])
    if ov.get("wall_count") is not None:
        prof.wall_count = int(ov["wall_count"])
    if ov.get("top_bottom_layers") is not None:
        prof.top_bottom_layers = int(ov["top_bottom_layers"])
    if ov.get("nozzle_temp"):
        mat.nozzle_temp = int(ov["nozzle_temp"])
    if ov.get("bed_temp"):
        mat.bed_temp = int(ov["bed_temp"])
    if ov.get("print_speed"):
        mat.print_speed = float(ov["print_speed"])
        prof.speed_factor = 1.0  # speed is now absolute

    bounds = mesh.bounds
    height = bounds[1][2] - bounds[0][2]
    total_layers = max(1, int(height / prof.layer_height))

    footprint = (bounds[1][0] - bounds[0][0]) * (bounds[1][1] - bounds[0][1])  # mm²
    perimeter_per_layer = 2 * math.pi * math.sqrt(footprint / math.pi) * prof.wall_count
    infill_per_layer = footprint * (prof.infill_percent / 100)

    speed = mat.print_speed * prof.speed_factor * 1000  # mm/min
    travel_time = (perimeter_per_layer * total_layers) / speed  # minutes
    infill_time = (infill_per_layer * total_layers) / (10 * speed)

    total_min = travel_time + infill_time
    hh = int(total_min * 60 // 3600)
    mm = int((total_min * 60 % 3600) // 60)

    vol_cm3 = mesh.volume / 1000 if mesh.is_watertight else footprint * height / 1000
    filament_g = vol_cm3 * (prof.infill_percent / 100 + 0.3) * 1.24  # ~PLA density

    return {
        "Kerroksia": total_layers,
        "Kerroset": f"{prof.layer_height:.2f} mm / 1. kerros {prof.first_layer_height:.2f} mm",
        "Korkeus": f"{height:.1f} mm",
        "Infill": f"{prof.infill_percent}%",
        "Seinämät": prof.wall_count,
        "Suutin": f"{mat.nozzle_temp}°C",
        "Alusta": f"{mat.bed_temp}°C",
        "Nopeus": f"{mat.print_speed * prof.speed_factor:.0f} mm/s",
        "Arvioitu aika": f"~{hh}h {mm}min",
        "Filamentti": f"~{filament_g:.1f} g",
    }



def slice_to_gcode(
    mesh: trimesh.Trimesh,
    material_name: str,
    profile_name: str,
    printer_name: str,
    custom_bed_x: float = None,
    custom_bed_y: float = None,
    overrides: dict | None = None,
    progress_cb=None,
) -> tuple[str, dict]:
    """
    Slice mesh and return (gcode_string, stats_dict).
    overrides: dict with optional keys layer_height, infill_percent, wall_count,
               top_bottom_layers, nozzle_temp, bed_temp, print_speed.
    progress_cb(float 0..1, str description) — optional progress callback.
    """
    import copy
    mat = copy.copy(MATERIALS[material_name])
    prof = copy.copy(PROFILES[profile_name])
    ov = overrides or {}

    # Apply user overrides on top of preset
    if ov.get("layer_height"):
        lh = float(ov["layer_height"])
        prof.layer_height = lh
        prof.first_layer_height = round(lh * 1.5, 3)
    if ov.get("infill_percent") is not None:
        prof.infill_percent = int(ov["infill_percent"])
    if ov.get("wall_count") is not None:
        prof.wall_count = max(1, int(ov["wall_count"]))
    if ov.get("top_bottom_layers") is not None:
        prof.top_bottom_layers = max(1, int(ov["top_bottom_layers"]))
    if ov.get("nozzle_temp"):
        mat.nozzle_temp = int(ov["nozzle_temp"])
        mat.first_layer_temp_offset = 0  # user set exact temp
    if ov.get("bed_temp"):
        mat.bed_temp = int(ov["bed_temp"])
    if ov.get("print_speed"):
        mat.print_speed = float(ov["print_speed"])
        prof.speed_factor = 1.0

    # Graceful fallback: if printer not found, use first one
    if printer_name in PRINTERS:
        printer = copy.copy(PRINTERS[printer_name])
    else:
        printer = copy.copy(next(iter(PRINTERS.values())))
    if custom_bed_x:
        printer.bed_x = float(custom_bed_x)
    if custom_bed_y:
        printer.bed_y = float(custom_bed_y)

    def _progress(p, msg):
        if progress_cb:
            progress_cb(p, msg)


    # ── Prepare mesh ─────────────────────────────────────────────────────
    _progress(0.02, "Valmistellaan mallia…")
    m = mesh.copy()

    # Center on bed
    bounds = m.bounds
    cx = (bounds[1][0] + bounds[0][0]) / 2
    cy = (bounds[1][1] + bounds[0][1]) / 2
    cz = bounds[0][2]
    m.apply_translation([
        printer.bed_x / 2 - cx,
        printer.bed_y / 2 - cy,
        -cz,
    ])

    bounds = m.bounds
    height = bounds[1][2] - bounds[0][2]
    zmin = bounds[0][2]

    layer_heights = [prof.first_layer_height]
    z = prof.first_layer_height
    while z < height - prof.layer_height / 2:
        z += prof.layer_height
        layer_heights.append(z)
    total_layers = len(layer_heights)

    # ── Estimate ─────────────────────────────────────────────────────────
    stats = estimate_print_time(m, mat, prof, printer)
    stats["Kerroksia"] = total_layers

    # Infill spacing from infill %
    line_width = printer.nozzle_diameter * 1.2
    if prof.infill_percent > 0:
        infill_spacing = line_width / (prof.infill_percent / 100)
        infill_spacing = max(line_width, infill_spacing)
    else:
        infill_spacing = 9999.0

    bounds_min = bounds[0][:2]
    bounds_max = bounds[1][:2]

    # ── Build G-code ─────────────────────────────────────────────────────
    builder = GCodeBuilder(mat, prof, printer)
    builder.start_gcode(total_layers)

    first_layer_speed = mat.first_layer_speed
    normal_speed = mat.print_speed * prof.speed_factor

    for i, z in enumerate(layer_heights):
        _progress(0.05 + 0.90 * (i / total_layers), f"Kerros {i+1}/{total_layers}")

        builder.layer_change(z, i)
        speed = first_layer_speed if i == 0 else normal_speed

        # Slice at midpoint of layer
        z_slice = z + prof.layer_height * 0.5
        contours = _slice_at_height(m, z_slice)

        if not contours:
            continue

        # Perimeters (outer → inner)
        for wall in range(prof.wall_count):
            offset = wall * line_width
            for contour in contours:
                # Inset contour by offset (simplified: just write original)
                builder.write_contour(contour, speed_mmps=speed)

        # Infill
        if _is_solid_layer(i, total_layers, prof.top_bottom_layers):
            # Solid infill (100%)
            solid_lines = _grid_infill(contours, i, line_width, bounds_min, bounds_max)
            builder.write_infill_lines(solid_lines, speed_mmps=speed * 1.2)
        elif prof.infill_percent > 0:
            infill_lines = _grid_infill(contours, i, infill_spacing, bounds_min, bounds_max)
            builder.write_infill_lines(infill_lines, speed_mmps=speed * 1.3)

    builder.end_gcode()
    _progress(1.0, "Valmis!")

    return builder.getvalue(), stats
