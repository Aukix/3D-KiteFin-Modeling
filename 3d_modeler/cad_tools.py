"""
cad_tools.py — Parametrinen CAD-geometriageneraattori kiteboard-eville ja teknisille kappaleille.
Käyttää manifold3d- ja trimesh-kirjastoja 100% vesitiiviiden (watertight/manifold)
ja mittatarkkojen kappaleiden luomiseen 3D-tulostusta varten.

Sisältää Orca Fin -kärkitaivutuksen (Dual-radius hydrofoil curve), monipuoliset kulmasäädöt
(Sweep, Cant, Toe-in) sekä reikien automaattisen keskityksen siipiprofiilin sisään.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

try:
    import manifold3d as m3d
    _MANIFOLD_AVAILABLE = True
except ImportError:
    m3d = None
    _MANIFOLD_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════
# PRESETS FOR KITEBOARD FINS
# ═══════════════════════════════════════════════════════════════════════════

FIN_PRESETS = {
    "🐋 ORCA Fin 50mm (Big Air & Extreme Grip — Kaareva kärki)": {
        "height_mm": 50.0,
        "chord_base_mm": 135.0,
        "chord_tip_mm": 42.0,
        "thickness_mm": 9.0,
        "thickness_tip_mm": 3.2,
        "sweep_deg": 28.0,
        "cant_deg": 0.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 38.0,      # Aito Orca Fin -kärkitaivutus
        "bend_start_mm": 18.0,     # Alkaa heti pulttien yläpuolelta
        "bend_direction": "heel",  # Kantapään puolelle -> downforce
        "rake_curve": "curved",
        "profile_type": "naca0014",
        "tip_shape": "rounded",
        "mirror_side": "right",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 18.0,
        "hole_style": "standard",
    },
    "🐋 ORCA Pro 51mm (CORE / Boardschmiede Edition)": {
        "height_mm": 51.0,
        "chord_base_mm": 140.0,
        "chord_tip_mm": 44.0,
        "thickness_mm": 9.2,
        "thickness_tip_mm": 3.4,
        "sweep_deg": 30.0,
        "cant_deg": 0.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 42.0,      # Voimakkaampi pro-kaarevuus
        "bend_start_mm": 19.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca0014",
        "tip_shape": "rounded",
        "mirror_side": "right",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 18.0,
        "hole_style": "standard",
    },
    "Twintip 50mm (Standardi — paras allround-evä)": {
        "height_mm": 50.0,
        "chord_base_mm": 135.0,
        "chord_tip_mm": 42.0,
        "thickness_mm": 8.5,
        "thickness_tip_mm": 3.2,
        "sweep_deg": 28.0,
        "cant_deg": 0.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 0.0,       # Suora evä
        "bend_start_mm": 18.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca0014",
        "tip_shape": "rounded",
        "mirror_side": "symmetric",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 25.0,
        "hole_style": "standard",
    },
    "Twintip 40mm (Matala / Nopeus & Slopestyle)": {
        "height_mm": 40.0,
        "chord_base_mm": 120.0,
        "chord_tip_mm": 38.0,
        "thickness_mm": 7.5,
        "thickness_tip_mm": 2.8,
        "sweep_deg": 25.0,
        "cant_deg": 0.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 0.0,
        "bend_start_mm": 16.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca0012",
        "tip_shape": "rounded",
        "mirror_side": "symmetric",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 20.0,
        "hole_style": "standard",
    },
    "Freestyle / Grip 60mm (Maksimaalinen pito kovassa tuulessa)": {
        "height_mm": 60.0,
        "chord_base_mm": 145.0,
        "chord_tip_mm": 48.0,
        "thickness_mm": 9.0,
        "thickness_tip_mm": 3.5,
        "sweep_deg": 30.0,
        "cant_deg": 0.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 0.0,
        "bend_start_mm": 20.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca0014",
        "tip_shape": "rounded",
        "mirror_side": "symmetric",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 25.0,
        "hole_style": "standard",
    },
    "Carving / Kanttausevä (4° Cant-sivukallistus)": {
        "height_mm": 50.0,
        "chord_base_mm": 135.0,
        "chord_tip_mm": 40.0,
        "thickness_mm": 8.5,
        "thickness_tip_mm": 3.2,
        "sweep_deg": 28.0,
        "cant_deg": 4.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 0.0,
        "bend_start_mm": 18.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca0014",
        "tip_shape": "rounded",
        "mirror_side": "symmetric",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 25.0,
        "hole_style": "standard",
    },
    "Kite Surf / Directional (6.5° Cant + 3° Toe-in)": {
        "height_mm": 65.0,
        "chord_base_mm": 125.0,
        "chord_tip_mm": 38.0,
        "thickness_mm": 8.5,
        "thickness_tip_mm": 3.0,
        "sweep_deg": 32.0,
        "cant_deg": 6.5,
        "toe_deg": 3.0,
        "tip_bend_deg": 0.0,
        "bend_start_mm": 20.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca4412",
        "tip_shape": "rounded",
        "mirror_side": "right",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 20.0,
        "hole_style": "countersink",
    },
    "Wakeboard / Slider 25mm (Matala kaapeliparkkiin)": {
        "height_mm": 25.0,
        "chord_base_mm": 110.0,
        "chord_tip_mm": 35.0,
        "thickness_mm": 7.0,
        "thickness_tip_mm": 3.0,
        "sweep_deg": 20.0,
        "cant_deg": 0.0,
        "toe_deg": 0.0,
        "tip_bend_deg": 0.0,
        "bend_start_mm": 15.0,
        "bend_direction": "heel",
        "rake_curve": "curved",
        "profile_type": "naca0014",
        "tip_shape": "chopped",
        "mirror_side": "symmetric",
        "hole_count": 2,
        "hole_spacing_mm": 38.1,
        "hole_offset_x_mm": 0.0,
        "hole_diameter_mm": 5.0,
        "hole_depth_mm": 16.0,
        "hole_style": "standard",
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# NACA FOIL & CAMBER CENTER CALCULATIONS
# ═══════════════════════════════════════════════════════════════════════════

def get_foil_center_and_thickness(
    u: float,
    chord: float,
    thickness: float,
    foil_style: str = "naca0014",
) -> Tuple[float, float]:
    """
    Laskee siipiprofiilin tarkan Y-keskiviivan ja paikallisen paksuuden kohdassa u in [0, 1].
    Tämä takaa, että kiinnityspultit porataan AINA täsmälleen profiilin keskelle
    riippumatta profiilin kaarevuudesta (camber) tai toispuoleisuudesta.
    """
    u_clamped = float(np.clip(u, 0.001, 0.999))
    t_ratio = thickness / chord
    # Puolikas paksuus
    yt = 5.0 * t_ratio * (
        0.2969 * math.sqrt(u_clamped)
        - 0.1260 * u_clamped
        - 0.3516 * (u_clamped ** 2)
        + 0.2843 * (u_clamped ** 3)
        - 0.1036 * (u_clamped ** 4)
    ) * chord

    if foil_style == "flat_inside":
        # Toinen puoli suora y=0, toinen kaareva y=2*yt -> keskipiste on yt
        y_center = yt
        t_loc = 2.0 * yt
    elif "4412" in foil_style:
        # NACA 4-numeroinen camber-keskiviiva: m=0.04, p=0.4
        m, p = 0.04, 0.4
        if u_clamped < p:
            yc = (m / (p ** 2)) * (2 * p * u_clamped - u_clamped ** 2)
        else:
            yc = (m / ((1 - p) ** 2)) * ((1 - 2 * p) + 2 * p * u_clamped - u_clamped ** 2)
        y_center = yc * chord
        t_loc = 2.0 * yt
    else:
        # Symmetrinen NACA 00xx: keskipiste on aina y = 0
        y_center = 0.0
        t_loc = 2.0 * yt

    return float(y_center), float(t_loc)


def generate_naca_contour(
    chord: float,
    thickness: float,
    camber: float = 0.0,
    camber_pos: float = 0.4,
    foil_style: str = "naca0014",
    num_pts: int = 60,
    x_offset: float = 0.0,
) -> List[List[float]]:
    """Luo siipiprofiilin 2D-monikulmiona."""
    t_ratio = thickness / chord
    beta = np.linspace(0.0, np.pi, num_pts)
    x = (1.0 - np.cos(beta)) / 2.0

    yt = 5.0 * t_ratio * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * (x ** 2)
        + 0.2843 * (x ** 3)
        - 0.1036 * (x ** 4)
    )

    if foil_style == "flat_inside":
        xs = np.concatenate([x, x[::-1][1:-1]])
        ys = np.concatenate([2.0 * yt, np.zeros_like(x)[1:-1]])
    elif abs(camber) > 1e-4:
        m = camber
        p = camber_pos
        yc = np.where(
            x < p,
            (m / (p ** 2)) * (2 * p * x - x ** 2),
            (m / ((1 - p) ** 2)) * ((1 - 2 * p) + 2 * p * x - x ** 2),
        )
        dyc = np.where(
            x < p,
            (2 * m / (p ** 2)) * (p - x),
            (2 * m / ((1 - p) ** 2)) * (p - x),
        )
        theta = np.arctan(dyc)
        xu = x - yt * np.sin(theta)
        yu = yc + yt * np.cos(theta)
        xl = x + yt * np.sin(theta)
        yl = yc - yt * np.cos(theta)
        xs = np.concatenate([xu, xl[::-1][1:-1]])
        ys = np.concatenate([yu, yl[::-1][1:-1]])
    else:
        xs = np.concatenate([x, x[::-1][1:-1]])
        ys = np.concatenate([yt, -yt[::-1][1:-1]])

    xs_mm = (xs * chord) + x_offset
    ys_mm = ys * chord
    return np.column_stack([xs_mm, ys_mm]).tolist()


# ═══════════════════════════════════════════════════════════════════════════
# PARAMETRIC FIN GENERATOR (ORCA FIN + FULL ANGLE CONTROLS)
# ═══════════════════════════════════════════════════════════════════════════

def generate_kite_fin(
    height_mm: float = 50.0,
    chord_base_mm: float = 135.0,
    chord_tip_mm: float = 42.0,
    thickness_mm: float = 8.5,
    thickness_tip_mm: float = 3.2,
    # Kulmat
    sweep_deg: float = 28.0,
    cant_deg: float = 0.0,
    toe_deg: float = 0.0,
    # Orca Fin -kärkitaivutus
    tip_bend_deg: float = 0.0,          # Kärkitaivutuskulma (0 - 60 astetta)
    bend_start_mm: float = 18.0,        # Korkeus josta taivutus alkaa (pulttien yläpuolelta)
    bend_direction: str = "heel",       # "heel" (kantapään puolelle) tai "toe" (varpaiden puolelle)
    rake_curve: str = "curved",
    # Muotoilu & Puoli
    profile_type: str = "naca0014",
    tip_shape: str = "rounded",
    mirror_side: str = "symmetric",
    # Kiinnitysreiät
    hole_count: int = 2,
    hole_spacing_mm: float = 38.1,
    hole_offset_x_mm: float = 0.0,
    hole_diameter_mm: float = 5.0,
    hole_depth_mm: float = 18.0,
    hole_style: str = "standard",
    lead_offset_percent: float = 0.35,
) -> trimesh.Trimesh:
    """
    Generoi 100% vesitiiviin (manifold), mittatarkan ja aerodynaamisen kiteboard-evän.
    Tukee Orca Fin -kärkitaivutusta, viistous-, kallistus- ja aurauskulmia.
    Kiinnitysreijät keskitetään automaattisesti profiilin sisään eikä pultit koskaan
    puhkea evän kyljistä ulos.
    """
    if not _MANIFOLD_AVAILABLE:
        raise RuntimeError("manifold3d-kirjastoa ei löydy. Asenna: pip install manifold3d")

    camber = 0.0
    foil_code = "naca0014"
    if "4412" in profile_type:
        camber = 0.04
        foil_code = "naca4412"
    elif "flat" in profile_type.lower():
        foil_code = "flat_inside"
    elif "0012" in profile_type:
        foil_code = "naca0012"
    elif "0016" in profile_type:
        foil_code = "naca0016"

    # Kohdista profiili niin, että kiinnitysreikien keskipiste on x = 0
    x_offset = -chord_base_mm * lead_offset_percent

    # 1. Tyven 2D-poikkileikkaus
    contour_base = generate_naca_contour(
        chord=chord_base_mm,
        thickness=thickness_mm,
        camber=camber,
        foil_style=foil_code,
        num_pts=60,
        x_offset=x_offset,
    )
    cs = m3d.CrossSection([contour_base], m3d.FillRule.EvenOdd)

    # 2. Pursotus korkeuteen H
    if tip_shape == "pointed":
        scale_x = (chord_tip_mm * 0.45) / chord_base_mm
        scale_y = (thickness_tip_mm * 0.45) / thickness_mm
    elif tip_shape == "chopped":
        scale_x = (chord_tip_mm * 1.25) / chord_base_mm
        scale_y = thickness_tip_mm / thickness_mm
    else:  # rounded
        scale_x = chord_tip_mm / chord_base_mm
        scale_y = thickness_tip_mm / thickness_mm

    n_divs = max(35, int(height_mm * 0.9))
    body = m3d.Manifold.extrude(
        cs,
        height=float(height_mm),
        n_divisions=n_divs,
        scale_top=(float(scale_x), float(scale_y)),
    )

    # 3. Kulmat (Warp: Sweep, Cant, Toe-in ja Orca Tip Bend)
    # Suunnan määritys
    dir_mult = 1.0 if bend_direction == "heel" else -1.0
    if mirror_side == "right":
        dir_mult = -dir_mult

    eff_cant = cant_deg if mirror_side != "right" else -cant_deg
    eff_toe = toe_deg if mirror_side != "right" else -toe_deg

    cant_rad = math.radians(eff_cant)
    toe_rad = math.radians(eff_toe)
    sweep_rad = math.radians(sweep_deg)
    tip_bend_rad = math.radians(tip_bend_deg)
    H = float(height_mm)

    # Varmista, että pulttialue (z <= z_root) pysyy pystysuorassa, jotta pultit eivät puhkea
    z_root = min(float(bend_start_mm), H * 0.5)

    def warp_orca_geometry(v):
        x, y, z = v[0], v[1], v[2]
        u = z / H

        # 1. Viistous (Sweep / Rake) taaksepäin X-akselilla
        if rake_curve == "straight":
            dx = -(z * math.tan(sweep_rad))
        elif rake_curve == "elliptical":
            dx = -(chord_base_mm * 0.35 * (1.0 - math.sqrt(max(0.0, 1.0 - (u ** 2)))))
        else:  # curved
            dx = -(z * math.tan(sweep_rad) + (0.10 * chord_base_mm) * (u ** 2.2))

        # 2. Cant-kulma (Sivukallistus)
        dy_cant = z * math.tan(cant_rad)

        # 3. Orca Fin -kärkitaivutus Y-akselilla
        # Tyvialue (z <= z_root) pysyy täysin pystysuorassa (pulttien suojelu!)
        # z_root yläpuolella evä kaareutuu sulavasti kuin miekkavalaan selkäevä
        if z <= z_root or abs(tip_bend_deg) < 1e-4:
            dy_orca = 0.0
        else:
            vh = (z - z_root) / (H - z_root)
            # Dual-radius progressiivinen winglet-kaari
            dy_orca = (H - z_root) * math.sin(tip_bend_rad) * (vh ** 1.8) * dir_mult

        dy_total = dy_cant + dy_orca

        # 4. Toe-in (Aurauskulma)
        if abs(eff_toe) > 1e-4:
            x_rot = x * math.cos(toe_rad) - y * math.sin(toe_rad)
            y_rot = x * math.sin(toe_rad) + y * math.cos(toe_rad)
        else:
            x_rot, y_rot = x, y

        return (x_rot + dx, y_rot + dy_total, z)

    body_warped = body.warp(warp_orca_geometry)

    # 4. Kiinnitysreikien poraus (Tarkka keskitys siipiprofiiliin!)
    r = float(hole_diameter_mm) / 2.0
    actual_hole_depth = float(hole_depth_mm)
    if actual_hole_depth <= 0 or actual_hole_depth >= H:
        cyl_h = H + 6.0
    else:
        # Pultin reikä pidetään tyvialueen sisällä tai säädetyssä syvyydessä
        cyl_h = actual_hole_depth + 2.0
    cyl_z_start = -2.0

    holes_manifold = None
    if hole_count > 0:
        if hole_count == 2:
            x1 = -hole_spacing_mm / 2.0 + hole_offset_x_mm
            x2 = hole_spacing_mm / 2.0 + hole_offset_x_mm

            # Lasketaan siipiprofiilin todellinen Y-keskipiste kummassakin reiässä
            u1 = (x1 - x_offset) / chord_base_mm
            u2 = (x2 - x_offset) / chord_base_mm
            y1_center, _ = get_foil_center_and_thickness(u1, chord_base_mm, thickness_mm, foil_code)
            y2_center, _ = get_foil_center_and_thickness(u2, chord_base_mm, thickness_mm, foil_code)

            c1 = m3d.Manifold.cylinder(cyl_h, r, r, 36).translate([x1, y1_center, cyl_z_start])
            c2 = m3d.Manifold.cylinder(cyl_h, r, r, 36).translate([x2, y2_center, cyl_z_start])
            holes_manifold = c1 + c2

            if hole_style == "countersink":
                cs_r = r * 1.9
                cs_h = r * 1.1
                cone1 = m3d.Manifold.cylinder(cs_h, cs_r, r, 36).translate([x1, y1_center, cyl_z_start])
                cone2 = m3d.Manifold.cylinder(cs_h, cs_r, r, 36).translate([x2, y2_center, cyl_z_start])
                holes_manifold = holes_manifold + cone1 + cone2
            elif hole_style == "counterbore":
                cb_r = 4.8
                cb_h = 5.0
                cb1 = m3d.Manifold.cylinder(cb_h, cb_r, cb_r, 36).translate([x1, y1_center, cyl_z_start])
                cb2 = m3d.Manifold.cylinder(cb_h, cb_r, cb_r, 36).translate([x2, y2_center, cyl_z_start])
                holes_manifold = holes_manifold + cb1 + cb2
            elif hole_style == "insert":
                ins_r = 2.3  # 4.6mm for M5 brass heat-set insert
                ins_h = min(cyl_h, 8.0)
                ins1 = m3d.Manifold.cylinder(ins_h, ins_r, ins_r, 36).translate([x1, y1_center, cyl_z_start])
                ins2 = m3d.Manifold.cylinder(ins_h, ins_r, ins_r, 36).translate([x2, y2_center, cyl_z_start])
                holes_manifold = holes_manifold + ins1 + ins2

        elif hole_count == 1:
            x1 = hole_offset_x_mm
            u1 = (x1 - x_offset) / chord_base_mm
            y1_center, _ = get_foil_center_and_thickness(u1, chord_base_mm, thickness_mm, foil_code)

            c1 = m3d.Manifold.cylinder(cyl_h, r, r, 36).translate([x1, y1_center, cyl_z_start])
            holes_manifold = c1
            if hole_style == "countersink":
                cs_r = r * 1.9
                cs_h = r * 1.1
                cone1 = m3d.Manifold.cylinder(cs_h, cs_r, r, 36).translate([x1, y1_center, cyl_z_start])
                holes_manifold = holes_manifold + cone1
            elif hole_style == "counterbore":
                cb1 = m3d.Manifold.cylinder(5.0, 4.8, 4.8, 36).translate([x1, y1_center, cyl_z_start])
                holes_manifold = holes_manifold + cb1

    if holes_manifold is not None:
        final_manifold = body_warped - holes_manifold
    else:
        final_manifold = body_warped

    # 5. Muunna Trimesh-olioksi ja aseta pinnan normaalit
    raw_mesh = final_manifold.to_mesh()
    verts = raw_mesh.vert_properties[:, :3]
    faces = raw_mesh.tri_verts

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    # Varmista että pohja asettuu tarkalleen tasoon z = 0.0
    z_min = mesh.bounds[0, 2]
    if abs(z_min) > 1e-4:
        mesh.apply_translation([0.0, 0.0, -z_min])

    mesh.fix_normals()
    return mesh


def calculate_fin_metrics(mesh: trimesh.Trimesh) -> Dict[str, str]:
    """Laskee evän mitat, tilavuuden ja arvioidun massan eri materiaaleille."""
    extents = mesh.extents
    vol_cm3 = mesh.volume / 1000.0 if mesh.is_watertight else 0.0

    rho_petg = 1.27
    rho_pla = 1.24
    rho_tpu = 1.21

    mass_petg = vol_cm3 * rho_petg * 0.85
    mass_pla = vol_cm3 * rho_pla * 0.85
    mass_tpu = vol_cm3 * rho_tpu * 0.85

    return {
        "Pituus (X)": f"{extents[0]:.1f} mm",
        "Paksuus (Y)": f"{extents[1]:.1f} mm",
        "Korkeus (Z)": f"{extents[2]:.1f} mm",
        "Tilavuus": f"{vol_cm3:.1f} cm³",
        "Massa (PETG 80% täyttö)": f"~{mass_petg:.1f} g",
        "Massa (PLA 80% täyttö)": f"~{mass_pla:.1f} g",
        "Massa (TPU 80% täyttö)": f"~{mass_tpu:.1f} g",
        "Vesitiivis (Manifold)": "✅ Kyllä (100% tulostuskelpoinen)" if mesh.is_watertight else "⚠️ Ei",
        "Monikulmiot": f"{len(mesh.faces):,} kpl",
    }
