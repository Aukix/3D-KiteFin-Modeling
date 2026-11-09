"""
3D Generator module — teksti→3D ja kuva→3D Shap-E:llä
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

# ─── Model cache directory ──────────────────────────────────────────────────
# Always use the project's shap_e_model_cache folder regardless of cwd
CACHE_DIR = str(Path(__file__).parent / "shap_e_model_cache")

# ─── Shap-E availability check ─────────────────────────────────────────────
_SHAPE_AVAILABLE = False
try:
    import torch
    from shap_e.diffusion.sample import sample_latents
    from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
    from shap_e.models.download import load_model, load_config
    from shap_e.util.notebooks import create_pan_cameras, decode_latent_mesh
    _SHAPE_AVAILABLE = True
except ImportError:
    pass


# ─── tqdm intercept for Gradio progress ────────────────────────────────────

class _GradioTqdm:
    """
    Drop-in replacement for tqdm that routes step progress to a callback.
    callback(pct: float 0-1, msg: str, eta_str: str)
    """
    _callback: Optional[Callable] = None

    def __init__(self, iterable=None, total=None, desc="", **kwargs):
        self._iter = iterable
        self._total = total
        if self._total is None and iterable is not None and hasattr(iterable, "__len__"):
            self._total = len(iterable)
        self._n = 0
        self._start = time.time()

    def _notify(self):
        if _GradioTqdm._callback and self._total and self._total > 0:
            # Scale diffusion steps across 15% -> 92% of total progress bar
            pct = 0.15 + (self._n / self._total) * 0.77
            elapsed = time.time() - self._start
            if self._n > 0:
                step_time = elapsed / self._n
                rem_steps = self._total - self._n
                eta_secs = max(0.0, step_time * rem_steps)
                if eta_secs >= 60:
                    eta_str = f"{int(eta_secs // 60)}min {int(eta_secs % 60):02d}s"
                else:
                    eta_str = f"{int(eta_secs)}s"
            else:
                eta_str = "–"
            _GradioTqdm._callback(pct, f"Diffuusioaskel {self._n}/{self._total}", eta_str)

    def __iter__(self):
        for item in self._iter:
            yield item
            self._n += 1
            self._notify()

    def update(self, n=1):
        self._n += n
        self._notify()

    def close(self): pass
    def set_postfix(self, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


@contextlib.contextmanager
def _patch_tqdm_for_gradio(callback: Optional[Callable]):
    """
    Context manager that temporarily replaces tqdm so that
    Shap-E's internal diffusion loop forwards step progress to *callback*.
    """
    import tqdm as _tqdm_pkg
    import tqdm.auto as _tqdm_auto

    orig = _tqdm_pkg.tqdm
    orig_auto = _tqdm_auto.tqdm
    _GradioTqdm._callback = callback

    try:
        _tqdm_pkg.tqdm = _GradioTqdm          # type: ignore[attr-defined]
        _tqdm_auto.tqdm = _GradioTqdm         # type: ignore[attr-defined]
        try:
            import shap_e.diffusion.sample as _sm
            if hasattr(_sm, "tqdm"):
                _sm.tqdm = _GradioTqdm
        except Exception:
            pass
        yield
    finally:
        _tqdm_pkg.tqdm = orig
        _tqdm_auto.tqdm = orig_auto
        try:
            import shap_e.diffusion.sample as _sm
            if hasattr(_sm, "tqdm"):
                _sm.tqdm = orig_auto
        except Exception:
            pass
        _GradioTqdm._callback = None


# ─── Fallback: procedural mesh generator ───────────────────────────────────
def _make_fallback_mesh(keyword: str) -> "trimesh.Trimesh":
    """Simple procedural shapes when Shap-E is not available."""
    import trimesh  # type: ignore

    kw = keyword.lower()
    if any(w in kw for w in ["sphere", "pallo", "ball"]):
        return trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    if any(w in kw for w in ["cylinder", "sylinteri", "tube", "putki"]):
        return trimesh.creation.cylinder(radius=0.5, height=2.0, sections=32)
    if any(w in kw for w in ["cone", "kartio"]):
        return trimesh.creation.cone(radius=0.6, height=1.5, sections=32)
    if any(w in kw for w in ["torus", "rengas", "donut"]):
        return trimesh.creation.torus(major_radius=1.0, minor_radius=0.3)
    # Default: box / cube
    return trimesh.creation.box(extents=[1.5, 1.5, 1.5])


def _get_compute_device():
    """Detect and return the best available compute device (CUDA -> DirectML -> CPU)."""
    # 1. CUDA (NVIDIA)
    try:
        import torch
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            return torch.device("cuda"), f"NVIDIA GPU ({dev_name})", "cuda"
    except Exception:
        pass

    # 2. DirectML (AMD Radeon / Intel Arc)
    try:
        import torch_directml
        if torch_directml.is_available():
            dml_dev = torch_directml.device()
            dev_name = torch_directml.device_name(0) if torch_directml.device_count() > 0 else "DirectML"
            return dml_dev, f"AMD GPU ({dev_name.strip()}) DirectML", "directml"
    except Exception:
        pass

    # 3. CPU fallback
    try:
        import torch
        threads = os.cpu_count() or 6
        torch.set_num_threads(threads)
    except Exception:
        pass
    return torch.device("cpu"), "CPU (monisäie)", "cpu"


def _move_model_to_device(model, device):
    """Safely move PyTorch model to device, handling Shap-E's internal CLIP models."""
    if str(device).startswith("cpu"):
        return model
    model = model.to(device)
    if hasattr(model, "wrapped"):
        _move_model_to_device(model.wrapped, device)
    if hasattr(model, "clip"):
        clip_wrapper = model.clip
        if hasattr(clip_wrapper, "model"):
            clip_wrapper.model = clip_wrapper.model.to(device)
            clip_wrapper.model.device = device
            if hasattr(clip_wrapper.model, "clip_model"):
                clip_wrapper.model.clip_model = clip_wrapper.model.clip_model.to(device)
    return model


class ShapeGenerator:
    """Wraps Shap-E text/image → 3D pipeline with GPU/DirectML/CPU acceleration."""

    def __init__(self):
        self._device = None
        self._device_name = "Tuntematon"
        self._device_kind = "cpu"
        self._xm = None
        self._model_text = None
        self._model_img = None
        self._diffusion = None

    @property
    def device_info(self) -> str:
        if self._device is None:
            _, name, _ = _get_compute_device()
            return name
        return self._device_name

    def _init_device(self):
        if self._device is None:
            self._device, self._device_name, self._device_kind = _get_compute_device()
            print(f"[Shap-E] Using compute device: {self._device_name}", flush=True)

    def _ensure_transmitter(self, status_cb: Optional[Callable] = None):
        if self._xm is not None:
            return
        if status_cb:
            status_cb(0.02, "Ladataan 3D-dekooderia muistiin...", "n. 15s")
        print("[Shap-E] Loading transmitter decoder...", flush=True)
        # Keep transmitter on CPU to preserve GPU VRAM (decoding is fast on CPU)
        self._xm = load_model("transmitter", device="cpu", cache_dir=CACHE_DIR)

    def _ensure_diffusion(self):
        if self._diffusion is not None:
            return
        self._diffusion = diffusion_from_config(load_config("diffusion", cache_dir=CACHE_DIR))

    def _ensure_text_model(self, status_cb: Optional[Callable] = None):
        if not _SHAPE_AVAILABLE:
            return
        self._init_device()
        self._ensure_transmitter(status_cb)
        self._ensure_diffusion()
        if self._model_text is not None:
            return
        if status_cb:
            status_cb(0.06, f"Ladataan tekstimallia muistiin (vain 1. kerralla)...", "n. 30s")
        print(f"[Shap-E] Loading text300M model...", flush=True)
        raw = load_model("text300M", device="cpu", cache_dir=CACHE_DIR)
        if status_cb:
            status_cb(0.12, f"Siirretään malli näytönohjaimelle ({self._device_name})...", "n. 5s")
        self._model_text = _move_model_to_device(raw, self._device)
        print(f"[Shap-E] Text model ready on {self._device_name}.", flush=True)

    def _ensure_image_model(self, status_cb: Optional[Callable] = None):
        if not _SHAPE_AVAILABLE:
            return
        self._init_device()
        self._ensure_transmitter(status_cb)
        self._ensure_diffusion()
        if self._model_img is not None:
            return
        if status_cb:
            status_cb(0.06, f"Ladataan kuvamallia muistiin (vain 1. kerralla)...", "n. 30s")
        print(f"[Shap-E] Loading image300M model...", flush=True)
        raw = load_model("image300M", device="cpu", cache_dir=CACHE_DIR)
        if status_cb:
            status_cb(0.12, f"Siirretään malli näytönohjaimelle ({self._device_name})...", "n. 5s")
        self._model_img = _move_model_to_device(raw, self._device)
        print(f"[Shap-E] Image model ready on {self._device_name}.", flush=True)

    # ── public API ─────────────────────────────────────────────────────────
    def from_text(
        self,
        prompt: str,
        steps: int = 32,
        seed: int = 0,
        progress_cb: Optional[Callable] = None,
    ) -> "trimesh.Trimesh":
        import trimesh  # type: ignore

        if not _SHAPE_AVAILABLE:
            print("[Fallback] Shap-E ei saatavilla — käytetään menetelmämallia.")
            return _make_fallback_mesh(prompt)

        import torch
        if progress_cb:
            progress_cb(0.01, f"Valmistellaan laitteistoa ({self.device_info})...", "–")

        self._ensure_text_model(progress_cb)
        torch.manual_seed(seed)
        use_fp16 = self._device_kind == "cuda"

        if progress_cb:
            progress_cb(0.15, "Aloitetaan 3D-diffuusiolaskenta...", "–")

        with torch.no_grad():
            with _patch_tqdm_for_gradio(progress_cb):
                latents = sample_latents(
                    batch_size=1,
                    model=self._model_text,
                    diffusion=self._diffusion,
                    guidance_scale=15.0,
                    model_kwargs=dict(texts=[prompt]),
                    progress=True,
                    clip_denoised=True,
                    use_fp16=use_fp16,
                    use_karras=True,
                    karras_steps=steps,
                    sigma_min=1e-3,
                    sigma_max=160,
                    s_churn=0,
                )

        if progress_cb:
            progress_cb(0.93, "Puretaan 3D-verkkorakenne muotoon (marching cubes)...", "n. 5s")

        mesh = decode_latent_mesh(self._xm, latents[0].to("cpu")).tri_mesh()

        if progress_cb:
            progress_cb(0.98, "Viimeistellään verkkorakenne ja pintavärit...", "1s")

        vertices = np.array(list(zip(mesh.verts[:, 0], mesh.verts[:, 1], mesh.verts[:, 2])))
        faces = np.array(list(zip(mesh.faces[:, 0], mesh.faces[:, 1], mesh.faces[:, 2])))
        colors = None
        if hasattr(mesh, "vertex_channels") and "R" in mesh.vertex_channels:
            r = mesh.vertex_channels["R"]
            g = mesh.vertex_channels["G"]
            b = mesh.vertex_channels["B"]
            colors = (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)
        tm = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors)

        if progress_cb:
            progress_cb(1.0, "3D-malli valmis!", "0s")
        return tm

    def from_image(
        self,
        image: Image.Image,
        steps: int = 32,
        seed: int = 0,
        progress_cb: Optional[Callable] = None,
    ) -> "trimesh.Trimesh":
        import trimesh  # type: ignore

        if not _SHAPE_AVAILABLE:
            print("[Fallback] Shap-E ei saatavilla — käytetään menetelmämallia.")
            return _make_fallback_mesh("sphere")

        import torch
        if progress_cb:
            progress_cb(0.01, f"Valmistellaan laitteistoa ({self.device_info})...", "–")

        self._ensure_image_model(progress_cb)
        torch.manual_seed(seed)
        use_fp16 = self._device_kind == "cuda"

        if progress_cb:
            progress_cb(0.15, "Aloitetaan 3D-diffuusiolaskenta...", "–")

        with torch.no_grad():
            with _patch_tqdm_for_gradio(progress_cb):
                latents = sample_latents(
                    batch_size=1,
                    model=self._model_img,
                    diffusion=self._diffusion,
                    guidance_scale=3.0,
                    model_kwargs=dict(images=[image]),
                    progress=True,
                    clip_denoised=True,
                    use_fp16=use_fp16,
                    use_karras=True,
                    karras_steps=steps,
                    sigma_min=1e-3,
                    sigma_max=160,
                    s_churn=0,
                )

        if progress_cb:
            progress_cb(0.93, "Puretaan 3D-verkkorakenne muotoon (marching cubes)...", "n. 5s")

        mesh = decode_latent_mesh(self._xm, latents[0].to("cpu")).tri_mesh()

        if progress_cb:
            progress_cb(0.98, "Viimeistellään verkkorakenne...", "1s")

        vertices = np.array(list(zip(mesh.verts[:, 0], mesh.verts[:, 1], mesh.verts[:, 2])))
        faces = np.array(list(zip(mesh.faces[:, 0], mesh.faces[:, 1], mesh.faces[:, 2])))
        tm = trimesh.Trimesh(vertices=vertices, faces=faces)

        if progress_cb:
            progress_cb(1.0, "3D-malli valmis!", "0s")
        return tm


# Singleton
_generator: Optional[ShapeGenerator] = None


def get_generator() -> ShapeGenerator:
    global _generator
    if _generator is None:
        _generator = ShapeGenerator()
    return _generator
