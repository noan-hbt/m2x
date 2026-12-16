"""M2X v2 · Pont Vision B1 (`vision_bridge.py`) pour modèles multimodaux (Qwen3.5-4B-VL / Ministral 3 VL).

Capture uniquement l'écran de la fenêtre Minecraft du joueur (`256×144` JPEG, ~10 Kio, 100 % B1)
afin d'enrichir les décisions de construction, d'exploration et de jugement esthétique sans aucune
donnée serveur cachée.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import io
import sys
from typing import Optional, Tuple

from PIL import Image, ImageGrab


def find_minecraft_window_bbox() -> Optional[Tuple[int, int, int, int]]:
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        found: list[Tuple[int, int, int, int]] = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def _enum_proc(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if "minecraft" in buf.value.lower():
                rect = ctypes.wintypes.RECT()
                if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    if (rect.right - rect.left) >= 320 and (rect.bottom - rect.top) >= 200:
                        found.append((rect.left, rect.top, rect.right, rect.bottom))
                        return False
            return True

        user32.EnumWindows(_enum_proc, 0)
        return found[0] if found else None
    except Exception:
        return None


def encode_pil_image_to_data_url(
    img: Image.Image,
    width: int = 256,
    height: int = 144,
    jpeg_quality: int = 72,
) -> str:
    rgb = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def capture_minecraft_b1_frame(width: int = 256, height: int = 144) -> Optional[str]:
    try:
        bbox = find_minecraft_window_bbox()
        img = ImageGrab.grab(bbox=bbox) if bbox is not None else ImageGrab.grab()
        return encode_pil_image_to_data_url(img, width=width, height=height)
    except Exception:
        return None
