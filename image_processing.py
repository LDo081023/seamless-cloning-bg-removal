"""Image segmentation and natural compositing utilities for the project."""

from __future__ import annotations

from io import BytesIO
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to an OpenCV BGR image."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Không thể đọc ảnh. Vui lòng chọn PNG/JPG hợp lệ.")
    return image


def decode_image_with_alpha(
    data: bytes,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode an image and preserve its alpha channel when present."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Không thể đọc ảnh. Vui lòng chọn PNG/JPG hợp lệ.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), None
    if image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3]
    return image[:, :, :3], None


def encode_png(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Không thể mã hóa ảnh kết quả.")
    return encoded.tobytes()


def _alpha_to_bgr_mask(alpha: np.ndarray) -> np.ndarray:
    return np.where(alpha > 16, cv2.GC_FGD, cv2.GC_BGD).astype(np.uint8)


def remove_background_traditional(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate a foreground mask using GrabCut and return BGR image + alpha."""
    height, width = image.shape[:2]
    margin_x = max(1, int(width * 0.05))
    margin_y = max(1, int(height * 0.05))
    rectangle = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y),
    )
    mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_RECT,
    )
    alpha = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    alpha = cv2.medianBlur(alpha, 5)
    return image, alpha


def remove_background_ai(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Use rembg when available. Import is local so the traditional mode stays lightweight."""
    try:
        from rembg import remove
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài rembg. Chạy `pip install rembg` hoặc chọn chế độ truyền thống."
        ) from exc

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = remove(Image.fromarray(rgb))
    rgba = np.array(result.convert("RGBA"))
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    return bgr, rgba[:, :, 3]


def make_rgba(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.dstack((image, alpha))


def resize_foreground(
    foreground: np.ndarray, alpha: np.ndarray, scale: float
) -> Tuple[np.ndarray, np.ndarray]:
    if scale <= 0:
        raise ValueError("Tỷ lệ foreground phải lớn hơn 0.")
    height, width = foreground.shape[:2]
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return (
        cv2.resize(foreground, new_size, interpolation=interpolation),
        cv2.resize(alpha, new_size, interpolation=interpolation),
    )


def _centered_roi(
    background: np.ndarray, foreground: np.ndarray, x: int, y: int
) -> Tuple[int, int, int, int]:
    bg_h, bg_w = background.shape[:2]
    fg_h, fg_w = foreground.shape[:2]
    x = min(max(0, x), max(0, bg_w - fg_w))
    y = min(max(0, y), max(0, bg_h - fg_h))
    return x, y, min(fg_w, bg_w - x), min(fg_h, bg_h - y)


def alpha_composite(
    background: np.ndarray,
    foreground: np.ndarray,
    alpha: np.ndarray,
    x: int,
    y: int,
) -> np.ndarray:
    """Place foreground with alpha compositing, clipping it to the canvas."""
    x, y, width, height = _centered_roi(background, foreground, x, y)
    if width <= 0 or height <= 0:
        return background.copy()
    result = background.copy()
    fg = foreground[:height, :width].astype(np.float32)
    mask = (alpha[:height, :width].astype(np.float32) / 255.0)[:, :, None]
    base = result[y : y + height, x : x + width].astype(np.float32)
    result[y : y + height, x : x + width] = np.clip(
        fg * mask + base * (1.0 - mask), 0, 255
    ).astype(np.uint8)
    return result


def seamless_clone(
    background: np.ndarray,
    foreground: np.ndarray,
    alpha: np.ndarray,
    x: int,
    y: int,
    mode: str = "normal",
) -> np.ndarray:
    """Blend a foreground into a background using OpenCV seamlessClone."""
    x, y, width, height = _centered_roi(background, foreground, x, y)
    if width <= 0 or height <= 0:
        return background.copy()
    fg = foreground[:height, :width]
    mask = alpha[:height, :width]
    if cv2.countNonZero(mask) == 0:
        raise ValueError("Mask foreground rỗng, không thể ghép ảnh.")
    center = (x + width // 2, y + height // 2)
    clone_mode = {
        "normal": cv2.NORMAL_CLONE,
        "mixed": cv2.MIXED_CLONE,
        "monochrome": cv2.MONOCHROME_TRANSFER,
    }.get(mode)
    if clone_mode is None:
        raise ValueError(f"Chế độ seamless clone không hợp lệ: {mode}")
    return cv2.seamlessClone(fg, background, mask, center, clone_mode)


def image_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def rgba_to_png(rgba: np.ndarray) -> bytes:
    return encode_png(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
