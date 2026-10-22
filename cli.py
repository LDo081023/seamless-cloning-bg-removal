"""Command-line runner for reproducible experiments."""

import argparse
from pathlib import Path

import cv2

from image_processing import (
    alpha_composite,
    decode_image,
    decode_image_with_alpha,
    remove_background_ai,
    remove_background_traditional,
    resize_foreground,
    seamless_clone,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ghép ảnh tự nhiên bằng OpenCV/rembg")
    parser.add_argument("--background", required=True, help="Đường dẫn ảnh nền")
    parser.add_argument("--foreground", required=True, help="Đường dẫn ảnh đối tượng")
    parser.add_argument("--output", default="ket_qua.png")
    parser.add_argument("--method", choices=["traditional", "ai"], default="traditional")
    parser.add_argument("--blend", choices=["normal", "mixed", "monochrome", "alpha"], default="normal")
    parser.add_argument("--scale", type=float, default=0.6)
    parser.add_argument("--x", type=int, default=0)
    parser.add_argument("--y", type=int, default=0)
    args = parser.parse_args()

    background = decode_image(Path(args.background).read_bytes())
    foreground_input, input_alpha = decode_image_with_alpha(
        Path(args.foreground).read_bytes()
    )
    if input_alpha is not None:
        foreground, alpha = foreground_input, input_alpha
    elif args.method == "ai":
        foreground, alpha = remove_background_ai(foreground_input)
    else:
        foreground, alpha = remove_background_traditional(foreground_input)
    foreground, alpha = resize_foreground(foreground, alpha, args.scale)
    if args.blend == "alpha":
        result = alpha_composite(background, foreground, alpha, args.x, args.y)
    else:
        result = seamless_clone(background, foreground, alpha, args.x, args.y, args.blend)
    if not cv2.imwrite(args.output, result):
        raise OSError(f"Không thể ghi ảnh ra {args.output}")
    print(f"Đã lưu kết quả: {args.output}")


if __name__ == "__main__":
    main()
