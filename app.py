"""Streamlit interface for surveying traditional and AI image compositing."""

import streamlit as st

from image_processing import (
    alpha_composite,
    decode_image,
    decode_image_with_alpha,
    encode_png,
    image_to_pil,
    make_rgba,
    remove_background_ai,
    remove_background_traditional,
    resize_foreground,
    seamless_clone,
)


st.set_page_config(page_title="Seamless Cloning & Background Removing", layout="wide")
st.title("Đồ án 1.3 - Ghép ảnh tự nhiên")
st.caption("Khảo sát giải pháp truyền thống và AI: Background Removing + Seamless Cloning")

with st.sidebar:
    st.header("1. Ảnh đầu vào")
    background_file = st.file_uploader("Ảnh nền", type=["jpg", "jpeg", "png"])
    foreground_file = st.file_uploader("Ảnh đối tượng", type=["jpg", "jpeg", "png"])
    method = st.radio(
        "Phương pháp tách nền",
        ["Truyền thống - GrabCut", "AI - rembg"],
        help="rembg cần tải model lần đầu. Nếu chưa cài, hãy chọn GrabCut.",
    )
    scale = st.slider("Kích thước đối tượng", 0.1, 2.0, 0.6, 0.05)
    blend_mode = st.selectbox(
        "Kiểu ghép",
        ["seamless-normal", "seamless-mixed", "seamless-monochrome", "alpha"],
    )

if not background_file or not foreground_file:
    st.info("Hãy tải cả ảnh nền và ảnh đối tượng ở thanh bên để bắt đầu.")
    st.stop()

try:
    background = decode_image(background_file.getvalue())
    foreground_input, input_alpha = decode_image_with_alpha(foreground_file.getvalue())
    if input_alpha is not None:
        foreground, alpha = foreground_input, input_alpha
    elif method.startswith("AI"):
        foreground, alpha = remove_background_ai(foreground_input)
    else:
        foreground, alpha = remove_background_traditional(foreground_input)
    foreground, alpha = resize_foreground(foreground, alpha, scale)

    bg_height, bg_width = background.shape[:2]
    fg_height, fg_width = foreground.shape[:2]
    max_x = max(0, bg_width - fg_width)
    max_y = max(0, bg_height - fg_height)
    st.sidebar.header("2. Vị trí đối tượng")
    if max_x:
        x = st.sidebar.slider("Tọa độ X", 0, max_x, max_x // 2)
    else:
        x = 0
        st.sidebar.caption("Đối tượng rộng hơn ảnh nền; tọa độ X được đặt là 0.")
    if max_y:
        y = st.sidebar.slider("Tọa độ Y", 0, max_y, max_y // 2)
    else:
        y = 0
        st.sidebar.caption("Đối tượng cao hơn ảnh nền; tọa độ Y được đặt là 0.")

    if blend_mode == "alpha":
        result = alpha_composite(background, foreground, alpha, x, y)
    else:
        result = seamless_clone(
            background,
            foreground,
            alpha,
            x,
            y,
            mode=blend_mode.removeprefix("seamless-"),
        )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Ảnh nền")
        st.image(image_to_pil(background), use_container_width=True)
    with col2:
        st.subheader("Mask tách nền")
        st.image(alpha, clamp=True, use_container_width=True)
    with col3:
        st.subheader("Kết quả")
        st.image(image_to_pil(result), use_container_width=True)
        st.download_button(
            "Tải ảnh kết quả (PNG)",
            data=encode_png(result),
            file_name="ket_qua_ghep_anh.png",
            mime="image/png",
        )
except (RuntimeError, ValueError) as error:
    st.error(str(error))
