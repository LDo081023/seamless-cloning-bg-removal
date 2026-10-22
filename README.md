# Đồ án 1.3 - Khảo sát Seamless Cloning và Background Removing

Prototype minh họa hai hướng ghép ảnh trông tự nhiên hơn:

- **Truyền thống:** GrabCut ước lượng foreground mask, sau đó OpenCV `seamlessClone`.
- **AI:** `rembg` (U2Net) tách nền; phần ghép vẫn dùng `seamlessClone` hoặc alpha compositing.

## Cài đặt và chạy

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Để bật tách nền AI:

```powershell
pip install "rembg[cpu]"
```

Model AI có thể được tải ở lần chạy đầu tiên. Nếu chỉ khảo sát OpenCV, không cần cài `rembg`.

## Chạy CLI

```powershell
python cli.py --background data\background.jpg --foreground data\object.png `
  --output ket_qua.png --method traditional --blend mixed --scale 0.6 --x 250 --y 120
```

## Thiết kế thí nghiệm

1. Chọn cùng một cặp ảnh và vị trí ghép.
2. Chạy `traditional` và `ai`, lưu thời gian xử lý, chất lượng mask và ảnh kết quả.
3. So sánh các tiêu chí: biên đối tượng, vùng tóc/vật thể nhỏ, màu sắc, bóng đổ, độ liền mạch và chi phí tính toán.

| Tiêu chí | GrabCut + seamlessClone | rembg + seamlessClone |
|---|---|---|
| Phụ thuộc dữ liệu huấn luyện | Không | Có model AI |
| Tốc độ | Nhanh, CPU | Chậm hơn ở lần đầu và tùy model |
| Nền đơn giản | Tốt | Tốt |
| Tóc/biên phức tạp | Có thể bị lẹm | Thường tốt hơn |
| Khả năng kiểm soát | Có thể tinh chỉnh mask | Phụ thuộc model |
| Tính tái lập | Cao theo tham số | Phụ thuộc phiên bản/model |

`seamlessClone` điều chỉnh gradient và màu cục bộ, nhưng không tự tạo bóng đổ hoặc hiểu ngữ cảnh 3D. Với ảnh khó, nên hậu xử lý mask, cân bằng màu và thêm bóng mềm.

## Cấu trúc

- `image_processing.py`: decode, tách nền, resize, alpha composite và seamless clone.
- `app.py`: giao diện Streamlit.
- `cli.py`: chạy thí nghiệm bằng dòng lệnh.
- `requirements.txt`: dependency tối thiểu; `rembg` là tùy chọn.
