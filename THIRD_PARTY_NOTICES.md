# Thành phần bên thứ ba và giấy phép

Tài liệu này liệt kê các thư viện và mô hình mà AudioGuard-Win dùng khi chạy. Kho mã **không** chứa tệp mô hình (`/assets/` nằm trong `.gitignore`); `tools/setup.ps1` tải chúng từ nguồn gốc.

## Thư viện (đi kèm bản chạy)

| Thành phần | Dùng cho | Giấy phép |
|---|---|---|
| DeepFilterNet (`deep_filter` 0.2.5, mô hình DFN3 / DFN3-LL) | Lọc ồn thời gian thực | MIT hoặc Apache-2.0 |
| sherpa-onnx 2.0.4 | Nhận dạng tiếng nói | Apache-2.0 |
| ONNX Runtime | Chạy mô hình ONNX | MIT |
| tract-onnx 0.23.11 | Chạy mô hình ONNX (Rust) | MIT hoặc Apache-2.0 |
| clap, serde, windows-sys | CLI, cấu hình, Win32 | MIT hoặc Apache-2.0 |
| Lucide Icons (path SVG 24×24 nhúng trong `vst/src/ui/svg.rs`) | Biểu tượng giao diện vector | ISC |
| SiriWave iOS9 envelope math (tham khảo toán học đường bao trong `vst/src/ui/wave.rs`) | Mô hình hóa sóng thể tích | MIT |
| The Wiii Lab — Neko Peek Brand Mark (`the-wiii-lab/.github`, `meiiie/wiii`, nhúng chuẩn vector trong `vst/src/ui/brand.rs` & `vst/build.rs`) | Biểu trưng đội ngũ & biểu tượng ứng dụng 8 độ phân giải | The Wiii Lab Brand System |

## Mô hình (tải về khi cài, không đóng gói sẵn)

| Mô hình | Dùng cho | Giấy phép | Lưu ý |
|---|---|---|---|
| `hynt/Zipformer-30M-RNNT-6000h` | Gõ tiếng Việt F8 | **CC-BY-NC-ND-4.0** | Chỉ dùng phi thương mại, không phân phối bản đã sửa, phải ghi công tác giả. |
| Moonshine-v2-Base-Vi | Chỉ dùng trong nghiên cứu | Phi thương mại | Không đưa vào gói mặc định. |
| Whisper tiny (`assets/stt`) | Nhận dạng tiếng Anh | MIT | Cần xác minh lại nguồn tải. |
| CAM++ (`campplus_sv.onnx`) | Đăng ký giọng (TSE) | Apache-2.0 (3D-Speaker) | Cần xác minh lại nguồn tải. |

## Hệ quả

- Vì mô hình gõ tiếng Việt là **CC-BY-NC-ND-4.0**, bản phát hành có chức năng gõ F8 tiếng Việt **không được bán hoặc dùng thương mại** nếu chưa có phép của tác giả mô hình.
- Phần lọc mic (DFN3 + mã AudioGuard) không bị ràng buộc này.
- Mã nguồn của chính AudioGuard-Win phát hành theo giấy phép **Apache-2.0** (tệp `LICENSE`). Giấy phép này không áp dụng cho các mô hình tải về ở trên; mỗi mô hình giữ giấy phép riêng.
- Thư mục `AESFile/` là một dự án khác (ứng dụng mã hóa tệp), không thuộc AudioGuard-Win, không đưa vào bản phát hành.
