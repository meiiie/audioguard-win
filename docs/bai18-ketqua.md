# Bài 18 — Kết quả cuối cùng theo chỉ tiêu

Chốt ngày 22/12/2026. Tài liệu này chỉ tổng hợp số đo đã có trong [results/bai18_summary.csv](../results/bai18_summary.csv) và thư mục `bench/`. Không có phép đo mới, không đổi cấu hình hệ thống.

Máy đo: Intel Core i7-11800H, 16 GiB RAM, Windows 11, mic Realtek tích hợp, VB-CABLE, 48 kHz.

## Bảng chỉ tiêu

| Chỉ tiêu | Kết quả | Trạng thái | Bằng chứng |
|---|---|---|---|
| Chạy với mic tích hợp và CPU, không cần mua thêm phần cứng | Lọc mic dùng CPU. Lấy mẫu GPU theo PID trong phiên 30 phút: 0/60 dòng có tiến trình lọc. | Đạt | [steady-gpu.json](../bench/validation/endurance/steady-gpu.json) |
| Lọc mic ổn định trong 30 phút | 0 hụt phát, 0 tràn, 0 cờ gián đoạn thu, 0 bỏ gói cũ; 179.703 khối LL, 296 lần dùng dự phòng; RAM đỉnh 81,14 MiB; có tải nền | Đạt | [steady.json](../bench/validation/endurance/steady.json) |
| Gõ tiếng Việt F8 dưới 600 ms | Zipformer-Vi: 80/80 lượt 5 giây, p95 = 247,96 ms, tối đa 255,24 ms (từ PCM tới mảng phím) | Đạt phần xử lý | [zipformer-vi.json](../bench/validation/turns/zipformer-vi.json) |
| Độ chính xác gõ tiếng Việt | VIVOS test 760 câu, 19 người nói: Zipformer-Vi 356/7.722 lỗi (4,61%), CER 2,56% | Tham khảo | [vivos-zipformer-vi.score.json](../bench/results/vivos-zipformer-vi.score.json) |
| Mic thật → mic ảo dưới 25 ms | Trung vị 93,94 / 111,43 / 108,63 ms (đo ở giây 10, 890, 1.770 của phiên 30 phút, 17/17 cửa sổ hợp lệ mỗi lượt) | **Chưa đạt** | [steady-delay-0.json](../bench/validation/endurance/steady-delay-0.json) · [steady-delay-1.json](../bench/validation/endurance/steady-delay-1.json) · [steady-delay-2.json](../bench/validation/endurance/steady-delay-2.json) |

Phần "gõ F8" mới đo đến bước tạo sự kiện phím. Chưa đo trọn từ lúc thả F8 đến lúc ký tự cuối hiện trong ứng dụng khác.

## Vì sao chỉ tiêu 25 ms không đạt

**1. Riêng đường Windows và cáp ảo đã vượt 25 ms.** Phép thử `cable-probe` chỉ ghi tín hiệu tổng hợp vào CABLE Input rồi đo lúc mẫu tới CABLE Output, không có mic và không có mô hình:

| Cấu hình phát | Trung vị | Bằng chứng |
|---|---:|---|
| Chu kỳ mặc định | 104,11 ms | [probe-regular.json](../bench/results/probe-regular.json) |
| Chu kỳ nhỏ nhất | 64,34 ms | [probe-fast.json](../bench/results/probe-fast.json) |

Cấu hình nhanh nhất từng đo trên toàn đường mic (77,12 ms) có 2 lần hụt mẫu nên không dùng làm mặc định.

**2. DFN3-LL có sàn độ trễ thuật toán khoảng 20 ms.** Cửa sổ 960 mẫu, bước 480 mẫu ở 48 kHz: phải gom đủ 10 ms mẫu và có thêm 10 ms dịch do chồng cửa sổ. Cộng 5–7 ms tính toán và khoảng 2,5 ms phần cứng thu, ước lượng sàn là **27–30 ms** kể cả khi bỏ hoàn toàn cáp ảo. Đây là ước lượng theo cấu trúc, chưa đo.

**3. Đường APO chưa thay thế được cáp ảo.** `apo/AudioGuardAPO.dll` chỉ chứa AEC, tầng WOLA và cổng TSE. Hệ số lọc ồn phải do tiến trình ngoài đẩy vào, nên khi cài vào `audiodg.exe` nó chạy với hệ số 1,0 (không lọc). Con số 15,40 ms trước đây là thời gian `APOProcess` trong chương trình thử độc lập, không phải độ trễ mic đầu cuối. Cài APO còn cần quyền quản trị, tắt Secure Boot và bật test-signing. Dự án không thực hiện bước này (xem [apo/README.md](../apo/README.md)).

## Kết luận

Bài 18 đạt 3/4 chỉ tiêu. Chỉ tiêu độ trễ dưới 25 ms không đạt được với DFN3-LL trên đường VB-CABLE, và theo ước lượng cấu trúc cũng khó đạt qua APO. Muốn đạt cần một mô hình có bước khung 2,5–5 ms cùng đường thu không qua cáp ảo. Đó là hướng nghiên cứu mới, không thuộc phạm vi Bài 18.
