# Các quyết định kiến trúc

AudioGuard là một monolith Rust chạy trên Windows x64. Hai tính năng gọi cùng mã nhị phân ở hai chế độ riêng. Cách này giữ trọng số nhận dạng và bộ nhớ GPU ngoài tiến trình lọc mic. Một người có thể mở cả hai chế độ cùng lúc. Mỗi chế độ dùng một phiên WASAPI shared trên mic vật lý.

```text
                         WASAPI capture
                    48 kHz f32, downmix mono
                              │
                     Framer [480 mẫu]
                              │
                     SPSC 8 khung, rtrb
                     ┌────────┴───────────┐
                     │ live               │ dictate
        DFState STFT → tract-pulse     F8 + kiểm tra ô nhập
        ERB + bộ lọc phức 5 tap       Bộ đệm tối đa 25 giây
        iSTFT + giới hạn biên          Đổi 48 → 16 kHz
                     │                 Silero VAD → Sherpa
                  SPSC 8               Zipformer hoặc Whisper
                     │                        │
               Bù lệch đồng hồ        Kiểm tra lại ô nhập
                     │                 SendInput UTF-16
             CABLE Input → CABLE Output
```

## Ranh giới và hợp đồng

| Phần | Trách nhiệm | Điểm kiểm tra |
|---|---|---|
| [audio-core](../core/src/lib.rs) | Hợp đồng PCM, chia khung, lấy mẫu lại, trạng thái nhấn giữ và đồng hồ | Không phụ thuộc crate khác. Cấm unsafe. Kiểm chứng chuỗi thao tác ngắn và biên độ hữu hạn. |
| [audio](../src/audio.rs) | Liệt kê endpoint, mở WASAPI event-driven, gom kênh, xuất phần còn lại của khung | Ưu tiên IAudioClient3, quay về EventsShared khi cần chuyển định dạng. Chặn phát mic ra loa thường. |
| [filter](../src/filter.rs) | Một phiên suy luận gồm encoder, mặt nạ ERB và hệ số phức | Tensor đặc trưng [1,1,1,32] và [1,2,1,96]. Mỗi lần đẩy một hop vào graph pulsed. Kiểm tra 32 gain và 96 × 5 × 2 hệ số. |
| [live](../src/live.rs) | Quản lý vòng đời hai luồng I/O và một worker | Ring đầy thì đếm mất gói. Khi thiếu, phát số 0 và chờ đệm lại. StopOnDrop báo dừng kể cả khi có lỗi. |
| [speech](../src/speech.rs) | Tách chính sách chọn model khỏi Win32 | Silero kiểm tra có tiếng nói trước khi giải mã cả lượt. Không gửi âm thanh qua mạng. |
| [desktop](../src/desktop.rs) | Khay hệ thống, F8, kiểm tra cửa sổ, SendInput | Dùng cặp KEYEVENTF_UNICODE nhấn và thả. Loại ký tự điều khiển. Chặn khi còn giữ phím bổ trợ. |
| [eval](../src/eval.rs) và [latency](../src/latency.rs) | Thử WAV, so sánh cặp DNS và đo trễ WASAPI | Không ghi mic vào file. Chỉ chấm nhãn nhận dạng bên ngoài luồng suy luận. |

## Chọn tín hiệu khi mô hình trả kết quả trễ

* [forecast](../src/forecast.rs) giữ phổ lời và phần dư đã căn đúng độ dịch mô hình. Luồng chuẩn bị chạy WOLA, mỗi bước 120 mẫu trên cửa sổ 240, gom bốn bước cho mỗi khối I/O. Luồng mô hình nhận bản sao khối qua hàng đợi SPSC. Nếu quá tải, ghi bộ đếm và không đợi. Khi mất liên tục theo số thứ tự, mô hình và lịch sử quan sát được khởi tạo lại. Trước ước lượng đầu tiên đường phát cho qua tín hiệu.
* [playout](../core/src/playout.rs) dùng đuôi 120 mẫu còn lại để kết thúc một khối LL nếu khối tiếp theo chưa tới. Chỉ ghép khối có đúng số thứ tự. Phát lại trễ, mất gói và bỏ qua khối cũ có các bộ đếm riêng. Điều chỉnh lệch đồng hồ xảy ra sau bước chọn. `Playout::guarded()` (được luồng `audio::render` gọi trong chế độ `--deadline`) áp dụng trực tiếp bộ chuyển tiếp minimax [guarded](../core/src/guarded.rs) trên các khung chuyển đổi dự phòng/khôi phục với 0 cấp phát heap (đã kiểm tại `tests/realtime.rs`), đồng thời giữ nguyên `Playout::default()` cho tái lập nghiên cứu ở `deadline.rs`.
* [comparison](../src/comparison.rs) và [deadline](../src/deadline.rs) tách phần phát lại khỏi chấm điểm. Lịch mô phỏng có hàng đợi không giới hạn. Đối chiếu thứ tự, đồng hồ, mã băm, điểm và lịch bằng các công cụ Python. Tệp có đuôi f32 chỉ tạo trong lượt đánh giá dữ liệu công khai.
* [conformal](../core/src/conformal.rs) (thuần Rust, `#![forbid(unsafe_code)]`, 0 phụ thuộc ngoài, 0 cấp phát heap trên đường nóng) triển khai phân tích độ hài băng tần giọng nói `75–500 Hz` bằng FFT 1024 điểm trên stack (`acoustic_harmonicity_16k`), bộ chặn ảo giác đơn lượt phân tầng Mondrian `AM-CRC` (`ConformalPostGuard`, Định lý 3, dùng ngưỡng khóa cứng từ tập hiệu chuẩn `cal_esc50` Đợt 16) và bộ thích nghi phi hoán đổi `OnlineAciTracker` (Định lý 4).
* [streaming_gate](../src/streaming_gate.rs) nối trực tiếp cổng tách nhánh nhân quả trực tuyến `CausalGateGain` (Định lý 5) vào vòng thu F8 của `desktop::dictate` (chạy song song từng khung 10 ms trong lúc giữ F8, dừng ngắn mạch ngay khi xác nhận tiếng nói với `0,0 ms` chờ cổng sau nhả phím, chỉ giải mã 1 lượt trên âm gốc rồi lọc qua `ConformalPostGuard` + `OnlineAciTracker` Định lý 4, đồng thời chuẩn hóa bỏ IN HOA toàn bộ cho `Zipformer-Vi`). Không gửi phím trong kiểm thử (`turn-study --smart-gate` dừng trước `SendInput`).
* [cohere_bridge](../src/cohere_bridge.rs) + `cohere_transcribe.py` + `phase19_chunkformer.py` + `auto_vi_server.py` + `vi_capu.py` nối trực tiếp `Auto-Vi-Dur` (`--provider auto-vi`), `ChunkFormer-RNNT-Large-Vie` (`--provider chunkformer-vi`, ICASSP 2025, `CC-BY-4.0`) kết hợp `Factorized 1-Pass ViBERT-capu INT8` (`~9 ms` CPU, `0` sửa từ), và `Cohere Transcribe 2.0 Nano` (`--provider cohere-nano`, Apache 2.0, 12/2026) vào phím F8 qua ống nhị phân RAM (`u32 + f32 PCM`, 0 tệp tạm trên ổ đĩa, 0 mạng), nạp sẵn `SPG-EncSubspace` hiệu chuẩn trên nửa đầu `cal_esc50` và `AM-CRC`.
* [snr](../core/src/snr.rs) (`CausalSnrMeter`, thuần Rust, `#![forbid(unsafe_code)]`, 0 phụ thuộc ngoài, 0 cấp phát heap trên đường nóng, 256 byte stack histogram 64-bin `-80..0 dBFS`) ước lượng SNR bất biến độ lợi (`p90 - p15`) trong `~1 µs` để bộ định tuyến `Auto-Vi-Dur` tách câu ngắn sạch (`SNR >= 10 dB ∧ dur <= 5 s` → `ChunkFormer+ViBERT-capu`) khỏi câu dài/ồn (`0 dB / -5 dB / vang` → `Cohere 2.0 Nano`).
* [singing](../core/src/singing.rs) (`HarmonicShield v3.1`, thuần Rust, `#![forbid(unsafe_code)]`, 0 phụ thuộc ngoài, 0 cấp phát heap đã kiểm tại `tests/realtime.rs`, `0 ms` trễ nhìn trước) chạy trực tiếp trên phổ STFT 481 bin (`50 Hz/bin`) bên trong `Filter::process` khi bật cờ `--singing`. Kết hợp sàn trung vị 8 bin lân cận (`flanking_median_floor`), tỷ số formant thấp (`lo25 >= 0,45`, loại báo thức piezo), loại đơn âm `> 92%`, Định luật Ổn định Quỹ đạo Cao độ (`120 ms` ring buffer trên stack đo `(rstd, drift)` sau chuỗi `80 ms`), cổng nhả tức thời theo `detected` (`0 dB` rò đuôi vào tiếng vỗ tay/gõ cửa), và chịu mất 1 khung xung phím cơ `10 ms` (chép `0%` trên khung xung), giữ `DNS 150` lời nói ở mức gần phổ quát (`-0,03 dB`) đồng thời vẫn giữ Phím 1 (`--singing=false`) nguyên vẹn `0,00 dB`.

## Các đánh đổi

**Trễ và đứt âm.** Trạng thái mặc định đợi ba khung trước khi phát. Cờ `--fast` yêu cầu chu kỳ engine nhỏ nhất. `--prime 1` giảm dự trữ, tăng rủi ro thiếu mẫu. Đồng hồ mic và cáp không đồng bộ tuyệt đối. Bộ điều khiển làm trơn sai lệch độ đầy hàng đợi rồi thay đổi chiều dài một hop nhiều nhất một mẫu. Nội suy tuyến tính giữ hai đầu khung. Thuật toán có thể sinh méo khi tốc độ thay đổi, chưa có kiểm định nghe mù. Thay đổi số mẫu được ghi trong expanded và contracted. Đây là điều chỉnh khi phát, không áp dụng cho chấm WAV.

**Tài nguyên.** Mỗi ring có tám ô. Luồng WASAPI nhận vùng nhớ trước khi start và dùng lại khi nhận tín hiệu. Thử nghiệm allocator bao phủ ghép khung, ring, bộ điều khiển, chuyển khi phát và phép chọn ngoại tuyến, không đo cấp phát nội bộ driver. Worker tract và FFT vẫn cấp phát. Chế độ live giữ một số đo thời gian cho mỗi hop để tính phân vị, giới hạn phiên 24 giờ. Bản ghi dài vượt ngân sách RAM có thể cần histogram hoặc bộ ước lượng phân vị.

**Quyền riêng tư.** Khi mở dictate, Windows mở mic, nhưng ứng dụng chỉ gom câu trong lúc giữ F8. Mỗi lượt tối đa 25 giây, chỉ một lượt giải mã cùng lúc. Phím F8 được thăm dò nên ứng dụng đích vẫn có thể nhận phím. Kiểm tra handle của control giảm nguy cơ gõ nhầm. Không thể loại trừ thay đổi focus giữa lần kiểm tra cuối và SendInput hoặc khi nhiều ô dùng chung một handle. Tránh trường mật khẩu, terminal và cửa sổ có quyền cao. Chạy --preview khi thử. Không chạy ứng dụng bằng quyền quản trị.

**Phạm vi.** Không tự sửa cấu hình driver, không khởi động cùng máy, không tự kết nối lại nếu bị rút mic. Lỗi thiết bị kết thúc phiên và được đưa ra stderr. Đổi thiết bị rồi mở lại chế độ cần dùng.

## Ranh giới đo và tái kiểm

* Chế độ 7 dùng cùng đường phát như `--deadline`, giữ chu kỳ thu mặc định khi yêu cầu chu kỳ phát nhỏ. `PacketClock` trong `src/audio.rs` đếm riêng cờ lỗi của driver, sai khác vị trí so với độ dài gói, mốc thời gian lùi và mẫu im lặng. Thiếu cờ lỗi không chứng minh tín hiệu đi qua cáp.
* `--local-meter` loại trừ các tùy chọn phát. Adapter đóng dấu mẫu ở vị trí cần đo trong mỗi khối. `src/meter.rs` ghép đúng số khối trễ danh định, loại tiền tố và mốc hỏng, nhận dữ liệu qua SPSC rồi đo sau khi tính năng lượng trên luồng riêng. Không mở thiết bị phát. `src/latency.rs` dùng chung quy đổi QPC sang đơn vị 100 ns. Chỉ giữ thống kê thời gian.
* `desktop::prepare_turn` đổi mẫu, gọi VAD và nhận dạng, tạo các sự kiện UTF-16. `turn-study` kết thúc trước khi gửi sự kiện. `--token-study` chỉ có ở phép đo với Whisper. Nó đặt hạn mức cho từng stream. Không thay đổi `dictate`.
* `dictate --preview --retry-mix` dùng Zipformer-Vi. CLI và adapter đều từ chối thử lại khi tự gõ. `speech::retry_mixed` chỉ chạy sau kết quả rỗng, đặt lại bộ lọc LL, bù trễ trên clip 48 kHz, trộn đồng bộ và gọi lại cả Silero lẫn ASR. Không tạo sự kiện phím từ kết quả thử lại. Lệnh `transcribe --provider zipformer-vi --retry-mix` dùng cùng phép xử lý với WAV, không mở mic.
* `src/fleurs.rs` chỉ xử lý âm đã chọn, không tải nhãn. `tools/consensus.py` nhận ba dãy và tập bảo vệ. `tools/audit_vi.py` chốt sửa trước khi đọc tham chiếu. `tools/path_audit.py` kiểm số đường tối ưu và `tools/validation.py` dựng lại WER từ dãy số riêng cho mỗi câu. Chấm lại CER từ đầu cần dữ liệu công khai và giả thuyết văn bản gốc.
* **Cổng dừng sớm & nghiên cứu Đợt 10–14:** `audio_core` chứa `Downsampler48To16` (FIR 97 tap, 388 byte trên stack, 0 cấp phát heap được kiểm tại `tests/realtime.rs`, khớp từng bit `to_bits()` với `resample(48k→16k)`), `gate_gain` (sàn chống kích im lặng −80 dBFS `rms < 1e-4`, nâng mức êm về −20 dBFS giới hạn đỉnh 0,95 chỉ trong nhánh cổng), `speed_perturb` (nội suy tuyến tính đổi tốc độ 1,05× không cấp phát mạng nơ-ron), `reverb_room_48k` (vang phòng Moorer/Schroeder 48 kHz xác định) và `char_similarity` (bất biến ngôn ngữ, 0 phụ thuộc ngoài, `#![forbid(unsafe_code)]`). `src/speech.rs` trừu tượng hóa `VadGate` cho Silero (512 mẫu = 32 ms) và `TEN VAD` (256 mẫu = 16 ms), trích `RecognitionDetail` (`ys_log_probs` nội tại từ `sherpa-onnx 2.0.4`), cùng các provider nghiên cứu `MoonshineVi`, `MoonshineEn` (MIT) và `SenseVoiceEn` (FunAudioLLM chính thức `2024-07-17`). Các runner mù `src/phase10.rs`–`src/phase13.rs` không đọc nhãn tham chiếu; bộ chấm độc lập ở `tools/audit_phase10.py`–`tools/audit_phase13_14.py`, kiểm thử đơn vị bảo giác ở `tools/test_phase13.py` và bộ dựng ấn phẩm ở `tools/phase10_12_report.py --check` cùng `tools/phase13_14_report.py --check`.
