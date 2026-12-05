# Đo CPU và MPS cho các model AI — 26/11/2026

Tài liệu lưu kết quả đo lịch sử. Các model PBL6_AI trong báo cáo đã được gỡ khỏi hệ thống; danh mục hiện tại chỉ gồm `full075` và `scratch110k`.

## Môi trường và cách đo

- Máy: MacBook Pro M4 Pro, RAM 24 GB, macOS 15.4; Python 3.11.9, PyTorch 2.5.1.
- Chạy mỗi model trong một tiến trình riêng. Đo thời gian suy luận sau một lần làm nóng; đồng bộ MPS trước và sau mỗi phép đo.
- Scratch110k và bốn model PBL6_AI: cùng video `sample_trinhcaphe_22s.mp4`, ba đoạn 0–4, 8–12, 16–20 giây. Scratch110k nhận 16 frame/đoạn; PBL6_AI nhận 8 frame/đoạn, `multi_region=False`. Bảng ghi trung vị của ba phép đo.
- Full075: cùng video `demo.mp4` ở hai thời điểm 13,5 và 28,5 giây, mỗi lần dùng 4 frame trong 1,5 giây. Giới hạn sinh tối đa 32 token nhưng model dừng sau 9 và 10 token. Bảng ghi trung vị của hai phép đo. CPU dùng bản nạp tương đương ở FP32; MPS dùng FP16 như runtime hiện tại.
- Thời gian dưới đây chỉ tính suy luận, chưa tính thời gian thu đủ frame, truyền mạng, nhận diện người, đa vùng, hoặc tóm tắt chương.

## Kết quả

| Model | CPU | MPS | Ghi chú |
| --- | ---: | ---: | --- |
| Full075 | 4.082 giây | 1.800 giây | MPS nhanh hơn khoảng 2,3 lần; 2 cảnh |
| Scratch110k | 149,88 ms | 386,20 ms | CPU nhanh hơn khoảng 2,6 lần; MPS chạy trực tiếp |
| online_lvc_chapter_scratch | 174,54 ms | 104,46 ms | MPS thử nghiệm nhanh hơn khoảng 1,7 lần |
| online_lvc_scratch | 107,68 ms | 62,47 ms | MPS thử nghiệm nhanh hơn khoảng 1,7 lần |
| temporal_attn_scratch | 109,10 ms | 38,71 ms | MPS thử nghiệm nhanh hơn khoảng 2,8 lần |
| s2vt_scratch | 80,93 ms | 28,58 ms | MPS thử nghiệm nhanh hơn khoảng 2,8 lần |

Các phép đo riêng lẻ (CPU / MPS): Full075 `4,060; 4,104 / 1,759; 1,840 giây`; Scratch110k `150,64; 149,88; 146,86 / 425,77; 370,81; 386,20 ms`; chapter `180,56; 159,00; 174,54 / 137,43; 61,63; 104,46 ms`; OnlineLVC `105,16; 108,09; 107,68 / 84,40; 62,47; 62,36 ms`; TemporalAttn `102,95; 110,49; 109,10 / 53,86; 38,71; 36,95 ms`; S2VT `80,93; 80,92; 83,91 / 28,58; 28,73; 28,23 ms`.

Các số MPS của **bốn model PBL6_AI là phép đo thử nghiệm có chuyển một số phép toán chưa được MPS hỗ trợ về CPU**. Mã gốc không chạy hết trên MPS với PyTorch 2.5.1: ba model gặp `adaptive_avg_pool2d` với kích thước không chia hết; S2VT gặp `grid_sample(padding_mode="border")`. Workaround chỉ nằm trong script benchmark tạm ở `/private/tmp`, chưa được thêm vào ứng dụng. Caption CPU và MPS thử nghiệm trùng nhau trên ba đoạn video đã đo.

Full075 dùng khoảng 4,18 GB bộ nhớ được PyTorch cấp trên MPS sau suy luận; tiến trình CPU đạt khoảng 9,2 GB RSS. Đây là hai phép đo bộ nhớ khác loại, không so sánh trực tiếp được. Độ chênh tốc độ Full075 cũng gồm khác biệt FP32 trên CPU và FP16 trên MPS.

### Vì sao Scratch110k nhanh hơn trên CPU?

Một phép đo phân rã trên cùng đoạn video cho kết quả: CPU tổng 154 ms (encoder 19 ms, 19 lần decoder 93 ms, phần còn lại 42 ms); MPS tổng 373 ms (encoder 22 ms, decoder 243 ms, phần còn lại 108 ms). Đây là phép đo chẩn đoán có đồng bộ quanh từng module nên không thay thế bảng trung vị phía trên.

Phần chênh lệch chủ yếu nằm ở decoder và vòng lặp Python, không nằm ở encoder. Decoder chạy tuần tự từng token, tạo lại mặt nạ nhân quả và xử lý toàn bộ tiền tố ở mỗi bước. Vòng lặp còn gọi `.tolist()` và `.item()` trên tensor đang ở MPS để dùng trong Python, buộc chờ/chuyển kết quả về CPU. Với batch chỉ một clip, chi phí điều phối và đồng bộ GPU có thể lớn hơn lợi ích tính toán. Đây là giải thích phù hợp với số đo và mã hiện tại; chưa phải profile cấp kernel đầy đủ.

## Quan sát đầu ra

Trên hai cảnh trong video demo, Full075 mô tả đúng hành động rửa tay và rửa rau. Ở các đoạn rửa tay được kiểm tra, Scratch110k và PBL6_AI đưa ra mô tả hoặc nhãn không khớp cảnh. Đây là kiểm tra định tính trên ít cảnh, **không phải điểm accuracy của tập đánh giá**. Một đoạn đầu của video quán cà phê cũng cho caption rỗng với Full075; không thể kết luận model nào chính xác nhất trên mọi camera từ các ví dụ này.

## Lựa chọn tạm thời

1. **Caption chính:** Full075 trên MPS. Đây là model cho mô tả đúng nhất trên hai cảnh được xem, và MPS nhanh hơn CPU trong phép đo cùng cảnh. Cần đo thêm trên bộ video thực tế trước khi chốt chất lượng.
2. **Scratch110k:** dùng CPU trên máy này nếu cần thử model đó; MPS chậm hơn trong ba đoạn đã đo.
3. **PBL6_AI:** mã hiện tại dùng CPU. MPS thử nghiệm nhanh hơn nhưng phải tích hợp xử lý các phép toán chưa tương thích, kiểm thử đầu ra và đo lại trước khi triển khai. Chưa chọn model nhanh nhất làm model chính vì kết quả mô tả ở cảnh đã xem chưa đạt.

Không so trực tiếp các hàng để kết luận model nào nhanh nhất cho cùng một nhiệm vụ: số frame, cửa sổ thời gian và loại đầu ra khác nhau.
