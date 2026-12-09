# anno-sam3

Tự gán nhãn phát hiện đối tượng (YOLO) bằng SAM3 chạy trên máy, theo chữ. Đổi bài toán chỉ cần đổi `label.md`,
`datasets/data.yaml` và ảnh mẫu.

## Cài đặt

Cần Linux/WSL2, GPU NVIDIA, [uv](https://docs.astral.sh/uv/) và checkpoint **SAM 3** `sam3.pt` (không dùng 3.1).

```bash
uv sync                                          # trong thư mục mã nguồn
mkdir du-an && cd du-an
uv run --project /đường/dẫn/anno-sam3 anno-sam3 init
ln -s /đường/dẫn/sam3.pt models/sam3.pt
```

Các lệnh dưới đây chạy trong thư mục dự án gán nhãn. Khoá API đặt bằng biến môi trường (công cụ không đọc `.env`):
`TYPESAFE_API_KEY` khi bật Jev.

`compile` không cần khoá: nó gọi CLI agent đã đăng nhập sẵn. Chọn bằng `compile.engine` trong `config.json`:
`claude` (mặc định), `codex` hoặc `agy`. Lệnh gọi từng CLI nằm ở `compile.commands`.

## Năm lệnh

| Lệnh | Việc |
|---|---|
| `anno-sam3 init` | Tạo thư mục và file mẫu, giữ file đã có |
| `anno-sam3 compile [--force]` | Một lần gọi agent: `label.md` + tên class → `prompts.yaml` |
| `anno-sam3 calibrate` | Chạy trên ảnh mẫu, chọn cấu hình từng lớp, ghi `calibration.yaml`, in báo cáo |
| `anno-sam3 preview N` | Chạy N ảnh đầu, vẽ box ra `work/preview/`, không ghi nhãn |
| `anno-sam3 run` | Gán nhãn mọi ảnh chưa có file nhãn |

Thứ tự thường dùng: `init` → sửa `label.md`, `datasets/data.yaml`, bỏ ảnh vào `datasets/images/` → `compile` → bỏ 20–30
ảnh gán tay (định dạng YOLO) vào `samples/images/` và `samples/labels/` → `calibrate` → `preview 10` → `run`.

Ảnh mẫu không có vật phải có file nhãn **rỗng**; ảnh mẫu thiếu file nhãn bị bỏ qua.

## Trạng thái nằm ở file

| File | Ý nghĩa |
|---|---|
| `config.json` | Agent cho `compile`, checkpoint, bật Jev (`jev.enabled`, mặc định tắt) |
| `prompts.yaml` | `compile` tạo, sửa tay được |
| `calibration.yaml` | `calibrate` tạo. Sửa `prompts.yaml` (kể cả `jev`, `other`, `ignore_classes`) thì phải `calibrate` lại. Lớp không cấu hình nào tìm được vật nằm ở `weak` và chạy theo mặc định |
| `datasets/labels/*.txt` | Ảnh đã gán. Không bao giờ bị ghi đè; xoá file để gán lại |
| `work/cache/` | Box thô SAM3 và câu trả lời Jev theo ảnh; xoá được, nhưng Jev sẽ tính tiền lại |
| `work/errors/` | Ảnh lỗi ở lượt `run`; chạy lại thì thử lại |

Dừng giữa chừng rồi chạy lại `run` sẽ làm tiếp.

Không có `calibration.yaml`: `preview` và `run` dùng mọi cụm, cách cắt 2x2, ngưỡng 0.5, không Jev.

Bật Jev sau khi đã hiệu chỉnh thì phải chạy lại `calibrate`; Jev chỉ dùng cho lớp mà hiệu chỉnh đo thấy có lợi.

## Dữ liệu gửi ra ngoài

- `compile`: nội dung `label.md` và tên các class, gửi qua CLI agent đã chọn. Không gửi ảnh; agent chạy trong thư mục rỗng.
- Jev (chỉ khi bật): vùng cắt của ảnh quanh từng box ứng viên, cùng mô tả các lớp. Ảnh mẫu cũng được gửi khi `calibrate`.
- SAM3 chạy hoàn toàn trên máy.

## Yêu cầu GPU

Từ 4 GB. Đỉnh bộ nhớ đo được 4,0–5,8 GiB (ảnh tới 3680×2760, 4 cụm): card 4 GiB chạy được nhờ WSL2 mượn RAM, và **chỉ
cam kết WSL2** cho card 4 GiB. Linux gốc chưa thử và có thể cần card lớn hơn.

Trên RTX 3050 4 GB, cách cắt 2x2: khoảng 10–11 giây/ảnh với 1 cụm, 15–18 giây/ảnh với 4 cụm.

## Về số đo

Số `calibrate` in ra được chọn ngay trên ảnh mẫu nên **lạc quan hơn thực tế**; đó không phải độ chính xác đảm bảo. Lớp có
dưới 10 vật mẫu thì số không đáng tin; lớp recall < 0.5 cần gán tay. Luôn xem lại nhãn bằng công cụ duyệt trước khi dùng.
