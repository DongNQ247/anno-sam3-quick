# anno-sam3

Tự gán nhãn phát hiện đối tượng (YOLO) bằng SAM3 chạy trên máy, theo chữ. Đổi bài toán chỉ cần đổi `label.md`,
`datasets/data.yaml` và ảnh mẫu. Tùy chọn: một **bộ lọc** (Jev, Gemini Decision hoặc agent CLI) xét lại từng box SAM3 tìm được.

## Cài đặt

Cần Linux/WSL2, GPU NVIDIA, [uv](https://docs.astral.sh/uv/) và checkpoint **SAM 3** `sam3.pt` (không dùng 3.1).

```bash
cd /đường/dẫn/anno-sam3 && uv sync               # một lần, trong thư mục mã nguồn
mkdir du-an && cd du-an
uv run --project /đường/dẫn/anno-sam3 anno-sam3 init
```

`init` hỏi lần lượt: agent cho `compile`, bộ lọc box, khoá API (nếu chọn Jev hoặc Gemini; nhập ẩn) và đường dẫn `sam3.pt`.
Không cần tạo symlink: đường dẫn checkpoint nằm trong `.env`. Chạy lại `init` thì giá trị cũ làm mặc định (Enter để giữ; khoá API nhập ẩn và không bao giờ được in ra); đường dẫn checkpoint phải trỏ tới file có thật, mọi thứ
khác trong `config.json` (kể cả `compile.commands` đã sửa tay) và `.env` được giữ nguyên.

Không muốn bị hỏi (script, CI): `anno-sam3 init --compile claude --judge none --checkpoint /đường/dẫn/sam3.pt --no-input`.
Khoá API không bao giờ nhận qua đối số dòng lệnh; đặt vào `.env` hoặc biến môi trường.

Các lệnh dưới đây chạy trong thư mục dự án gán nhãn.

## Luồng làm việc

`init` → `doctor` → sửa `label.md`, `datasets/data.yaml`, bỏ ảnh vào `datasets/images/` → `compile` → bỏ 20–30 ảnh gán tay
(định dạng YOLO) vào `samples/images/` và `samples/labels/` → `calibrate` → `preview 10` → `run`.

| Lệnh | Việc |
|---|---|
| `anno-sam3 init [--compile E] [--judge E] [--checkpoint PATH] [--no-input]` | Tạo thư mục và file mẫu, hỏi engine, khoá và checkpoint; thêm `.env` và `work/` vào `.gitignore` |
| `anno-sam3 doctor [--online]` | Kiểm tra GPU, checkpoint, cấu hình, CLI agent, khoá, `label.md`, `data.yaml`, ảnh, ảnh mẫu, `prompts.yaml`, `calibration.yaml`. Thoát mã 1 nếu có lỗi; không in khoá. Mặc định không gọi mạng; `--online` thêm một lần gọi rất nhỏ tới bộ lọc và agent đã chọn |
| `anno-sam3 compile [--force]` | Một lần gọi agent: `label.md` + tên class → `prompts.yaml` |
| `anno-sam3 calibrate` | Chạy trên ảnh mẫu, chọn cấu hình từng lớp, ghi `calibration.yaml`, in báo cáo |
| `anno-sam3 preview N` | Chạy N ảnh đầu, vẽ box ra `work/preview/`, không ghi nhãn |
| `anno-sam3 run` | Gán nhãn mọi ảnh chưa có file nhãn |

Ảnh mẫu không có vật phải có file nhãn **rỗng**; ảnh mẫu thiếu file nhãn bị bỏ qua. Nếu `doctor` báo không có ảnh mẫu đã gán
nhãn, `calibrate` sẽ báo lỗi (vẫn dùng được `preview` và `run` với cấu hình mặc định).

## Chọn engine

`config.json` (có thể commit) giữ lựa chọn:

| Mục | Giá trị | Ghi chú |
|---|---|---|
| `compile.engine` | `claude` (mặc định), `codex`, `agy` | CLI agent đã đăng nhập sẵn; lệnh gọi ở `compile.commands` |
| `judge.engine` | `none` (mặc định), `jev`, `gemini`, `claude`, `codex`, `agy` | Bộ lọc box; `none` thì không gửi ảnh ra ngoài và không tốn token khi gán |

| `judge.engine` | Cách chạy | Cần | Số đo (xem dưới) |
|---|---|---|---|
| `none` | Chỉ SAM3 | không | AUC 0,922 |
| `jev` | 8 vùng cắt mỗi request qua `typesafe-sdk` | `TYPESAFE_API_KEY` | AUC trộn 0,947 |
| `gemini` | 8 vùng cắt mỗi request qua REST (Gemini Decision), chờ và thử lại khi bị giới hạn tốc độ (429) hoặc mất kết nối | `GEMINI_API_KEY` | AUC trộn 0,978 |
| `claude` | Ghép tối đa 12 vùng cắt đánh số vào một ảnh `sheet.png`, kèm `label.md`; agent trả JSON phần trăm | CLI `claude` | AUC trộn 0,969 |
| `codex`, `agy` | Như `claude` | CLI tương ứng | **Chưa kiểm chứng** |

`codex` và `agy` làm bộ lọc **chưa được thử thật**: chưa biết chúng đọc được ảnh ở chế độ không tương tác. Có thể chọn, nhưng
hãy chạy `doctor --online` rồi `preview 3` để xem trước khi tin. Lệnh gọi (kể cả cách đính ảnh bằng `{image}`) nằm ở
`judge.agent.commands` và sửa được. Agent trả lời hỏng thì được gọi lại (`judge.agent.retries`), quá số lần thì ảnh đó lỗi; không
bao giờ coi là điểm 0.

Công thức dùng chung: điểm cuối = 0,5·điểm SAM3 + 0,5·điểm bộ lọc của lớp; chỉ hỏi box có điểm SAM3 ≥ 0,3; `calibrate` chọn
ngưỡng và chỉ bật bộ lọc cho một lớp khi F1 tăng ít nhất 0,02. Bật, tắt hoặc đổi bộ lọc (engine hoặc model) sau khi đã hiệu chỉnh thì `run` và `preview` từ chối
và bảo chạy lại `calibrate`; `doctor` báo lỗi tương tự.

## `.env`

Nằm trong thư mục dự án, quyền `0600`, **không commit** (`init` thêm vào `.gitignore`). Biến môi trường thật luôn thắng `.env`.

| Biến | Ý nghĩa |
|---|---|
| `SAM3_CHECKPOINT` | Đường dẫn `sam3.pt` (`~` được mở rộng, đường dẫn tương đối tính từ thư mục dự án). Không có thì `models/sam3.pt` |
| `GEMINI_API_KEY` | Khi `judge.engine` là `gemini` |
| `TYPESAFE_API_KEY` | Khi `judge.engine` là `jev` |

## Trạng thái nằm ở file

| File | Ý nghĩa |
|---|---|
| `config.json` | Engine cho `compile` và bộ lọc, lệnh gọi agent, thiết bị SAM3 |
| `.env` | Phần riêng của máy và khoá API (không commit) |
| `prompts.yaml` | `compile` tạo, sửa tay được: mỗi lớp có `sam3` (cụm cho SAM3) và `describe` (mô tả cho bộ lọc) |
| `calibration.yaml` | `calibrate` tạo. Sửa `prompts.yaml` (kể cả `describe`, `other`, `ignore_classes`) thì phải `calibrate` lại. Lớp không cấu hình nào tìm được vật nằm ở `weak` và chạy theo mặc định |
| `datasets/labels/*.txt` | Ảnh đã gán. Không bao giờ bị ghi đè; xoá file để gán lại |
| `work/cache/` | Box thô SAM3 và câu trả lời của bộ lọc theo ảnh; xoá được, nhưng bộ lọc trả phí sẽ tính tiền lại |
| `work/errors/` | Ảnh lỗi ở lượt `run`; chạy lại thì thử lại |

Dừng giữa chừng rồi chạy lại `run` sẽ làm tiếp; bộ lọc bị giới hạn tốc độ giữa chừng thì các batch đã xong còn trong cache.

Không có `calibration.yaml`: `preview` và `run` dùng mọi cụm, cách cắt 2x2, ngưỡng 0,5, không bộ lọc.

### Dự án làm bằng bản cũ

Bản trước dùng tên `jev`. Công cụ chưa phát hành nên không có đường chuyển đổi tự động; file cũ báo lỗi nêu cách sửa:

- `prompts.yaml`: đổi trường `jev` của từng lớp thành `describe` (hoặc `compile --force` để tạo lại).
- `config.json`: mục `jev` thành mục `judge`; chạy lại `anno-sam3 init` sẽ thêm mục mới, bỏ mục cũ và giữ phần còn lại.
  Khoá `checkpoint` trong `sam3` không còn được đọc: dùng `SAM3_CHECKPOINT`.
- `calibration.yaml`: **không sửa tay được**, chỉ cần chạy lại `anno-sam3 calibrate` (đổi tên khoá không đủ: file còn ghi
  bộ lọc đã dùng và dấu vân tay của `prompts.yaml`, nên `run` và `preview` từ chối file cũ). Việc này cũng áp dụng khi đổi
  `judge.engine` hoặc model của bộ lọc sau khi đã hiệu chỉnh.

## Dữ liệu gửi ra ngoài

- `compile`: nội dung `label.md` và tên các class, qua CLI agent đã chọn. Không gửi ảnh; agent chạy trong thư mục rỗng.
- `jev`, `gemini`: vùng cắt của ảnh quanh từng box ứng viên (kèm khung đỏ) và mô tả các lớp, gửi tới dịch vụ đó. Ảnh mẫu cũng
  được gửi khi `calibrate`.
- `claude`, `codex`, `agy` làm bộ lọc: tấm ảnh ghép các vùng cắt và toàn bộ `label.md`, gửi tới dịch vụ của agent đó.
- `none` và SAM3: không gửi gì; SAM3 chạy hoàn toàn trên máy.

`doctor --online` cũng gửi ra ngoài (một vùng trắng 64 px và một câu hỏi ngắn).

## Yêu cầu GPU

Từ 4 GB. Đỉnh bộ nhớ đo được 4,0–5,8 GiB (ảnh tới 3680×2760, 4 cụm): card 4 GiB chạy được nhờ WSL2 mượn RAM, và **chỉ
cam kết WSL2** cho card 4 GiB. Linux gốc chưa thử và có thể cần card lớn hơn.

Trên RTX 3050 4 GB, cách cắt 2x2: khoảng 10–11 giây/ảnh với 1 cụm, 15–18 giây/ảnh với 4 cụm.

## Về số đo

Số `calibrate` in ra được chọn ngay trên ảnh mẫu nên **lạc quan hơn thực tế**; đó không phải độ chính xác đảm bảo. Lớp có
dưới 10 vật mẫu thì số không đáng tin; lớp recall < 0,5 cần gán tay. Luôn xem lại nhãn bằng công cụ duyệt trước khi dùng.

Số đo cơ sở trên bộ ổ gà (một lớp, 75 ảnh đo, 235 box, AUC xếp hạng box đúng trên box sai): chỉ SAM3 0,922; Jev trộn 0,947;
`claude` trộn 0,969; Gemini trộn 0,978. Mức cắt cho điểm trộn chưa được chọn theo cách công bằng trên ảnh mẫu, và `codex`,
`agy` chưa có số đo. Đây là số của một bài toán, một tập ảnh.
