# anno-sam3

Công cụ gán label object detection tự động (định dạng YOLO) bằng SAM3 chạy trên máy local, điều khiển bằng văn bản. Khi
chuyển sang bài toán mới, cập nhật `label.md` và `datasets/data.yaml`. Có thể bật thêm **judge** (Jev, Gemini Decision
hoặc một agent CLI) để chấm từng box SAM3 tìm được.

## Mục lục

- [Thuật ngữ](#thuật-ngữ)
- [Cài đặt](#cài-đặt)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Các lệnh](#các-lệnh)
- [Threshold](#threshold)
- [Lựa chọn engine](#lựa-chọn-engine)
- [File `.env`](#file-env)
- [Các file của dự án](#các-file-của-dự-án)
- [Dữ liệu gửi ra ngoài](#dữ-liệu-gửi-ra-ngoài)
- [GPU](#gpu)
- [Điều kiện đo số liệu](#điều-kiện-đo-số-liệu)

## Thuật ngữ

| Thuật ngữ | Ý nghĩa |
|---|---|
| Box | Khung chữ nhật bao quanh một đối tượng trong ảnh. |
| Score | Điểm tin cậy của một box. |
| Threshold | Ngưỡng score. Box có score thấp hơn ngưỡng bị loại. |
| Judge | Model hoặc agent chấm lại các box SAM3 tìm được. |
| Engine | Dịch vụ hoặc công cụ được chọn cho bước `compile` hoặc làm judge. |
| Agent CLI | Công cụ AI chạy bằng dòng lệnh: `claude`, `codex` hoặc `agy`. |
| Phrase | Cụm từ mô tả đối tượng, dùng làm prompt cho SAM3. |
| Crop | Vùng ảnh cắt ra quanh một box. |
| Tile | Một phần của ảnh sau khi chia lưới, ví dụ 2x2. |
| AUC | Chỉ số đo khả năng xếp box đúng trên box sai. Giá trị càng gần 1 càng tốt. |

## Cài đặt

Yêu cầu:

- Linux hoặc WSL2
- GPU NVIDIA
- [uv](https://docs.astral.sh/uv/)
- Checkpoint `sam3.pt` của **SAM 3**

```bash
uv tool install git+https://github.com/DongNQ247/anno-sam3-quick.git@main
```

Giữ `@main` ở cuối địa chỉ: nhánh mặc định của repository là một phiên bản cũ. Nếu không tìm thấy lệnh `anno-sam3`,
chạy `uv tool update-shell` rồi mở terminal mới.

```bash
uv tool install --reinstall git+https://github.com/DongNQ247/anno-sam3-quick.git@main   # update
uv tool uninstall anno-sam3                                                             # remove
```

## Bắt đầu nhanh

```bash
mkdir my-project && cd my-project
anno-sam3 init        # asks: agent for compile, box judge, API key, path to sam3.pt
anno-sam3 doctor
```

Sau đó:

1. Viết `label.md`, khai báo các class trong `datasets/data.yaml` và đặt ảnh vào `datasets/images/`.
2. Chạy `anno-sam3 compile`.
3. Kiểm tra box bằng `anno-sam3 preview 10`, điều chỉnh `--threshold` đến khi kết quả đạt yêu cầu.
4. Chạy `anno-sam3 run --threshold T` với giá trị đã chọn.

Các lệnh chạy bên trong thư mục dự án.

`init` hỏi lần lượt từng câu. Câu hỏi về API key chỉ xuất hiện khi chọn Jev hoặc Gemini, và key được ẩn khi nhập.

- Chạy lại `init`: giá trị hiện tại là mặc định, nhấn Enter để giữ; nếu engine đã lưu không tồn tại, `init` không giữ lại mà hỏi lại (hoặc báo lỗi khi dùng `--no-input`). Key không bao giờ được in ra.
- Đường dẫn checkpoint: phải trỏ tới một file đang tồn tại.
- Các thiết lập khác được giữ nguyên: phần còn lại của `config.json`, gồm cả `compile.commands` đã chỉnh sửa thủ công,
  và `.env`.

Chạy không tương tác (script, CI):

```bash
anno-sam3 init --compile claude --judge none --checkpoint /path/to/sam3.pt --no-input
```

API key không được truyền qua tham số dòng lệnh. Đặt key trong `.env` hoặc trong biến môi trường.

## Các lệnh

| Lệnh | Chức năng |
|---|---|
| `anno-sam3 init [--compile E] [--judge E] [--checkpoint PATH] [--no-input]` | Tạo thư mục và file mẫu, hỏi engine, key và checkpoint. Thêm `.env` và `work/` vào `.gitignore` |
| `anno-sam3 doctor [--online]` | Kiểm tra GPU, checkpoint, config, agent CLI, key, `label.md`, `data.yaml`, ảnh và `prompts.yaml`. Thoát với mã 1 khi có lỗi bất kỳ và không in key. Mặc định chạy offline; `--online` gọi thêm một request rất nhỏ tới judge và agent đã chọn |
| `anno-sam3 compile [--force]` | Một lần gọi agent: từ `label.md` và tên class sinh ra `prompts.yaml` |
| `anno-sam3 preview N [--threshold T]` | Chạy N ảnh đầu tiên, vẽ box kèm score vào `work/preview/`; không ghi label |
| `anno-sam3 run [--threshold T]` | Gán label cho các ảnh chưa có file label |

## Threshold

Threshold do người dùng chọn, mặc định là `0.4`. Box có score thấp hơn bị loại. Giảm threshold khi bỏ sót đối tượng,
tăng khi có quá nhiều box sai. Nếu label sẽ được rà soát thủ công, xóa một box sai thường nhanh hơn vẽ một box bị sót,
do đó nên ưu tiên threshold thấp.

Box của SAM3 và câu trả lời của judge được lưu cache, nên chạy lại `preview` với threshold khác sẽ nhanh và không tốn
thêm token cho judge. `run` không ghi đè file label. Để gán label lại với threshold mới, xóa các file label trước.

## Lựa chọn engine

`config.json` (có thể commit) lưu các lựa chọn:

| Key | Giá trị | Ghi chú |
|---|---|---|
| `compile.engine` | `claude` (mặc định), `codex`, `agy` | Một agent CLI đã đăng nhập sẵn; dòng lệnh nằm trong `compile.commands`. Có thể dùng tên tự thêm, miễn là tên đó có dòng lệnh trong `compile.commands` |
| `judge.engine` | `none` (mặc định), `jev`, `gemini`, `claude`, `codex`, `agy` | Judge chấm box. `none` không gửi ảnh ra ngoài và không tốn token khi gán label |

| `judge.engine` | Cách hoạt động | Yêu cầu | Kết quả đo |
|---|---|---|---|
| `none` | Chỉ dùng SAM3 | Không | AUC 0,922 |
| `jev` | 8 crop mỗi request qua `typesafe-sdk`. Chờ và thử lại khi gặp rate limit (429), lỗi server hoặc mất kết nối; báo lỗi ngay nếu server yêu cầu chờ quá 5 phút | `TYPESAFE_API_KEY` | AUC 0,947 (kết hợp) |
| `gemini` | 8 crop mỗi request qua REST (Gemini Decision). Chờ và thử lại khi gặp rate limit (429) hoặc mất kết nối | `GEMINI_API_KEY` | AUC 0,978 (kết hợp) |
| `claude` | Tối đa 12 crop được đánh số trong một file `sheet.png`, gửi kèm `label.md`. Agent trả lời bằng tỷ lệ phần trăm ở dạng JSON. Dự án mới dùng model `claude-haiku-5-5` | CLI `claude` | AUC 0,969 (kết hợp), đo khi không ghim model. Haiku 5.5 chưa đo |
| `agy` | Giống `claude` | CLI `agy` | Đã chạy trên một ảnh thử; chưa đo |
| `codex` | Giống `claude` | CLI `codex` | **Chưa kiểm chứng**: chưa thấy đọc được ảnh |

Trước khi tin dùng `agy` hoặc `codex`, chạy `doctor --online` và `preview 3`.

- Dòng lệnh: các dòng lệnh, gồm cả cách đính kèm ảnh bằng `{image}`, nằm trong `judge.agent.commands` và có thể chỉnh
  sửa. Khi sửa dòng lệnh của engine đang dùng, kể cả `--model`, các box được chấm lại thay vì dùng điểm đã cache từ lệnh
  cũ.
- Model của `claude`: dự án tạo bằng phiên bản cũ giữ nguyên dòng lệnh cũ, tức là dùng model mặc định của CLI. Để ghim
  model, thêm `"--model", "claude-haiku-5-5"` vào `judge.agent.commands.claude`, ngay sau `"{prompt}"`. Lệnh mẫu của
  `codex` và `agy` chưa ghim model.
- Câu trả lời lỗi: khi agent trả lời sai định dạng, request được thử lại (`judge.agent.retries`). Hết số lần thử lại thì
  ảnh đó bị đánh dấu lỗi. Câu trả lời lỗi không bao giờ bị tính là score 0.

### Cách kết hợp score

- Không có judge: threshold áp dụng cho score của SAM3.
- Có judge: chỉ box có score SAM3 ≥ `0.3` được gửi tới judge. Threshold áp dụng cho
  0,5 × score SAM3 + 0,5 × score của judge cho class đó.
- Phạm vi: judge đã chọn chấm mọi class được gán label.

SAM3 luôn chạy tất cả phrase của một class trên toàn ảnh và trên các tile 2x2.

### Chi phí của Gemini Decision

Mỗi box tốn khoảng 1.400 token đầu vào. Với giá công bố khoảng 0,10 USD cho một triệu token đầu vào (đầu ra miễn phí),
1.000 ảnh, mỗi ảnh khoảng 15 box, tốn khoảng 2 USD. Ở free tier, yếu tố làm chậm quá trình chạy là rate limit, không
phải giá.

## File `.env`

File nằm trong thư mục dự án, có quyền `0600` và **không được commit** (`init` thêm file vào `.gitignore`). Biến môi
trường thật luôn được ưu tiên hơn `.env`.

| Biến | Ý nghĩa |
|---|---|
| `SAM3_CHECKPOINT` | Đường dẫn tới `sam3.pt`. `~` được mở rộng, đường dẫn tương đối tính từ thư mục dự án. Nếu không đặt, dùng `models/sam3.pt` |
| `GEMINI_API_KEY` | Dùng khi `judge.engine` là `gemini` |
| `TYPESAFE_API_KEY` | Dùng khi `judge.engine` là `jev` |

## Các file của dự án

| File | Ý nghĩa |
|---|---|
| `config.json` | Engine cho `compile` và judge, dòng lệnh của agent, device chạy SAM3 |
| `.env` | Thiết lập riêng của máy và API key (không commit) |
| `prompts.yaml` | Do `compile` tạo, có thể chỉnh sửa thủ công. Mỗi class có `sam3` (các phrase cho SAM3) và `describe` (mô tả cho judge) |
| `datasets/labels/*.txt` | Label của các ảnh đã xử lý. Không bị ghi đè; xóa file để gán label lại cho ảnh đó |
| `work/cache/` | Box gốc của SAM3 và câu trả lời của judge theo từng ảnh. Có thể xóa, nhưng judge trả phí sẽ tính phí lại |
| `work/errors/` | Các ảnh bị lỗi trong khi `run`. Chúng được xử lý lại ở lần chạy sau |

### Chạy tiếp sau khi gián đoạn

- `run` bị dừng: chạy lại lệnh sẽ tiếp tục từ chỗ đã dừng.
- Judge hỏng: `run` và `preview` dừng sớm khi gặp lỗi 401/403, không tìm thấy hoặc không chạy được agent CLI, hoặc 3 ảnh liên tiếp lỗi ở judge; kiểm tra bằng `anno-sam3 doctor --online`, sửa lỗi rồi chạy lại.
- Judge bị rate limit: các batch đã hoàn thành được giữ trong cache.

### Dự án tạo bằng phiên bản cũ

Phiên bản cũ dùng tên `jev` cho phần nay là `describe` và `judge`. Với file cũ, công cụ báo lỗi kèm nội dung cần sửa:

- `prompts.yaml`: đổi tên trường `jev` của mỗi class thành `describe`, hoặc chạy `compile --force`.
- `config.json`:
  - Phần judge: phần `jev` được đổi thành `judge`. Chạy lại `anno-sam3 init` sẽ thêm phần mới, bỏ phần cũ và giữ nguyên
    phần còn lại.
  - Checkpoint: key `checkpoint` trong `sam3` không còn được đọc. Dùng `SAM3_CHECKPOINT` thay thế.
- `calibration.yaml` và `samples/`: không còn được dùng và có thể xóa.

Khi cập nhật lên phiên bản này, nếu judge là `claude`, `codex` hoặc `agy`, điểm judge đã cache không còn dùng được: lần
`preview` hoặc `run` tiếp theo chấm lại các box của ảnh được xử lý và tốn token một lần. Cache của SAM3, Jev và Gemini
không bị ảnh hưởng.

## Dữ liệu gửi ra ngoài

- `compile`: nội dung `label.md` và tên các class, qua agent CLI đã chọn. Không gửi ảnh; agent chạy trong một thư mục
  rỗng.
- `jev`, `gemini`: crop quanh mỗi box ứng viên (có khung đỏ) và mô tả các class.
- `claude`, `codex`, `agy` làm judge: sheet chứa các crop và toàn bộ `label.md`, gửi tới dịch vụ của agent đó.
- `none` và SAM3: không gửi gì. SAM3 chạy hoàn toàn trên máy local.
- `doctor --online`: một ảnh trống 64 px và một câu hỏi ngắn.

## GPU

Yêu cầu GPU có bộ nhớ từ 4 GB.

- Bộ nhớ: mức đỉnh đo được là 4,0–5,8 GiB (ảnh tối đa 3680×2760, 4 phrase). Card 4 GiB vẫn hoạt động vì WSL2 mượn RAM
  hệ thống, do đó card 4 GiB **chỉ được hỗ trợ trên WSL2**. Linux native chưa được thử và có thể cần card lớn hơn.
- Tốc độ: trên RTX 3050 4 GB với tile 2x2, mỗi ảnh mất khoảng 10–11 giây với 1 phrase và 15–18 giây với 4 phrase.

## Điều kiện đo số liệu

Luôn kiểm tra label bằng công cụ review trước khi sử dụng.

Số liệu đo trên một bộ dữ liệu ổ gà (một class, 75 ảnh test, 235 box; AUC xếp box đúng trên box sai): chỉ SAM3
đạt 0,922; kết hợp với Jev đạt 0,947, với `claude` đạt 0,969, với Gemini đạt 0,978.

- Một bài toán, một bộ ảnh: class và ảnh khác có thể cho kết quả khác.
- Không dùng để chọn threshold: AUC chỉ đo khả năng xếp hạng nên không cho biết nên dùng threshold nào.
- Số của `claude` đo khi không ghim model, nên không áp dụng cho Haiku 5.5.
- Chưa đo: `claude-haiku-5-5`, `codex` và `agy`.
