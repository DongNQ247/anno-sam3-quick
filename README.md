# anno-sam3

Automatic object-detection labeling (YOLO format) with SAM3 running locally, driven by text. Moving to a new task only
needs a new `label.md`, `datasets/data.yaml` and a few sample images. Optionally, a **judge** (Jev, Gemini Decision or an
agent CLI) reviews every box SAM3 finds.

## Install

Needs Linux or WSL2, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and the **SAM 3** checkpoint `sam3.pt` (not 3.1).

```bash
uv tool install git+ssh://git@github.com/DongNQ247/anno-sam3-quick.git
```

The repository is private, so the install goes through your GitHub SSH key. If the `anno-sam3` command is not found, run
`uv tool update-shell` and open a new terminal.

```bash
uv tool install --reinstall git+ssh://git@github.com/DongNQ247/anno-sam3-quick.git   # update
uv tool uninstall anno-sam3                                                            # remove
```

## Quick start

```bash
mkdir my-project && cd my-project
anno-sam3 init        # asks: agent for compile, box judge, API key, path to sam3.pt
anno-sam3 doctor
```

Then:
1. Write `label.md`, set the classes in `datasets/data.yaml`, and put the images in `datasets/images/`.
2. Run `anno-sam3 compile`.
3. Put 20–30 hand-labeled images (YOLO format) in `samples/images/` and `samples/labels/`.
4. Run `anno-sam3 calibrate`, then `anno-sam3 preview 10`, then `anno-sam3 run`.

All commands run inside the project folder.

`init` asks the questions one by one. The API key question comes only for Jev or Gemini, and the key is typed hidden.
- **Re-running `init`:** current values are the defaults, and Enter keeps them. A key is never printed.
- **Checkpoint path:** must point to an existing file.
- **Everything else is kept:** the rest of `config.json`, including hand-edited `compile.commands`, and `.env`.

Without questions (scripts, CI):

```bash
anno-sam3 init --compile claude --judge none --checkpoint /path/to/sam3.pt --no-input
```

API keys are never taken as command-line arguments. Put them in `.env` or in the environment.

## Commands

| Command | What it does |
|---|---|
| `anno-sam3 init [--compile E] [--judge E] [--checkpoint PATH] [--no-input]` | Creates folders and template files and asks for engines, key and checkpoint. Adds `.env` and `work/` to `.gitignore` |
| `anno-sam3 doctor [--online]` | Checks the GPU, checkpoint, config, agent CLIs, keys, `label.md`, `data.yaml`, images, samples, `prompts.yaml` and `calibration.yaml`. Exits 1 on any failure and never prints a key. Offline by default; `--online` also makes one tiny call to the chosen judge and agent |
| `anno-sam3 compile [--force]` | One agent call: `label.md` and the class names → `prompts.yaml` |
| `anno-sam3 calibrate` | Runs on the sample images, picks settings per class, writes `calibration.yaml` and prints a report |
| `anno-sam3 preview N` | Runs the first N images and draws boxes to `work/preview/`; writes no labels |
| `anno-sam3 run` | Labels every image that has no label file yet |

A sample image with no objects needs an **empty** label file. A sample image without a label file is skipped. If `doctor`
reports no labeled samples, `calibrate` fails. `preview` and `run` still work with the default settings.

## Choosing engines

`config.json` (fine to commit) holds the choices:

| Key | Values | Notes |
|---|---|---|
| `compile.engine` | `claude` (default), `codex`, `agy` | An agent CLI you are already logged into; command lines are in `compile.commands` |
| `judge.engine` | `none` (default), `jev`, `gemini`, `claude`, `codex`, `agy` | Box judge. `none` sends no image out and costs no tokens while labeling |

| `judge.engine` | How it works | Needs | Status |
|---|---|---|---|
| `none` | SAM3 only | nothing | AUC 0.922 |
| `jev` | 8 crops per request through `typesafe-sdk` | `TYPESAFE_API_KEY` | AUC 0.947 (blended) |
| `gemini` | 8 crops per request through REST (Gemini Decision). Waits and retries on rate limits (429) and dropped connections | `GEMINI_API_KEY` | AUC 0.978 (blended) |
| `claude` | Up to 12 numbered crops in one `sheet.png`, sent with `label.md`. The agent replies with JSON percentages | `claude` CLI | AUC 0.969 (blended) |
| `agy` | Same as `claude` | `agy` CLI | Ran on one test image; not measured |
| `codex` | Same as `claude` | `codex` CLI | **Unverified**: not yet seen reading the image |

Before trusting `agy` or `codex`, run `doctor --online` and `preview 3`.
- **Commands:** the command lines, including how the image is attached with `{image}`, are in `judge.agent.commands` and can be
  edited.
- **Bad replies:** a broken agent reply is retried (`judge.agent.retries`). When the retries run out, that image fails. A
  broken reply is never counted as score 0.

**How the scores combine:**
- **Final score:** 0.5 × SAM3 score + 0.5 × the judge's score for the class.
- **Which boxes go to the judge:** only boxes with a SAM3 score ≥ 0.3.
- **What `calibrate` decides:** the threshold, and whether to use the judge for each class. The judge is used for a class only
  when it raises F1 by at least 0.02.
- **Changing the judge:** if you turn the judge on or off, or change its engine or model, after calibrating, `run` and
  `preview` refuse and ask you to run `calibrate` again. `doctor` reports the same.

**Cost of Gemini Decision:** about 1,400 input tokens per box. At the published price of about $0.10 per million input tokens
(output is free), 1,000 images with about 15 boxes each cost about $2. On the free tier the rate limit, not the price, is
what slows a run.

## `.env`

Lives in the project folder with mode `0600` and is **not committed** (`init` adds it to `.gitignore`). Real environment
variables always win over `.env`.

| Variable | Meaning |
|---|---|
| `SAM3_CHECKPOINT` | Path to `sam3.pt`. `~` is expanded, and a relative path starts from the project folder. If unset, `models/sam3.pt` is used |
| `GEMINI_API_KEY` | Used when `judge.engine` is `gemini` |
| `TYPESAFE_API_KEY` | Used when `judge.engine` is `jev` |

## Project files

| File | Meaning |
|---|---|
| `config.json` | Engines for `compile` and the judge, agent command lines, SAM3 device |
| `.env` | Machine-specific settings and API keys (not committed) |
| `prompts.yaml` | Made by `compile`, editable by hand. Each class has `sam3` (phrases for SAM3) and `describe` (description for the judge) |
| `calibration.yaml` | Made by `calibrate`. After editing `prompts.yaml` (including `describe`, `other` and `ignore_classes`), run `calibrate` again. Classes that no setting could find are listed under `weak` and run with defaults |
| `datasets/labels/*.txt` | Labeled images. Never overwritten; delete a file to label that image again |
| `work/cache/` | Raw SAM3 boxes and judge answers per image. Safe to delete, but a paid judge will charge again |
| `work/errors/` | Images that failed during `run`. They are retried on the next run |

**Resuming:**
- **Stopped `run`:** running it again carries on where it stopped.
- **Rate-limited judge:** batches that already finished stay in the cache.

Without `calibration.yaml`, `preview` and `run` use every phrase, 2x2 tiling, threshold 0.5 and no judge.

### Projects made with an earlier version

The earlier version used the name `jev` for what is now `describe` and `judge`. Old files fail with a message that says what
to change:

- **`prompts.yaml`:** rename each class's `jev` field to `describe`, or run `compile --force`.
- **`config.json`:**
  - **Judge section:** the `jev` section becomes a `judge` section. Running `anno-sam3 init` again adds the new section,
    drops the old one and keeps the rest.
  - **Checkpoint:** the `checkpoint` key under `sam3` is no longer read. Use `SAM3_CHECKPOINT` instead.
- **`calibration.yaml`:** cannot be fixed by hand; run `anno-sam3 calibrate` again. The file records the judge it was made with
  and a fingerprint of `prompts.yaml`, so renaming keys is not enough.

## Data sent off the machine

- **`compile`:** the text of `label.md` and the class names, through the chosen agent CLI. No images; the agent runs in an
  empty folder.
- **`jev`, `gemini`:** a crop of the image around each candidate box (with a red frame) and the class descriptions. Sample
  images are sent too during `calibrate`.
- **`claude`, `codex`, `agy` as judge:** the sheet of crops and the whole of `label.md`, sent to that agent's service.
- **`none` and SAM3:** nothing. SAM3 runs entirely on your machine.
- **`doctor --online`:** a blank 64 px image and one short question.

## GPU

4 GB or more.
- **Memory:** peak use measured 4.0–5.8 GiB (images up to 3680×2760, 4 phrases). A 4 GiB card works because WSL2 borrows
  system RAM, so 4 GiB cards are **supported on WSL2 only**. Native Linux is untested and may need a bigger card.
- **Speed:** on an RTX 3050 4 GB with 2x2 tiling, about 10–11 s per image with 1 phrase and 15–18 s per image with 4 phrases.

## About the numbers

- **Optimistic:** the numbers `calibrate` prints are picked on the sample images themselves. They are not a guaranteed
  accuracy.
- **Small classes:** with fewer than 10 sample objects the numbers are unreliable.
- **Weak classes:** a class with recall < 0.5 should be labeled by hand.
- **Review:** always check the labels in a review tool before using them.

Baseline on a pothole dataset (one class, 75 test images, 235 boxes, AUC of ranking true boxes above false ones):
- **AUC:** SAM3 alone 0.922, blended with Jev 0.947, with `claude` 0.969, with Gemini 0.978.
- **Caveats:**
  - The cut-off for the blended score was not chosen fairly on sample images.
  - `codex` and `agy` have no measurement.
  - These are numbers from one task on one image set.
