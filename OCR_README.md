# Vision Suite – Text reading (OCR) areas

OCR is a new **area method**, next to Normal / AI / AI trained / Part Train:
draw the region, choose **Text reading (OCR)**, set it up with
**OCR settings**, Test Detect, Save Area.  Everything after that (run log,
result picture, counters, MES, part rules, NG recovery, client) works like any
other area.

## Install

1. Copy next to `ui_pyqt6_improved.py`:
   `ocr_engine.py  ocr_rules.py  ocr_area.py  ocr_ui.py  apply_ocr_patch.py`
   and the folder `ocr_models/`.
2. Runtime (one of the two, never both):
   * CPU: `pip install onnxruntime`
   * NVIDIA GPU: `pip install "onnxruntime-gpu[cuda,cudnn]"`
     (CUDA 12 / cuDNN 9 come with the wheel)
3. `python apply_ocr_patch.py --check` → then `python apply_ocr_patch.py`
   It patches `ui_pyqt6_improved.py`, `cycle_rules.py`, `cycle_rules_ui.py`,
   writes `*.bak_ocr` backups once, and can be run again safely
   (it never writes a file that does not compile).

`vision_detect.py` is **not** changed: the program's `run_areas` /
`detect_area` are wrapped, OCR areas are read by the OCR engine, every other
area still goes to `vision_detect` exactly as before.

## GPU

Automatic.  At start the engine builds and runs a real CUDA session; if that
works OCR runs on the GPU, otherwise on the CPU (the reason is shown in the
OCR settings window: "OCR runs on: …").  Force with the environment variable
`OCR_DEVICE=cpu|cuda|auto`.  Models are loaded and run once when a model
opens (same place the AI areas warm up), so the first part is not slow.

## The 4 levels

| Level | What it does | Use for | 2-core CPU, measured* |
|---|---|---|---|
| 1 Fast | no text finder: straighten, split lines, small reader | clean print / labels / ink-jet at a fixed place | 5–13 ms |
| 2 Standard | small finder (any angle) + upside-down check + small reader | text that moves / turns, several lines | 9–23 ms |
| 3 Accurate | large finder + large reader + clean-up by text type, weak lines read twice | laser, dot print, misprints, dirty background | 26–62 ms |
| 4 Maximum | 5 clean-ups × 2 readers, char-by-char vote, 90/270 tried when weak | engraved, embossed, cast aluminium, low contrast | 160–480 ms |

\* small regions (≈ 400×100 px) on the 2-core test machine.  A normal
industrial PC is faster; on a GPU levels 3–4 are several times faster.
**Suggest level** in the OCR window runs all four on kept samples and picks the
fastest that reads every one right.

**Text type** picks the clean-up (Automatic, Printed, Ink-jet / dot,
Laser, Engraved, Embossed, Cast, Dirty).  **Format** (e.g. `AAA-9999`,
A letter, 9 digit, X letter/digit, ? any, lines split by `|`) fixes the usual
mix-ups (O/0, I/1, S/5, B/8) and is also an OK/NG check.  Characters default
to A–Z, 0–9 and symbols (no Chinese look-alikes); "Only these characters"
narrows it further.

## OK / NG

OK when: text was read, every character ≥ "sure %", and **every check**
passes.  Checks: is exactly, starts with, ends with, contains, does not
contain, characters at position, format, number of characters, number of
lines, pattern, **date** (format `DD/MM/YY`, `YYYY-MM-DD`, `DD MMM YYYY`,
`YYDDD` julian, `WWYY` week …  must be: today / within N days / not in the
future / not older than N days / not expired / any real date).
Line 0 = whole text, 1 = first line …

Values may use `{barcode}`, `{barcode[3:10]}` (3rd–10th character),
`{part}`, `{serial}`, `{today:DDMMYY}` – filled from the cycle at every run.

Part rules / own conditions can use `area.text  .conf  .lines  .chars
.date`, e.g. `'A7K' in lot.text and lot.lines == 2`.

## To the client

Per area: Send on/off, Prefix (e.g. `OCR1=`), separator between lines,
text when nothing was read (`NOREAD`), also when NG, optional `;OK/;NG`, and
whether it goes **before or after** the scene's OK/NG result.  Sent with the
scene result (after the MES upload when MES holds the result, like the
result itself).  With the Siemens S7 link the prefix is the string address
(e.g. `DB1.S46.254=`), same as the scanner prefix.

## Files

* `ocr_engine.py` – levels, device, models, clean-ups, voting, format (no Qt)
* `ocr_rules.py` – checks, dates, placeholders, client text (no Qt)
* `ocr_area.py` – area glue: wrappers, results, nesting, context, warm-up
* `ocr_ui.py` – OCR settings window
* `apply_ocr_patch.py` – 27 changes in the program, 4 in part rules
* `ocr_models/` – PaddleOCR PP-OCRv6 tiny/small + v5 ONNX (Apache-2.0,
  from the OnnxOCR project)

Area config (area `.json`): `"method": "ocr"`, `"ocr": {"read": …,
"rules": …, "output": …}`.  Old models open unchanged.
