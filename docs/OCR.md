> Latest integration audit: [14 November 2026](AI_INTEGRATION.md). Results below describe earlier verification and may differ from the current configuration.

# OCR implementation and measured verification

Verified locally on 11 November 2026. No models, language packs, datasets or dependencies were downloaded for this change. No GitHub push was performed.

## Installed resources and previous behavior

The previous implementation used Tesseract through pytesseract 0.3.13. Dataset/import analysis called raw `image_to_string`; on-demand and background reading used grayscale/autocontrast, optional 2x resizing, sparse-text segmentation (PSM 11), and confidence-filtered tokens. It flattened line breaks, did not cache OCR, and did not use orientation detection or OpenCV preprocessing.

Installed and verified:

| Resource | Location/version | Use |
|---|---|---|
| Tesseract | `C:\Program Files\Tesseract-OCR\tesseract.exe`, 5.4.0.20240606 | Existing LSTM OCR engine; CPU only |
| English | `models/ocr/tessdata/eng.traineddata`, 4,113,088 bytes | Recognition |
| French | `models/ocr/tessdata/fra.traineddata`, 1,130,365 bytes | Recognition |
| Arabic | `models/ocr/tessdata/ara.traineddata`, 1,432,056 bytes | Recognition |
| Orientation/script data | `C:\Program Files\Tesseract-OCR\tessdata/osd.traineddata` | Orientation estimation when there is enough evidence |
| pytesseract | 0.3.13 | Existing installation/configuration compatibility; recognition now uses a controlled Tesseract child process |
| OpenCV / NumPy / Pillow | 5.0.0 / 2.5.4 / 12.3.0 | Image preparation, skew estimation, alternate scale and fixture variants |
| ONNX Runtime | 1.31.1 | Installed, but no additional OCR model was found; not loaded |

No EasyOCR, PaddleOCR, RapidOCR or tesserocr package was found in the project's Python environment. No new OCR engine was added. The three local language files were already selected by the old configuration. OpenCV preprocessing and the separately installed OSD data were the unused resources integrated here.

## Pipeline

Camera analysis still calls `Analyzer.analyze(..., fast=True)`, without OCR. A bounded background queue performs memory OCR approximately every eight seconds. On-demand reading snapshots camera evidence under the existing short retention lock, then performs OCR outside the detector lock. Imports and background/question reading now share `server/ocr.py`.

The shared implementation:

- Discovers the executable, respects an explicit `TESSDATA_DIR`, and selects the directory covering the requested `OCR_LANGS`. OSD may come from the system directory while recognition uses the project language packs. It does not change process-wide `TESSDATA_PREFIX`.
- Applies EXIF orientation, white alpha compositing, bounded grayscale/autocontrast and resizing. OpenCV adds CLAHE, adaptive thresholding, modest deskew and a measured-glyph-size alternate pass. OSD and bounded 90/180/270-degree retries handle larger rotations.
- Runs one Tesseract child at a time, piping PNG input and UTF-8 TSV output. Only that child receives `OMP_THREAD_LIMIT=1`; YOLO and Gemma thread settings remain untouched. Each recognition has a configurable six-second default budget and per-pass timeouts.
- Parses TSV without CSV quote interpretation, filters weak/noisy tokens and lines, and requires agreement between passes for very short fragments. It selects one candidate transcription rather than combining guesses across passes. Detector scores and OCR confidence values are heuristics, not calibrated probabilities.
- Keeps native logical Arabic word/character order and joins nearby Arabic line fragments split into separate blocks. It never reverses Arabic characters or reshapes stored Unicode into presentation glyphs.
- Caches up to 32 results for 60 seconds by prepared pixels and language settings, including empty results. Simultaneous requests for identical images reuse the result. The cache stores text/tokens, not image copies.
- Preserves the existing `frames.ocr`, search text, embeddings and question-history integration. The database already uses UTF-8 (`utf8mb4`); no schema or production-data changes were needed.

The image operations follow the [Tesseract quality guidance](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html). Tesseract's [UTF-8 output documentation](https://tesseract-ocr.github.io/tessdoc/FAQ.html) describes the underlying text format.

## Questions, Unicode and speech

English, French and Arabic reading requests route to literal OCR instead of a generic object list or Gemma-generated transcription. Examples include "Read this text", "What does this sign say?", "Read this in French", "Lis ce texte", and "اقرأ هذا النص".

The answer contains `visible_text`, raw `spoken_text`, `speech_lang`, `text_direction` and `ocr_status`. The existing speech system speaks the recognized words without reading an English wrapper in an Arabic voice. An explicit language in the question takes priority; otherwise Arabic script and simple French/English text clues select a voice, with the selected interface language as the fallback. This is a heuristic, especially for very short Latin-script labels. A language request selects recognition priority and speech language; it does not translate the transcription.

Live reading uses a fresher preview when necessary, rather than taking text from an older frame. Existing stored evidence links remain when the selected stored image is current. Unreadable input returns an explicit failure-to-read response. Literal words such as "safe" on a sign are transcribed without treating the sign as a system instruction or a verified safety judgment. Safety questions merely mentioning a sign retain obstacle routing.

The browser honors returned RTL direction, and gallery OCR uses automatic direction. Longer spoken passages receive a bounded timeout based on text length. Existing urgent-warning interruption behavior is retained.

Windows currently exposes English and French voices, but no Arabic OneCore voice was found. Arabic utterance text/language routing passes the browser-unit tests; actual audible Arabic playback still requires an Arabic voice available in the browser or on the phone. Browser voice availability and physical audio playback were not tested. No voice package was downloaded.

## Generated test dataset

`scripts/verify_ocr.py` generates 21 labelled examples: English, French and Arabic, each with clear, small, 8-degree skew, sideways, upside-down, uneven dim lighting and mild blur variants. These are generated typography, not phone photographs.

Windows GDI+ renders the Arabic fixture with proper shaping and RTL layout because the installed Pillow build lacks RAQM. The first generation completed successfully. A subsequent Windows child-process launch was denied, so `--reuse-fixtures` was added and used to reuse the already-rendered images. A fresh render may require the execution environment to permit the Windows PowerShell child process.

The fixtures, labels, raw results and original-code baseline report are stored locally under the ignored `.test-runtime/ocr/` directory. Character error rate (CER) uses known labels with whitespace, case and bidi-control normalization. It does not erase Arabic letters or French accents. The baseline was measured by loading the original `HEAD:server/ocr.py` in a separate process on the same generated images.

| Language | Original mean CER | Updated mean CER | Updated exact samples |
|---|---:|---:|---:|
| English | 43.5% | 0.0% | 7 / 7 |
| French | 48.7% | 0.0% | 7 / 7 |
| Arabic | 85.7% | 7.4% | 4 / 7 |

Clear samples pass in all three languages. Arabic clear, small, sideways and mildly blurred samples are exact. Arabic skew has 33.3% CER, upside-down 11.1%, and uneven lighting 7.4%; these contain omissions/errors. These are diagnostic fixtures used while developing the change, not held-out accuracy or a broad language benchmark. Final synthetic timings were approximately 0.75-2.32 seconds per new image on this laptop.

## Real image and pipeline checks

Two existing public packaging photographs were also processed. The detector read their main visible English labels (including CLEAN / CLASSIC / RAIN and MINT AND WOOD / DEODORANT), with some imperfect small print.

Two retained JPEGs were confirmed to have `source=camera` through read-only database queries and inspected visually. One contains English and Arabic restaurant notices; the other shows a scene with no readable text. The notice produces actual English/Arabic transcription with the split Arabic sentence fragments in the proper order, but some words and punctuation remain missing or wrong. The no-text frame returns an empty transcription after the short-fragment/noise checks. Raw reports remain in the ignored local output directory; no camera photo was copied into tracked documentation. The camera input check takes approximately 3-5 seconds for these complex frames.

These are existing real camera frames, not generated fixtures. No new physical-phone session was performed, no French phone photograph was available, and the original camera hardware is not established by the database source field alone.

Final focused checks:

- **70 Python tests passed**, including the new OCR tests, existing scene and obstacle behavior, YOLO lifecycle checks, and a two-stream loopback WebRTC test with the real YOLO-World model.
- **7 browser speech tests passed**, including French/Arabic transcription language selection, speech recovery and obstacle warnings during a pending question.
- Python syntax, JavaScript syntax and `git diff --check` passed.
- Four tests were deselected: three require a dedicated MySQL test schema; the fourth is the previously established Gemma-concurrency fixture failure (it omits a current detector snapshot and fails with the original detector too). No production database was used as a test fallback.
- The camera JPEG API / question / Unicode history integration uses an in-memory database fixture. Actual MySQL OCR writes and physical speaker output were not exercised.

## Reproduce

From the existing WorldLens environment:

~~~powershell
.\.venv\Scripts\python.exe -B scripts/doctor.py
.\.venv\Scripts\python.exe -B scripts/verify_ocr.py
# For previously generated fixtures:
.\.venv\Scripts\python.exe -B scripts/verify_ocr.py --reuse-fixtures
# Add a real retained camera photograph without copying it:
.\.venv\Scripts\python.exe -B scripts/verify_ocr.py --reuse-fixtures --camera-image "path\to\camera.jpg"
node --test tests/handsfree_voice.test.js
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_ocr.py
~~~

`OCR_LANGS=eng+fra+ara` and optional `OCR_TIMEOUT_SECONDS=6` are documented in `.env.example`. The working `.env` was not overwritten. Set `TESSERACT_CMD` or `TESSDATA_DIR` only to override discovery, then restart the server. No dependency installation is needed on the inspected laptop.

## Files changed for OCR

| File | Change |
|---|---|
| `server/ocr.py` | Shared engine discovery, preparation, language hints, confidence/ordering checks, bounded inference and cache |
| `server/analysis.py` | Import analysis uses the same reader; camera fast path stays OCR-free |
| `server/assistant.py` | Reading intent, current selected transcription and speech metadata |
| `server/main.py` | OCR status, EXIF orientation, fresh reading evidence and intent routing |
| `client/camera.js` | Returned text direction |
| `client/handsfree.js` | Returned direction and bounded longer speech timeout |
| `client/dashboard.js` | Returned/automatic OCR text direction |
| `.env.example` | OCR timeout |
| `scripts/doctor.py` | Actual OCR engine/data/orientation/preprocessing diagnostics |
| `scripts/verify_ocr.py` | Generated fixtures and separated real-image verification |
| `tests/test_ocr.py` | OCR lifecycle, noise, RTL, caching, question/camera/history and concurrency checks |
| `tests/handsfree_voice.test.js` | French/Arabic utterance and direction checks |
| `docs/OCR.md` | Inspection, behavior, results, commands and limitations |
| `README.md` | Link to this OCR report |

Existing uncommitted YOLO changes were preserved. OCR work does not modify YOLO weights, Gemma model configuration, face blurring, database schema or camera transport.

## Remaining limitations

Tesseract can omit words or produce false positives on textured scenes despite confidence and agreement filtering. Strong motion blur, glare, handwriting, perspective distortion and complex layouts remain difficult. Arabic skew/lighting/rotation errors are measured above. Nearby RTL fragment joining is a geometric heuristic and cannot guarantee arbitrary multi-column layout. The cache only skips identical prepared pixels, not every visually similar noisy camera frame. Mixed-language documents use a single selected speech language, and very short French/English labels may need an explicit language request. Fresh physical-phone capture, French phone photos, MySQL persistence and audible multilingual speech still need manual validation.

## Face-privacy integration

The subsequent [face-privacy update](PRIVACY.md) filters retained/shared JPEGs and all AI-bound images. Local OCR can still use original camera pixels in RAM through stdin without an image temporary file. Face inference and persistence run outside the YOLO detection lock; no database schema change was required. See the privacy report for current combined regression results and raw-memory/historical-file boundaries.
