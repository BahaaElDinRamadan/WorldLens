# Writing alerts and faster reading

Date: 2026-11-30.

## Writing alerts

When legible writing comes into view, the phone says "Writing ahead/left/right. Ask me to read it." (in English, French or Arabic). It does not read the text aloud by itself; the user asks, and the reading path below answers.

How it works (`server/writing.py`, `Service.check_writing` in `server/main.py`):

1. At most once a second per camera, a PP-OCRv3 DB text detector (OpenCV DNN, 2.4 MB, about 30 ms on the CPU) looks for text regions.
2. The largest region is cropped and confirmed by Gemma ("is there legible writing?", about 0.5 s). Without a local image model, Tesseract confirms instead.
3. A confirmed region produces one alert. The same side is not repeated for 30 s. A rejected region is retried after 3 s.

The check runs in a background thread, never blocks detection, and is skipped while a question is being answered, so it never delays an answer.

Install the detector with `python scripts/setup_textdet.py`. Without it the server runs normally, without writing alerts.

### Measured (100 NYU Depth V2 rooms, each also with a drawn sign in English, French or Arabic)

| Method | Added signs found | Rooms flagged without an added sign |
|---|---|---|
| Text detector alone | 100/100 | 18/100 (bedding patterns, picture frames) |
| Detector + Tesseract check | 66/100 | 1/100 |
| **Detector + Gemma check (used)** | **99/100** | **5/100, of which 3 contain real writing (wall signs, a digital display)** |

Live on the phone, "Writing right" and "Writing left" fired when text came into view.

Limits: drawn signs are cleaner than real ones; very small or angled text may be missed. A false alarm is possible on strong regular patterns.

## Reading

"Read the text/sign" questions now go to Gemma first, with Tesseract as the fallback when Gemma fails or is not configured. Live: 1.2 s and a correct transcription, compared with 2–5 s and fragments from Tesseract on a full frame.
