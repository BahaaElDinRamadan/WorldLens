# Depth calibration data

Nothing here is measured yet. Put **your own** tape-measured data here; the app never applies a correction on its own.

**Capture protocol (phone, in the real app):** start recording, hold the phone at chest height and level, centre one object
(a chair works) in the view, measure with a tape from the phone's camera lens to the nearest face of the object, then run
`python scripts/probe_distance.py --url https://<laptop-ip>:8000 --code <code> --label chair --true <metres> --insecure`.
Take 3 shots at each of 1, 2, 3 and 5 m (12+ rows), in the room where you will really use it. Then
`python scripts/calibrate_depth.py report calibration/phone-results.csv`.

**Saved photos instead:** put photos in `images/`, list them in `manifest.csv` (`file,label,true_m[,x1,y1,x2,y2]`) and run
`python scripts/calibrate_depth.py images`.

If the report shows a consistent bias at all four distances, set `DEPTH_SCALE` in `.env` to the suggested value. If errors are
large and inconsistent, no scale will fix them; see "Limits" in `docs/PHONE_TEST.md`.
