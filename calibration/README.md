# Physical distance calibration

See [GPU distance and clock acceptance tests](../docs/GPU_DISTANCE_CLOCK_TESTS.md) for the live-phone protocol and commands.

Collect three independent centered measurements at each of 1, 2, 3 and 5 meters. New CSV rows record raw depth, applied scale, device/session/capture identity. Archive older-format CSVs; unknown-scale legacy rows cannot recommend a correction.

The suggestion is TOTAL DEPTH_SCALE, not another multiplier to compound. The report never changes .env. Validate on independent physical measurements before manually applying a correction.

Manual boxes in saved photos use EXIF-oriented original-image pixels and resize with the image. Prefer live probes to include actual camera/stream characteristics.
