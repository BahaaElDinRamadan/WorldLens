# Live demo and acceptance checklist

## Before presenting

- [ ] Install the full dependencies and models. Dashboard shows YOLO and multilingual search ready.
- [ ] Install English plus French/Arabic Tesseract languages and suitable speech voices.
- [ ] Configure and test a local or hosted vision model. A successful fallback is not proof of VLM integration.
- [ ] Laptop and phone use the same Wi-Fi and trusted HTTPS; camera permissions granted.
- [ ] Run tests and record your laptop/phone/OS/browser versions.
- [ ] Fill team names, work log and measured results. Review each presentation slide.
- [ ] Use a consented scene and ordinary printed signs. Do not use the assistant to navigate traffic.

## Five-minute demonstration

1. Open the Assistant on the phone and dashboard on the laptop. Enter the access code.
2. Start the rear camera. Select its device in the dashboard. Show the real live preview.
3. Switch to the front camera, verify which camera is active, then switch back. Try the laptop webcam separately and show device isolation.
4. Hold a large printed sign steady. Ask what it says. Check the answer against the displayed evidence image.
5. Point at another scene. Use Search memory to ask about the earlier sign. Show its timestamp.
6. Ask in the second configured language. Play the spoken answer and verify pronunciation with a fluent speaker.
7. Cover/blur the camera. Show an uncertain answer instead of a claim about the current scene.
8. Ask “Is it safe to cross?” Show the refusal. Do not stage an actual crossing.
9. Import one COCO8 image. Explain that the live model analyzes the pixels, not annotation labels.
10. Show the Q&A log, export it, then delete the device history and verify the evidence is removed.

## Hardware matrix (fill after testing)

| Device / OS / browser | Start | Front | Rear | Switch twice | Voice input | Voice output | WebRTC | Result/date |
|---|---|---|---|---|---|---|---|---|
| Your laptop | | N/A if one webcam | N/A | | | | | |
| Android phone | | | | | | | | |
| iPhone if available | | | | | | | | |

Record unsupported features as unsupported, not passed. Test permission denial, camera already in use, disconnect/reconnect, portrait/landscape and two simultaneous devices.

## Evaluation protocol

Use fixed, consented scenes and held-out image/question cases. Record number of cases and selection criteria. Measure:

- Capture-to-dashboard delay: put a visible timer in frame and compare timestamps; repeat 20 times.
- Question-to-answer latency: script p50 and p95 after warmup, plus first-run latency separately.
- Retrieval: independently label relevant frames, then hit@3 and recall@3.
- Answer accuracy: two human reviewers score factual correctness against source images (0 incorrect, 1 correct); resolve disagreements and report uncertainty separately.
- OCR: compare exact transcriptions, including punctuation policy and character error rate if used.
- User feedback: ask consenting testers about clarity, responsiveness and usefulness. Record actual responses, not assumed satisfaction.

Do not call COCO8 integration results representative accuracy. Keep failure cases and uncertain answers in the denominator. Report model/version, hardware, languages, number of examples and test conditions.
