# Dataset plan and provenance

## Included: COCO8

Downloaded from the official Ultralytics release URL:
https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip

Documentation: https://docs.ultralytics.com/datasets/detect/coco8/

This is eight COCO training-source images, with four in the package's train folder and four in val. It checks file handling, object detection, storage and retrieval wiring. It is too small and overlaps the detector's training domain, so it must not be used to claim held-out recognition accuracy.

The ZIP includes original YOLO annotation text files. The application does not read these as predictions. Attribution: COCO Consortium and Ultralytics. See https://cocodataset.org/#termsofuse for image and annotation terms and original-image rights. COCO paper: Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014.

## Graded object tests: COCO 2017 validation

Use https://cocodataset.org/#download to obtain validation images and matching annotations. Choose a fixed sample with indoor and outdoor objects. Store the selected filenames, sampling seed, source split and evaluation questions. Do not download the entire training corpus just to run the app; pretrained detection does not require it at inference time.

For formal object-detection evaluation use Ultralytics' validation API on a properly configured held-out dataset and report the matching metric (e.g. mAP), not Q&A keyword matches. The supplied evaluation script scores retrieval and records answer outputs; it is not a detector mAP implementation.

## Text questions: TextVQA

Official images/questions: https://textvqa.org/dataset/
Author-maintained dataset card: https://huggingface.co/datasets/facebook/textvqa

TextVQA asks questions that require reading visible text. Use validation examples with their reference answers. Review the source's image terms and citation instructions. It contains English questions, so it does not establish French/Arabic performance. Large downloads are intentionally left as a user-selected step.

## Local sequences

Create short consented recordings: door sign → chair → bottle → return to sign. Record image/question/time ground truth. Include blur, low light, no objects, ambiguous text, and camera changes. Multilingual signs need readable ground truth from a fluent speaker. Avoid face identities.

The visual-memory system stores timestamps when it receives/imports images; imported dataset timestamps are import times, not original photo dates. Dataset source files are not automatically deleted, but imported working copies expire with app retention.
