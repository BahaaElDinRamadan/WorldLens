"""Choose a device for model inference. No training takes place here."""
import os


def inference_device():
    import torch
    requested = os.getenv("INFERENCE_DEVICE", "auto").strip().lower()
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("INFERENCE_DEVICE must be auto, cuda or cpu")
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError("CUDA was requested but PyTorch cannot access the GPU")
    return "cpu"
