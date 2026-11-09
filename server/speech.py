
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from faster_whisper import WhisperModel


SUPPORTED_LANGUAGES = {"en", "fr", "ar"}

MAX_AUDIO_BYTES = 5 * 1024 * 1024


@lru_cache(maxsize=1)
def get_speech_model():
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )


def transcribe_audio(audio_bytes, suffix=".webm"):
    if not audio_bytes:
        raise ValueError("Empty audio recording")

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio recording is too large")

    if suffix not in {".webm", ".mp4", ".wav", ".ogg"}:
        raise ValueError("Unsupported audio format")

    with TemporaryDirectory() as folder:
        audio_path = Path(folder) / f"recording{suffix}"
        audio_path.write_bytes(audio_bytes)

        model = get_speech_model()

        segments, info = model.transcribe(
            str(audio_path),
            language=None,
            beam_size=5,
            vad_filter=True
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

    language = info.language

    if language not in SUPPORTED_LANGUAGES:
        return {
            "text": "",
            "language": language,
            "supported": False
        }

    return {
        "text": text,
        "language": language,
        "supported": True
    }
