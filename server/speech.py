
import logging
import time
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio


log = logging.getLogger('worldlens.voice')

SUPPORTED_LANGUAGES = {"en", "fr", "ar"}

MAX_AUDIO_BYTES = 5 * 1024 * 1024

# Whisper's automatic detection considers ~100 languages. Short spoken
# questions are often mislabelled (for example French "Lis ce texte" as
# English or Welsh). WorldLens only supports en/fr/ar, so choose among those.
HINT_TOLERANCE = 0.6
# When the best candidate is this unsure, trust the language chosen in the app.
UNSURE = 0.5

# Vocabulary (not sentences, so it cannot be echoed as a question) biases the small "base" model toward the words users say.
PROMPTS = {
    "en": "Vocabulary: chair, table, door, stairs, obstacle, distance, read, text.",
    "fr": "Vocabulaire : chaise, table, porte, escalier, obstacle, distance, lis, texte.",
    "ar": "المفردات: كرسي، طاولة، باب، درج، عائق، مسافة، اقرأ، نص.",
}


@lru_cache(maxsize=1)
def get_speech_model():
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )


def choose_language(probabilities, hint=None):
    """Pick en/fr/ar from Whisper's language probabilities.

    `probabilities` is an iterable of (language, probability). The user's
    selected language wins when it is nearly as likely as the best supported
    candidate, which resolves very short ambiguous utterances.
    """
    scores = {code: 0.0 for code in SUPPORTED_LANGUAGES}
    for code, probability in probabilities:
        if code in scores:
            scores[code] = max(scores[code], float(probability))
    best = max(scores, key=scores.get)
    if hint in scores and (scores[hint] >= scores[best] * HINT_TOLERANCE or scores[best] < UNSURE):
        return hint, scores[hint], scores
    return best, scores[best], scores


def transcribe_audio(audio_bytes, suffix=".webm", hint=None):
    if not audio_bytes:
        raise ValueError("Empty audio recording")

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio recording is too large")

    if suffix not in {".webm", ".mp4", ".wav", ".ogg"}:
        raise ValueError("Unsupported audio format")

    started = time.perf_counter()
    timing = {}
    with TemporaryDirectory() as folder:
        # The temporary file exists only while decoding; raw audio is never kept.
        audio_path = Path(folder) / f"recording{suffix}"
        audio_path.write_bytes(audio_bytes)

        try:
            audio = decode_audio(str(audio_path), sampling_rate=16000)
        except Exception as exc:
            raise ValueError("Audio could not be decoded") from exc

    seconds = len(audio) / 16000
    timing['decode_ms'] = round((time.perf_counter() - started) * 1000)
    if seconds < 0.3:
        log.info('Voice transcription: skipped, %.2fs of audio is too short', seconds)
        return {"text": "", "language": hint or "en", "supported": True, "seconds": round(seconds, 2)}

    tick = time.perf_counter()
    model = get_speech_model()
    timing['model_ms'] = round((time.perf_counter() - tick) * 1000)  # large only on the very first request
    tick = time.perf_counter()

    def run(language, prompt):
        segments, info = model.transcribe(
            audio,
            language=language,
            initial_prompt=prompt,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        kept = []
        for segment in segments:
            # Drop Whisper's well-known hallucinations on near-silence.
            if segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0:
                continue
            kept.append(segment.text.strip())
        return " ".join(kept).strip(), info

    # One encoder pass in the common case. Whisper detects the language and decodes from the same
    # encoding; measured under live load a *separate* detection pass cost 1.2-1.4 s of a 3 s request.
    # Only when its own top language differs from the supported choice (en/fr/ar, app language as
    # tie-breaker) is the audio decoded a second time in the chosen language.
    text, info = run(None, PROMPTS.get(hint))
    probabilities = info.all_language_probs or [(info.language, info.language_probability)]
    language, confidence, scores = choose_language(probabilities, hint)
    timing['rerun'] = language != info.language
    if timing['rerun']:
        text, info = run(language, PROMPTS[language])
    timing['transcribe_ms'] = round((time.perf_counter() - tick) * 1000)
    timing['total_ms'] = round((time.perf_counter() - started) * 1000)

    log.info(
        'Voice transcription: audio=%.1fs language=%s hint=%s confidence=%.2f chars=%d timing=%s',
        seconds, language, hint, confidence, len(text), timing,
    )

    return {
        "text": text,
        "language": language,
        "supported": True,
        "seconds": round(seconds, 2),
        "timing": timing,
    }


def warmup():
    """Load the model and run one tiny decode at startup so the first spoken question is not the slow one."""
    started = time.perf_counter()
    model = get_speech_model()
    silence = [0.0] * 16000
    import numpy as np
    list(model.transcribe(np.asarray(silence, dtype='float32'), language='en', beam_size=1)[0])
    log.info('Speech model warmed up in %d ms', round((time.perf_counter() - started) * 1000))
