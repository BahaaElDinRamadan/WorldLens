
import logging
import os
import re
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

# Phrases Whisper is known to invent from background noise, music or distant chatter
# (training-data artefacts from video subtitles). Rejected only when they are the WHOLE transcript.
HALLUCINATED_PHRASES = {
    "thank you", "thank you very much", "thanks for watching", "thank you for watching",
    "please subscribe", "subscribe", "bye", "you", "okay", "so", "subtitles by the amara.org community",
    "merci", "merci beaucoup", "merci d'avoir regardé", "sous-titrage st' 501", "sous-titres réalisés par la communauté d'amara.org",
    "شكرا", "شكراً", "شكرا لكم", "شكرا على المشاهدة", "اشتركوا في القناة", "ترجمة نانسي قنقر",
}
# Whisper's own repetition signal: a segment whose text compresses this well is looping.
MAX_COMPRESSION_RATIO = 2.4


def _normal(text):
    import re
    return re.sub(r"[^\w\s']", " ", text.casefold()).split()


def looks_hallucinated(text):
    """True for transcripts that are almost certainly not a real question.

    Catches the two failure modes seen in live use: a known noise phrase on its own
    ("Thank you."), and one phrase looped several times ("The road ahead, the road ahead...").
    A genuine short question ("What is in front of me?") passes.
    """
    words = _normal(text)
    if not words:
        return True
    if " ".join(words) in HALLUCINATED_PHRASES:
        return True
    if len(words) < 6:
        return False
    # The whole transcript is one sentence of 4+ words said twice or more ("X. X." / "X. X. X.").
    for parts in (2, 3):
        if len(words) % parts == 0 and len(words) // parts >= 4:
            size = len(words) // parts
            if all(words[i * size:(i + 1) * size] == words[:size] for i in range(parts)):
                return True
    # Any 1-4 word phrase covering at least half of the transcript through repetition.
    for size in (1, 2, 3, 4):
        grams = [tuple(words[i:i + size]) for i in range(len(words) - size + 1)]
        if not grams:
            continue
        top = max(grams.count(g) for g in set(grams))
        if top >= 3 and top * size >= len(words) * 0.5:
            return True
    # Very low variety of words over a long transcript is another looping sign.
    return len(words) >= 12 and len(set(words)) / len(words) < 0.35


def _expose_pip_cuda_libraries():
    """Windows: make the cuBLAS/cuDNN DLLs installed by `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` loadable."""
    if os.name != 'nt':
        return
    import site
    import sys
    for root in {*site.getsitepackages(), site.getusersitepackages(), *(p for p in sys.path if p.endswith('site-packages'))}:
        nvidia = os.path.join(root, 'nvidia')
        if os.path.isdir(nvidia):
            for name in os.listdir(nvidia):
                folder = os.path.join(nvidia, name, 'bin')
                if os.path.isdir(folder):
                    os.add_dll_directory(folder)
                    os.environ['PATH'] = folder + os.pathsep + os.environ.get('PATH', '')


def _wants_cuda():
    want = os.getenv('WHISPER_DEVICE', 'auto').strip().lower()
    if want not in {'auto', 'cuda', 'cpu'}:
        raise ValueError('WHISPER_DEVICE must be auto, cuda or cpu')
    if want == 'cpu':
        return False
    _expose_pip_cuda_libraries()
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def get_speech_model():
    """Whisper on the NVIDIA GPU when CTranslate2 can really use it, otherwise on the CPU.

    WHISPER_DEVICE=auto|cuda|cpu, WHISPER_MODEL=base (default; larger models are a download you choose).
    A GPU that is present but unusable (missing cuBLAS/cuDNN DLLs) falls back to the CPU with a warning
    instead of failing the first spoken question.
    """
    name = os.getenv('WHISPER_MODEL', 'base').strip() or 'base'
    if _wants_cuda():
        try:
            import numpy as np
            model = WhisperModel(name, device='cuda', compute_type='float16')
            list(model.transcribe(np.zeros(16000, dtype='float32'), language='en', beam_size=1)[0])  # proves the CUDA libraries load
            log.info('Speech model "%s" running on the GPU (float16)', name)
            return model
        except Exception as exc:
            if os.getenv('WHISPER_DEVICE', 'auto').strip().lower() == 'cuda':
                raise
            log.warning('GPU speech recognition unavailable (%s); using the CPU. See docs/SETUP_NEW_MACHINE.md.', str(exc)[:160])
    log.info('Speech model "%s" running on the CPU (int8)', name)
    return WhisperModel(name, device='cpu', compute_type='int8')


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


ARABIC_LETTER = re.compile(r'[؀-ۿ]')
LATIN_LETTER = re.compile(r'[A-Za-zÀ-ɏ]')


def match_script(text, language, scores):
    """Correct the language label when it contradicts the alphabet of the words heard.

    Seen live: "what is the distance to the wall" came back labelled Arabic (short clip, Arabic
    selected in the app), so the answer was spoken in Arabic. Latin text is never Arabic and
    Arabic text is never English or French.
    """
    arabic, latin = len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
    if language == 'ar' and latin > arabic:
        return 'fr' if scores.get('fr', 0) > scores.get('en', 0) else 'en'
    if language != 'ar' and arabic > latin:
        return 'ar'
    return language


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
            # Looping output (Whisper's own compression-ratio signal) or a very unconfident decode.
            if getattr(segment, 'compression_ratio', 0) > MAX_COMPRESSION_RATIO or segment.avg_logprob < -1.2:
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
    if text and looks_hallucinated(text):
        # Treated like silence: the app hears "nothing" instead of sending noise to Gemma as a question.
        log.info('Voice transcription: discarded a likely noise hallucination (%d chars)', len(text))
        timing['discarded'] = 'hallucination'
        text = ''
    corrected = match_script(text, language, scores)
    if corrected != language:
        timing['language_corrected'] = f'{language}->{corrected}'
        language = corrected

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
