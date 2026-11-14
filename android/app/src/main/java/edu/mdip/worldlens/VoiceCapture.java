package edu.mdip.worldlens;

import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.util.Log;

/**
 * Foreground microphone capture for one spoken question.
 *
 * Records 16 kHz mono PCM with AudioRecord, lets UtteranceDetector find the
 * start and end of speech, and returns the utterance as an in-memory WAV for
 * the server's existing Whisper endpoint. Audio is never written to disk.
 * The caller owns the lifecycle: start() opens the microphone, cancel() closes it.
 */
final class VoiceCapture {
    static final String TAG = "WorldLensVoice";

    interface Listener {
        void onListening();
        void onSpeechStart();
        void onUtterance(byte[] wav, int milliseconds);
        /** code: init, read, silent. The microphone is already released. */
        void onError(String code, String message);
    }

    private final Listener listener;
    private volatile boolean cancelled;

    VoiceCapture(Listener listener) { this.listener = listener; }

    void start() { new Thread(this::run, "voice-capture").start(); }

    /** run() releases the microphone itself; this never blocks the UI thread. */
    void cancel() { cancelled = true; }

    private AudioRecord open(int bufferBytes) {
        int[] sources = {MediaRecorder.AudioSource.VOICE_RECOGNITION, MediaRecorder.AudioSource.MIC};
        for (int source : sources) {
            try {
                AudioRecord record = new AudioRecord(source, UtteranceDetector.RATE, AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT, bufferBytes);
                if (record.getState() == AudioRecord.STATE_INITIALIZED) return record;
                Log.w(TAG, "AudioRecord source " + source + " not initialized");
                record.release();
            } catch (SecurityException | IllegalArgumentException ex) {
                Log.w(TAG, "AudioRecord source " + source + " failed: " + ex);
            }
        }
        return null;
    }

    private void run() {
        int minimum = AudioRecord.getMinBufferSize(UtteranceDetector.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        AudioRecord record = open(Math.max(minimum, UtteranceDetector.RATE * 2));
        if (record == null) {
            Log.e(TAG, "microphone: could not open AudioRecord (permission, or another app holds the microphone)");
            if (!cancelled) listener.onError("init", "Microphone could not be opened.");
            return;
        }
        try {
            record.startRecording();
            if (record.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                Log.e(TAG, "microphone: startRecording did not enter RECORDING state");
                if (!cancelled) listener.onError("init", "Microphone is busy.");
                return;
            }
            Log.i(TAG, "microphone: recording started, rate=" + UtteranceDetector.RATE);
            if (!cancelled) listener.onListening();
            capture(record);
        } catch (RuntimeException ex) {
            Log.e(TAG, "microphone: capture failed", ex);
            if (!cancelled) listener.onError("read", "Microphone recording failed.");
        } finally {
            try { record.stop(); } catch (RuntimeException ignored) { }
            record.release();
            Log.i(TAG, "microphone: released");
        }
    }

    private void capture(AudioRecord record) {
        UtteranceDetector detector = new UtteranceDetector();
        short[] frame = new short[UtteranceDetector.FRAME];
        long lastLog = System.currentTimeMillis();
        while (!cancelled) {
            int read = 0;
            while (read < frame.length && !cancelled) {
                int n = record.read(frame, read, frame.length - read);
                if (n < 0) {
                    Log.e(TAG, "microphone: read error " + n);
                    if (!cancelled) listener.onError("read", "Microphone recording failed.");
                    return;
                }
                read += n;
            }
            if (cancelled) return;
            switch (detector.push(frame)) {
                case DEAD_MIC:
                    Log.e(TAG, "microphone: only digital silence for 3 s; the microphone is blocked or muted");
                    listener.onError("silent", "The microphone is delivering no sound. Check the Android microphone privacy switch.");
                    return;
                case SPEECH_START:
                    Log.i(TAG, String.format("speech: started rms=%.4f threshold=%.4f", detector.rms(), detector.threshold()));
                    listener.onSpeechStart();
                    break;
                case DISCARDED:
                    Log.i(TAG, "speech: discarded a short noise burst");
                    break;
                case UTTERANCE:
                    byte[] pcm = detector.utterancePcm();
                    int milliseconds = pcm.length / 2 * 1000 / UtteranceDetector.RATE;
                    Log.i(TAG, "speech: utterance ended, " + milliseconds + " ms");
                    listener.onUtterance(UtteranceDetector.wav(pcm), milliseconds);
                    return;
                default:
                    break;
            }
            if (System.currentTimeMillis() - lastLog > 5000) {
                lastLog = System.currentTimeMillis();
                Log.d(TAG, String.format("level: rms=%.4f floor=%.4f threshold=%.4f speaking=%b",
                        detector.rms(), detector.floor(), detector.threshold(), detector.speaking()));
            }
        }
    }
}
