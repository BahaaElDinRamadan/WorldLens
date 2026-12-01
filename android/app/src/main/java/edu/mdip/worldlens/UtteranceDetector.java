package edu.mdip.worldlens;

import java.io.ByteArrayOutputStream;

/**
 * Voice activity detection for one spoken question. Pure Java so it can be
 * tested on a desktop JVM with real recordings. Feed it consecutive 20 ms
 * frames of 16 kHz mono PCM16; it keeps only the last 300 ms while waiting, so
 * ambient sound is never accumulated.
 */
final class UtteranceDetector {
    enum Event { NONE, SPEECH_START, UTTERANCE, DISCARDED, DEAD_MIC }

    static final int RATE = 16000;
    static final int FRAME = RATE / 50;                    // 20 ms
    private static final int PREROLL_FRAMES = 15;          // 300 ms kept before speech
    private static final int START_FRAMES = 4;             // 80 ms above threshold starts speech
    private static final int END_SILENCE_MS = 700;   // was 900; every spoken question waits this long after the last word
    private static final int MIN_SPEECH_MS = 350;
    private static final int MAX_UTTERANCE_MS = 12000;
    private static final int DEAD_MIC_MS = 3000;           // all-zero audio: mic blocked or muted

    private final ByteArrayOutputStream pcm = new ByteArrayOutputStream(RATE * 2);
    private double floor = 0.004;
    private int loud, quiet, voicedFrames, frames;
    private boolean speaking, anySignal;
    private byte[] utterance;
    private double lastRms, lastThreshold;

    byte[] utterancePcm() { return utterance; }
    boolean speaking() { return speaking; }
    double rms() { return lastRms; }
    double threshold() { return lastThreshold; }
    double floor() { return floor; }

    Event push(short[] frame) {
        frames++;
        double sum = 0;
        boolean nonZero = false;
        for (short s : frame) { sum += (double) s * s; if (s != 0) nonZero = true; }
        double rms = Math.sqrt(sum / frame.length) / 32768.0;
        if (nonZero) anySignal = true;
        if (!anySignal && frames * 20 >= DEAD_MIC_MS) return Event.DEAD_MIC;

        double threshold = Math.max(0.012, Math.min(0.05, floor * 3 + 0.006));
        lastRms = rms;
        lastThreshold = threshold;
        boolean voiced = rms > threshold;
        if (!speaking && !voiced) floor = Math.min(0.02, floor * 0.97 + rms * 0.03);

        for (short s : frame) { pcm.write(s & 0xff); pcm.write((s >> 8) & 0xff); }
        if (!speaking && pcm.size() > PREROLL_FRAMES * FRAME * 2) {
            byte[] all = pcm.toByteArray();
            pcm.reset();
            pcm.write(all, all.length - PREROLL_FRAMES * FRAME * 2, PREROLL_FRAMES * FRAME * 2);
        }

        if (!speaking) {
            loud = voiced ? loud + 1 : 0;
            if (loud >= START_FRAMES) {
                speaking = true;
                voicedFrames = loud;
                quiet = 0;
                return Event.SPEECH_START;
            }
            return Event.NONE;
        }
        if (voiced) { voicedFrames++; quiet = 0; } else quiet++;
        boolean ended = quiet * 20 >= END_SILENCE_MS;
        boolean tooLong = pcm.size() / 2 * 1000 / RATE >= MAX_UTTERANCE_MS;
        if (!ended && !tooLong) return Event.NONE;
        if (voicedFrames * 20 < MIN_SPEECH_MS) {
            pcm.reset();
            speaking = false;
            loud = quiet = voicedFrames = 0;
            return Event.DISCARDED;
        }
        utterance = pcm.toByteArray();
        return Event.UTTERANCE;
    }

    static byte[] wav(byte[] pcm) {
        int total = pcm.length + 36;
        byte[] header = {
            'R','I','F','F', (byte) total, (byte) (total >> 8), (byte) (total >> 16), (byte) (total >> 24),
            'W','A','V','E', 'f','m','t',' ', 16,0,0,0, 1,0, 1,0,
            (byte) RATE, (byte) (RATE >> 8), (byte) (RATE >> 16), (byte) (RATE >> 24),
            (byte) (RATE * 2), (byte) ((RATE * 2) >> 8), (byte) ((RATE * 2) >> 16), (byte) ((RATE * 2) >> 24),
            2,0, 16,0, 'd','a','t','a', (byte) pcm.length, (byte) (pcm.length >> 8), (byte) (pcm.length >> 16), (byte) (pcm.length >> 24)
        };
        byte[] out = new byte[header.length + pcm.length];
        System.arraycopy(header, 0, out, 0, header.length);
        System.arraycopy(pcm, 0, out, header.length, pcm.length);
        return out;
    }
}
