package edu.mdip.worldlens;

import java.io.ByteArrayOutputStream;
import java.util.Arrays;

/**
 * Voice activity detection for one spoken question. Pure Java so it can be
 * tested on a desktop JVM with real recordings. Feed it consecutive 20 ms
 * frames of 16 kHz mono PCM16; it keeps only the last 300 ms while waiting, so
 * ambient sound is never accumulated.
 *
 * Noise handling (live, hands-free noise was taken for speech and kept the microphone open
 * until the 12 s limit):
 *  - the noise floor is learned from the last second of sound, not only from frames already
 *    below the threshold, and has no low cap, so a steady loud room raises the threshold;
 *  - the floor is remembered between questions instead of restarting from silence;
 *  - speech rises and falls between syllables, a fan, engine or hum does not. Sound that stays
 *    level for a second is treated as noise: it ends the question (or is dropped when nothing
 *    else was said) and becomes the new floor.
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
    static final int WINDOW = 50;                          // 1 s of frame levels
    static final double STEADY_RATIO = 0.5;                // quiet/loud level ratio above this = not speech
    static final int STEADY_FRAMES = 30;                   // 0.6 s more of level sound after a level 1 s window
    private static final double MAX_FLOOR = 0.25;

    /** The last learned floor, so the next question starts already adapted to the room. */
    private static volatile double rememberedFloor = 0.004;

    private final ByteArrayOutputStream pcm = new ByteArrayOutputStream(RATE * 2);
    private final double[] recent = new double[WINDOW];
    private int recentCount, recentAt;
    private double floor = rememberedFloor;
    private int loud, quiet, voicedFrames, frames, speakingFrames, steady;
    private boolean speaking, anySignal;
    private byte[] utterance;
    private double lastRms, lastThreshold;

    byte[] utterancePcm() { return utterance; }
    boolean speaking() { return speaking; }
    double rms() { return lastRms; }
    double threshold() { return lastThreshold; }
    double floor() { return floor; }

    static void resetRememberedFloor() { rememberedFloor = 0.004; }

    static double thresholdFor(double floor) {
        // Quiet room: 3x the floor (as before). Loud room: 1.8x plus a margin, so a voice close to
        // the phone still passes over steady noise.
        return Math.max(0.012, Math.min(floor * 3 + 0.006, floor * 1.8 + 0.03));
    }

    private void remember(double rms) {
        recent[recentAt] = rms;
        recentAt = (recentAt + 1) % WINDOW;
        if (recentCount < WINDOW) recentCount++;
    }

    private double percentile(double p) {
        double[] values = Arrays.copyOf(recent, recentCount);
        Arrays.sort(values);
        return values[(int) Math.round(p * (values.length - 1))];
    }

    private void setFloor(double value) {
        floor = Math.max(0.0005, Math.min(MAX_FLOOR, value));
        rememberedFloor = floor;
    }

    Event push(short[] frame) {
        frames++;
        double sum = 0;
        boolean nonZero = false;
        for (short s : frame) { sum += (double) s * s; if (s != 0) nonZero = true; }
        double rms = Math.sqrt(sum / frame.length) / 32768.0;
        if (nonZero) anySignal = true;
        if (!anySignal && frames * 20 >= DEAD_MIC_MS) return Event.DEAD_MIC;

        double threshold = thresholdFor(floor);
        lastRms = rms;
        lastThreshold = threshold;
        boolean voiced = rms > threshold;
        remember(rms);
        if (!speaking) {
            // Half a second of sound is enough to learn the room, even when all of it is above the
            // old threshold (a noise that started while waiting). The 30th percentile ignores the
            // first loud frames of a word.
            if (recentCount >= WINDOW / 2) setFloor(floor * 0.8 + percentile(0.3) * 0.2);
            else if (!voiced) setFloor(floor * 0.97 + rms * 0.03);
        }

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
                speakingFrames = 0;
                steady = 0;
                return Event.SPEECH_START;
            }
            return Event.NONE;
        }
        speakingFrames++;
        if (voiced) { voicedFrames++; quiet = 0; } else quiet++;

        // Once the 1 s window holds only sound heard since speech started, check whether it moves.
        boolean level = false;
        if (speakingFrames >= WINDOW) {
            double high = percentile(0.8);
            level = high > threshold && percentile(0.2) > STEADY_RATIO * high;
        }
        steady = level ? steady + 1 : 0;
        if (steady >= STEADY_FRAMES) {
            // A second of level sound: noise, not a voice. It becomes the floor. Whatever was said
            // before it started is still sent; noise alone is dropped.
            setFloor(percentile(0.5));
            int spokenFrames = voicedFrames - steady - WINDOW;
            if (spokenFrames * 20 >= MIN_SPEECH_MS) {
                byte[] all = pcm.toByteArray();
                int keep = Math.max(0, all.length - steady * FRAME * 2);
                utterance = Arrays.copyOf(all, keep);
                return Event.UTTERANCE;
            }
            return discard();
        }

        boolean ended = quiet * 20 >= END_SILENCE_MS;
        boolean tooLong = pcm.size() / 2 * 1000 / RATE >= MAX_UTTERANCE_MS;
        if (!ended && !tooLong) return Event.NONE;
        if (voicedFrames * 20 < MIN_SPEECH_MS) return discard();
        utterance = pcm.toByteArray();
        return Event.UTTERANCE;
    }

    private Event discard() {
        pcm.reset();
        speaking = false;
        loud = quiet = voicedFrames = speakingFrames = steady = 0;
        return Event.DISCARDED;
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
