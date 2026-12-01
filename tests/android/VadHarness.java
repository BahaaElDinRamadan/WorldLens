package edu.mdip.worldlens;

import java.io.*;
import java.nio.file.*;
import java.util.Random;

/**
 * Desktop JVM harness for the app's real UtteranceDetector.
 * usage: VadHarness <mode> <in.wav|-> <out.wav>
 *   mode speech : pad the recording with 1.5 s noise before and 2 s after, as a live microphone would
 *   mode noise  : 8 s of room noise only
 *   mode zero   : 4 s of digital silence (blocked microphone)
 *   mode click  : 8 s of noise with one 100 ms burst
 *   mode fan    : the recording mixed into steady loud noise (fan / engine), 2 s before and 2 s after
 *   mode loud   : 10 s of steady loud noise only (must not become a question)
 *   mode tail   : the recording, then a steady loud noise that starts and never stops
 * Prints one line: EVENT <name> [<milliseconds>]. Writes the extracted utterance WAV for "speech".
 */
public class VadHarness {
    static short[] readWav(String path) throws IOException {
        byte[] b = Files.readAllBytes(Paths.get(path));
        int at = 12;
        while (at + 8 < b.length) {
            String id = new String(b, at, 4);
            int size = (b[at + 4] & 255) | (b[at + 5] & 255) << 8 | (b[at + 6] & 255) << 16 | (b[at + 7] & 255) << 24;
            if (id.equals("data")) {
                int n = Math.min(size, b.length - at - 8) / 2;
                short[] out = new short[n];
                for (int i = 0; i < n; i++) out[i] = (short) ((b[at + 8 + 2 * i] & 255) | (b[at + 9 + 2 * i] << 8));
                return out;
            }
            at += 8 + size;
        }
        throw new IOException("no data chunk");
    }

    static short[] noise(int samples, double amplitude, Random random) {
        short[] out = new short[samples];
        for (int i = 0; i < samples; i++) out[i] = (short) (random.nextGaussian() * amplitude * 32768);
        return out;
    }

    static short[] mix(short[] signal, double amplitude, Random random) {
        short[] out = new short[signal.length];
        for (int i = 0; i < signal.length; i++)
            out[i] = (short) Math.max(-32768, Math.min(32767, signal[i] + random.nextGaussian() * amplitude * 32768));
        return out;
    }

    /** Drops the recording's trailing silence so the noise starts right after the last word. */
    static short[] trimEnd(short[] signal) {
        int end = signal.length;
        while (end > 0 && Math.abs(signal[end - 1]) < 300) end--;
        return java.util.Arrays.copyOf(signal, end);
    }

    static short[] join(short[]... parts) {
        int n = 0;
        for (short[] p : parts) n += p.length;
        short[] out = new short[n];
        int at = 0;
        for (short[] p : parts) { System.arraycopy(p, 0, out, at, p.length); at += p.length; }
        return out;
    }

    public static void main(String[] args) throws Exception {
        Random random = new Random(7);
        short[] signal;
        switch (args[0]) {
            case "speech": signal = join(noise(24000, 0.003, random), readWav(args[1]), noise(32000, 0.003, random)); break;
            case "noise": signal = noise(128000, 0.004, random); break;
            case "zero": signal = new short[64000]; break;
            case "click": signal = join(noise(48000, 0.004, random), noise(1600, 0.2, random), noise(78400, 0.004, random)); break;
            case "fan": signal = join(noise(32000, 0.03, random), mix(readWav(args[1]), 0.03, random), noise(32000, 0.03, random)); break;
            case "loud": signal = noise(160000, 0.05, random); break;
            case "tail": signal = join(noise(24000, 0.003, random), trimEnd(readWav(args[1])), noise(16000 * 12, 0.05, random)); break;
            default: throw new IllegalArgumentException(args[0]);
        }
        UtteranceDetector detector = new UtteranceDetector();
        short[] frame = new short[UtteranceDetector.FRAME];
        for (int at = 0; at + frame.length <= signal.length; at += frame.length) {
            System.arraycopy(signal, at, frame, 0, frame.length);
            UtteranceDetector.Event event = detector.push(frame);
            if (event == UtteranceDetector.Event.UTTERANCE) {
                System.out.println("AT " + ((at + frame.length) * 1000L / UtteranceDetector.RATE));
                byte[] pcm = detector.utterancePcm();
                Files.write(Paths.get(args[2]), UtteranceDetector.wav(pcm));
                System.out.println("EVENT UTTERANCE " + (pcm.length / 2 * 1000 / UtteranceDetector.RATE));
                return;
            }
            if (event == UtteranceDetector.Event.DEAD_MIC) { System.out.println("EVENT DEAD_MIC"); return; }
            if (event == UtteranceDetector.Event.DISCARDED) System.out.println("EVENT DISCARDED");
        }
        System.out.println("EVENT NONE");
    }
}
