package edu.mdip.worldlens;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.LongSupplier;

/**
 * Prioritized speech for a blind user. Pure Java (the text-to-speech engine is injected) so the
 * rules can be tested on a desktop JVM. Not thread safe: call everything from the UI thread.
 *
 * Priority: URGENT warning &gt; ANSWER to the user's question &gt; GUIDANCE &gt; INFO object announcement.
 *  - An answer is split into sentence-sized parts and queued whole; nothing but an URGENT
 *    warning (or a newer answer / system message) may cut it.
 *  - An URGENT warning interrupts, and the part of the answer that was cut is restarted after it.
 *  - INFO (an ordinary chair/door/table seen by the detector) is spoken only when nothing else is
 *    queued, never repeats the same text inside a cooldown, and never queues behind an answer.
 */
final class SpeechQueue {
    enum Kind { URGENT, ANSWER, SYSTEM, GUIDANCE, INFO }

    interface Engine {
        boolean setLanguage(String code);
        boolean speak(String text, boolean flush, String id);
        void stop();
        boolean isSpeaking();
    }

    interface Host {
        /** Nothing is being spoken or waiting to be spoken any more. */
        void onIdle();
        /** The whole answer has been spoken (never called for an interrupted or failed one). */
        void onAnswerCompleted();
        /** The answer could not be spoken (no voice for the language, or repeated engine errors). */
        void onUnspeakable(String language, String reason);
        void log(String message);
    }

    static final int PART_CHARS = 220;
    static final long INFO_REPEAT_MS = 30_000;
    static final long INFO_GAP_MS = 5_000; // the server already spaces alerts >= 4 s apart
    static final long STALL_MS = 4_000;
    static final int MAX_ERRORS = 2;

    private static final class Part {
        final int generation, index; final Kind kind;
        Part(int generation, int index, Kind kind) { this.generation = generation; this.index = index; this.kind = kind; }
    }

    private final Engine engine;
    private final Host host;
    private final LongSupplier clock;
    private final Map<String, Part> live = new HashMap<>();
    private final Map<String, Long> infoSpoken = new HashMap<>();
    private long lastInfoAt = -1_000_000, lastActivity;
    private int counter;

    private List<String> parts = new ArrayList<>();
    private String answerLanguage = "en";
    private int generation, done, errors;
    private boolean answerActive, interrupted, pendingStart;
    private int urgentLive;
    private boolean completedAnswer;

    SpeechQueue(Engine engine, Host host, LongSupplier clock) {
        this.engine = engine; this.host = host; this.clock = clock;
    }

    /** True while anything is being spoken or is waiting to resume. */
    boolean busy() { return !live.isEmpty() || pendingStart || (answerActive && interrupted); }

    boolean answerInProgress() { return answerActive; }

    boolean acceptsInfo(String text) {
        long now = clock.getAsLong();
        Long before = infoSpoken.get(text);
        return !busy() && (before == null || now - before >= INFO_REPEAT_MS) && now - lastInfoAt >= INFO_GAP_MS;
    }

    boolean say(String text, String language, Kind kind) {
        if (text == null || text.trim().isEmpty()) return false;
        lastActivity = clock.getAsLong();
        switch (kind) {
            case ANSWER: startAnswer(text, language); return true;
            case URGENT: return urgent(text, language);
            case INFO:
                if (!acceptsInfo(text)) { host.log("object announcement suppressed (busy or repeated): " + text); return false; }
                infoSpoken.put(text, lastActivity); lastInfoAt = lastActivity;
                return plain(text, language, kind, false);
            case GUIDANCE:
                if (busy()) { host.log("guidance suppressed (busy): " + text); return false; }
                return plain(text, language, kind, false);
            default:
                dropAnswer("system message");
                return plain(text, language, kind, true);
        }
    }

    // ---- engine callbacks (UI thread) ----------------------------------------------------

    void onDone(String id) { finished(id, true, false); }
    void onStop(String id) { finished(id, false, false); }
    void onError(String id) { finished(id, false, true); }

    /** Call periodically: recovers if the engine silently never reports completion. */
    void watchdog() {
        if (busy() && !engine.isSpeaking() && clock.getAsLong() - lastActivity > STALL_MS) {
            host.log("tts: no completion callback; clearing " + live.size() + " queued utterances");
            live.clear(); pendingStart = false; answerActive = false; interrupted = false; urgentLive = 0;
            host.onIdle();
        }
    }

    void reset() {
        engine.stop();
        live.clear(); infoSpoken.clear(); pendingStart = false; answerActive = false; interrupted = false; urgentLive = 0;
        generation++;
    }

    // ---- internals -----------------------------------------------------------------------

    private void dropAnswer(String why) {
        if (answerActive) host.log("answer dropped (" + why + ") after " + done + "/" + parts.size() + " parts");
        answerActive = false; interrupted = false; pendingStart = false; generation++;
    }

    private void startAnswer(String text, String language) {
        if (answerActive && !interrupted && done < parts.size()) host.log("answer replaced by a newer answer");
        generation++;
        parts = split(text, PART_CHARS);
        answerLanguage = language; done = 0; errors = 0; answerActive = true; interrupted = false;
        if (urgentLive > 0) { // Speak it right after the warning that is playing now.
            pendingStart = true;
            host.log("answer queued behind urgent warning (" + parts.size() + " parts)");
            return;
        }
        enqueueAnswer(true);
    }

    private void enqueueAnswer(boolean flush) {
        pendingStart = false;
        if (!engine.setLanguage(answerLanguage)) {
            answerActive = false;
            host.onUnspeakable(answerLanguage, "no text-to-speech voice for " + answerLanguage);
            return;
        }
        host.log("answer started: " + parts.size() + " parts in " + answerLanguage + (done > 0 ? " (resuming at part " + (done + 1) + ")" : ""));
        for (int i = done; i < parts.size(); i++) {
            String id = "a" + generation + "-" + (++counter) + "-" + i;
            live.put(id, new Part(generation, i, Kind.ANSWER));
            if (!engine.speak(parts.get(i), flush && i == done, id)) {
                live.remove(id);
                host.log("tts: engine rejected answer part " + i);
                if (live.isEmpty()) { answerActive = false; host.onUnspeakable(answerLanguage, "engine rejected the text"); }
                return;
            }
        }
    }

    private boolean urgent(String text, String language) {
        boolean cut = answerActive && done < parts.size();
        if (cut && !interrupted) host.log("answer interrupted by urgent warning at part " + (done + 1) + "/" + parts.size());
        if (cut) interrupted = true;
        if (!engine.setLanguage(language)) return false;
        String id = "u" + (++counter);
        live.put(id, new Part(generation, -1, Kind.URGENT));
        urgentLive++;
        host.log("urgent warning started: " + text);
        if (!engine.speak(text, true, id)) { live.remove(id); urgentLive--; return false; }
        return true;
    }

    private boolean plain(String text, String language, Kind kind, boolean flush) {
        if (!engine.setLanguage(language)) return false;
        String id = (kind == Kind.INFO ? "i" : kind == Kind.GUIDANCE ? "g" : "s") + (++counter);
        live.put(id, new Part(generation, -1, kind));
        if (kind == Kind.INFO) host.log("object announcement started: " + text);
        if (!engine.speak(text, flush, id)) { live.remove(id); return false; }
        return true;
    }

    private void finished(String id, boolean completed, boolean failed) {
        Part part = live.remove(id);
        if (part == null) return;
        lastActivity = clock.getAsLong();
        if (part.kind == Kind.URGENT) {
            urgentLive = Math.max(0, urgentLive - 1);
            host.log("urgent warning " + (completed ? "completed" : "ended early"));
        } else if (part.kind == Kind.ANSWER && part.generation == generation && answerActive) {
            if (completed && part.index == done) {
                done++;
                if (done >= parts.size()) { answerActive = false; host.log("answer completed: " + parts.size() + " parts"); completedAnswer = true; }
            } else if (failed) {
                host.log("answer part " + part.index + " failed in the engine");
                if (++errors > MAX_ERRORS) {
                    for (String key : new ArrayList<>(live.keySet())) if (live.get(key).kind == Kind.ANSWER) live.remove(key);
                    answerActive = false;
                    host.onUnspeakable(answerLanguage, "text-to-speech failed repeatedly");
                }
            } else if (!completed) {
                host.log("answer part " + part.index + " cancelled (answer " + (interrupted ? "interrupted" : "replaced") + ")");
            }
        }
        if (urgentLive == 0 && answerActive && (interrupted || pendingStart) && !hasLive(Kind.URGENT)) {
            // The cut part restarts from its beginning so the user never hears half a sentence as the whole.
            for (String key : new ArrayList<>(live.keySet())) if (live.get(key).kind == Kind.ANSWER) live.remove(key);
            interrupted = false;
            enqueueAnswer(false);
            return;
        }
        if (live.isEmpty() && !pendingStart) {
            if (completedAnswer) { completedAnswer = false; host.onAnswerCompleted(); }
            host.onIdle();
        }
    }

    private boolean hasLive(Kind kind) {
        for (Part part : live.values()) if (part.kind == kind) return true;
        return false;
    }

    /** Sentence-aware split; every part is at most {@code max} characters. */
    static List<String> split(String text, int max) {
        List<String> sentences = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        String normalized = text.replace("\r", "").trim();
        for (int i = 0; i < normalized.length(); i++) {
            char c = normalized.charAt(i);
            current.append(c);
            boolean end = c == '.' || c == '!' || c == '?' || c == '؟' || c == '…' || c == '\n' || c == '۔' || c == ';';
            boolean spaceNext = i + 1 >= normalized.length() || Character.isWhitespace(normalized.charAt(i + 1));
            if (end && (c == '\n' || spaceNext)) {
                // Do not split decimals such as "2.5 meters" (a digit follows the dot without a space).
                sentences.add(current.toString().trim());
                current.setLength(0);
            }
        }
        if (current.toString().trim().length() > 0) sentences.add(current.toString().trim());
        List<String> result = new ArrayList<>();
        StringBuilder chunk = new StringBuilder();
        for (String sentence : sentences) {
            if (sentence.isEmpty()) continue;
            for (String piece : cut(sentence, max)) {
                if (chunk.length() > 0 && chunk.length() + 1 + piece.length() > max) { result.add(chunk.toString()); chunk.setLength(0); }
                if (chunk.length() > 0) chunk.append(' ');
                chunk.append(piece);
            }
        }
        if (chunk.length() > 0) result.add(chunk.toString());
        return result;
    }

    private static List<String> cut(String sentence, int max) {
        List<String> out = new ArrayList<>();
        String rest = sentence;
        while (rest.length() > max) {
            int at = Math.max(rest.lastIndexOf(',', max), Math.max(rest.lastIndexOf('،', max), rest.lastIndexOf(' ', max)));
            if (at < max / 3) at = max;
            out.add(rest.substring(0, at + (rest.charAt(at) == ' ' ? 0 : 1)).trim());
            rest = rest.substring(at + (rest.charAt(at) == ' ' ? 0 : 1)).trim();
        }
        if (!rest.isEmpty()) out.add(rest);
        return out;
    }
}
