package edu.mdip.worldlens;

import java.util.*;

/**
 * Desktop JVM test of the app's real SpeechQueue against a fake text-to-speech engine that
 * follows Android's semantics (QUEUE_FLUSH stops the current and queued utterances; completion
 * and stop callbacks arrive asynchronously, after speak() returns).
 * Run: javac ... && java edu.mdip.worldlens.SpeechQueueHarness   (exit code 1 on failure)
 */
public class SpeechQueueHarness {
    static int failures;
    static void check(boolean ok, String what) {
        System.out.println((ok ? "PASS " : "FAIL ") + what);
        if (!ok) failures++;
    }

    static final class Engine implements SpeechQueue.Engine {
        final Deque<String[]> queue = new ArrayDeque<>();     // {id, text}
        final List<String> spoken = new ArrayList<>();        // texts that played to the end
        final List<String> started = new ArrayList<>();       // every text that began playing
        final List<String> pendingStops = new ArrayList<>();
        final Set<String> unsupported = new HashSet<>();
        String language = "en";
        String playing;
        int failNext;
        public boolean setLanguage(String code) { if (unsupported.contains(code)) return false; language = code; return true; }
        public boolean speak(String text, boolean flush, String id) {
            if (flush) {
                if (playing != null) pendingStops.add(playing);
                for (String[] item : queue) pendingStops.add(item[0]);
                queue.clear(); playing = null;
            }
            queue.add(new String[]{id, text});
            return true;
        }
        public void stop() { speak("", true, "stop"); queue.clear(); }
        public boolean isSpeaking() { return playing != null || !queue.isEmpty(); }
        String current() { return playing == null ? null : playing; }
    }

    static final class Run implements SpeechQueue.Host {
        long now = 0;
        final Engine engine = new Engine();
        final SpeechQueue queue = new SpeechQueue(engine, this, () -> now);
        final Map<String, String> text = new HashMap<>();
        int idle; final List<String> unspeakable = new ArrayList<>();
        final List<String> log = new ArrayList<>();
        int completed;
        public void onIdle() { idle++; }
        public void onAnswerCompleted() { completed++; }
        public void onUnspeakable(String language, String reason) { unspeakable.add(language + ":" + reason); }
        public void log(String message) { log.add(message); }

        /** Deliver stop callbacks, then start the next utterance. */
        void settle() {
            for (String id : new ArrayList<>(engine.pendingStops)) queue.onStop(id);
            engine.pendingStops.clear();
            if (engine.playing == null && !engine.queue.isEmpty()) {
                String[] next = engine.queue.poll();
                engine.playing = next[0]; text.put(next[0], next[1]); engine.started.add(next[1]);
            }
        }
        /** Let the current utterance finish normally (or fail). */
        boolean finishCurrent() {
            settle();
            if (engine.playing == null) return false;
            String id = engine.playing; engine.playing = null;
            now += 1500;
            if (engine.failNext > 0) { engine.failNext--; queue.onError(id); }
            else { engine.spoken.add(text.get(id)); queue.onDone(id); }
            settle();
            return true;
        }
        void drain() { int guard = 0; settle(); while (finishCurrent() && guard++ < 200) { } }
        void drainParts(int n) { for (int i = 0; i < n; i++) finishCurrent(); }
    }

    static String sentence(int i, String word) { return "Sentence " + i + " describes the " + word + " in front of you in some detail."; }
    static String longText(int n) { StringBuilder b = new StringBuilder(); for (int i = 1; i <= n; i++) b.append(sentence(i, "room")).append(' '); return b.toString().trim(); }

    public static void main(String[] args) {
        // 1. A long answer is spoken fully while the detector keeps announcing chair/door/table.
        Run r = new Run();
        String answer = longText(40);
        r.queue.say(answer, "en", SpeechQueue.Kind.ANSWER);
        r.settle();
        int suppressed = 0;
        for (String info : new String[]{"Chair ahead.", "Door ahead.", "Table left.", "Chair ahead.", "Door ahead."}) {
            r.drainParts(1);
            if (!r.queue.say(info, "en", SpeechQueue.Kind.INFO)) suppressed++;
        }
        r.drain();
        String spokenAll = String.join(" ", r.engine.spoken);
        check(suppressed == 5, "object announcements never speak while an answer is in progress (" + suppressed + "/5 suppressed)");
        check(spokenAll.contains("Sentence 1 ") && spokenAll.contains("Sentence 40 "), "long answer: first and last sentences both spoken");
        check(r.engine.spoken.size() == SpeechQueue.split(answer, SpeechQueue.PART_CHARS).size(), "long answer: every part spoken (" + r.engine.spoken.size() + ")");
        check(!r.queue.busy() && !r.queue.answerInProgress(), "queue idle after the answer (microphone may resume)");
        check(r.idle > 0, "host told when speech became idle");
        check(r.completed == 1, "host told once that the whole answer was spoken");

        // 2. Repeated stationary detections do not cause endless speech.
        r = new Run();
        int spoken = 0;
        for (int second = 0; second < 120; second++) {
            r.now += 1000;
            if (r.queue.say("Chair ahead.", "en", SpeechQueue.Kind.INFO)) spoken++;
            r.drain();
        }
        long minutes = r.now / 60000;
        check(spoken >= 1 && spoken <= r.now / 30000 + 1, "same chair announced " + spoken + " times in " + (r.now / 1000) + " s (cooldown 30 s)");

        // 3. Urgent warning interrupts, and the answer restarts the cut part afterwards.
        r = new Run();
        r.queue.say(longText(10), "en", SpeechQueue.Kind.ANSWER);
        r.drainParts(2);
        r.settle();
        String cut = r.engine.playing == null ? null : r.text.get(r.engine.playing);
        boolean urgentOk = r.queue.say("Person ahead.", "en", SpeechQueue.Kind.URGENT);
        r.settle();
        check(urgentOk && "Person ahead.".equals(r.text.get(r.engine.playing)), "urgent warning is spoken immediately, ahead of the answer");
        r.drain();
        List<String> order = r.engine.spoken;
        int urgentAt = order.indexOf("Person ahead.");
        String spokenText = String.join(" ", order);
        check(urgentAt >= 0, "urgent warning completed");
        check(cut != null && order.subList(urgentAt + 1, order.size()).contains(cut), "interrupted part is restarted after the warning");
        check(spokenText.contains("Sentence 10 "), "answer completes after the interruption");
        check(!r.queue.answerInProgress() && !r.queue.busy(), "idle after the resumed answer");
        check(r.completed == 1, "completion reported once, only after the resumed answer finished");

        // 4. An answer that arrives during an urgent warning waits for it.
        r = new Run();
        r.queue.say("Car ahead.", "en", SpeechQueue.Kind.URGENT); r.settle();
        r.queue.say("I cannot determine whether the path is clear.", "en", SpeechQueue.Kind.ANSWER);
        r.settle();
        check("Car ahead.".equals(r.text.get(r.engine.playing)), "answer does not cut the warning that is playing");
        r.drain();
        check(r.engine.spoken.equals(Arrays.asList("Car ahead.", "I cannot determine whether the path is clear.")), "answer spoken right after the warning");

        // 5. French and Arabic answers are delivered completely, in their own language.
        String fr = "Je vois une chaise devant vous, à environ deux mètres. Je ne peux pas déterminer si le passage est sûr. Utilisez votre canne ou une autre aide à la mobilité. " + longText(3);
        String ar = "أرى كرسياً أمامك على مسافة مترين تقريباً. لا أستطيع تحديد ما إذا كان الطريق آمناً. استخدم عصاك أو وسيلة مساعدة أخرى للتنقل؟ هل تريد أن أعيد الوصف؟ " + longText(3);
        for (String[] item : new String[][]{{"fr", fr}, {"ar", ar}}) {
            r = new Run();
            r.queue.say(item[1], item[0], SpeechQueue.Kind.ANSWER);
            check(r.engine.language.equals(item[0]), item[0] + ": engine language set before speaking");
            r.drain();
            String joined = String.join(" ", r.engine.spoken).replaceAll("\\s+", " ");
            check(joined.equals(item[1].replaceAll("\\s+", " ").trim()), item[0] + ": full answer spoken verbatim, in order");
        }

        // 6. Splitting never breaks decimals or produces oversized parts.
        List<String> parts = SpeechQueue.split("The chair is 2.5 meters away. " + "word ".repeat(120) + "end.", 220);
        check(parts.get(0).startsWith("The chair is 2.5 meters away."), "decimal 2.5 is not split");
        check(parts.stream().allMatch(p -> p.length() <= 220), "no part exceeds 220 characters (" + parts.size() + " parts)");

        // 7. Unsupported language is reported, not silently dropped.
        r = new Run();
        r.engine.unsupported.add("ar");
        r.queue.say("مرحبا", "ar", SpeechQueue.Kind.ANSWER);
        check(!r.unspeakable.isEmpty() && !r.queue.busy(), "missing Arabic voice reported to the user");

        // 8. Repeated engine errors give up instead of looping.
        r = new Run();
        r.engine.failNext = 10;
        r.queue.say(longText(20), "en", SpeechQueue.Kind.ANSWER);
        r.drain();
        check(!r.unspeakable.isEmpty() && !r.queue.busy(), "engine errors end the answer and report it");

        // 9. A newer answer replaces an old one; a system message is not delayed by an answer.
        r = new Run();
        r.queue.say(longText(6), "en", SpeechQueue.Kind.ANSWER); r.drainParts(1);
        r.queue.say("Second answer.", "en", SpeechQueue.Kind.ANSWER);
        r.drain();
        check(r.engine.spoken.get(r.engine.spoken.size() - 1).equals("Second answer.") && !r.engine.spoken.contains("Sentence 6 describes the room in front of you in some detail."), "newer answer replaces the old one cleanly");

        // 10. Watchdog frees the microphone if the engine never reports completion.
        r = new Run();
        r.queue.say("Hello there.", "en", SpeechQueue.Kind.ANSWER);
        r.engine.queue.clear(); r.engine.playing = null; // engine died silently
        r.now += 10_000; r.queue.watchdog();
        check(!r.queue.busy(), "watchdog recovers from a silent engine");

        System.out.println(failures == 0 ? "ALL PASSED" : failures + " FAILED");
        System.exit(failures == 0 ? 0 : 1);
    }
}
