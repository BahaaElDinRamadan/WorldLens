package edu.mdip.worldlens;

import edu.mdip.worldlens.TapGestures.Gesture;
import edu.mdip.worldlens.VoiceCommands.Command;

/** JVM checks for the blind-friendly gestures and spoken commands (no Android device needed). */
public final class GestureHarness {
    private static void check(boolean value, String what) { if (!value) throw new AssertionError(what); }
    private static Gesture tap(TapGestures g, long t) { g.down(100, 100, t); return g.up(102, 101, t + 80); }

    public static void main(String[] args) {
        // Taps: two -> double tap after the gap; a single tap does nothing; four -> SOS at once.
        TapGestures g = new TapGestures(200, 40);
        check(tap(g, 0) == null && tap(g, 250) == null, "taps wait");
        check(g.settle(250 + 80 + 100) == null, "not settled before the gap");
        check(g.settle(250 + 80 + TapGestures.TAP_GAP_MS) == Gesture.DOUBLE_TAP, "double tap");
        g = new TapGestures(200, 40);
        tap(g, 0);
        check(g.settle(80 + TapGestures.TAP_GAP_MS) == null, "single tap ignored");
        g = new TapGestures(200, 40);
        tap(g, 0); tap(g, 250); tap(g, 500);
        check(g.settle(580 + TapGestures.TAP_GAP_MS) == Gesture.TRIPLE_TAP, "triple tap");
        g = new TapGestures(200, 40);
        tap(g, 0); tap(g, 250); tap(g, 500);
        check(tap(g, 750) == Gesture.QUAD_TAP, "four taps = SOS immediately");
        check(g.settle(10_000) == null, "nothing left after SOS");
        // Taps too far apart are separate single taps.
        g = new TapGestures(200, 40);
        tap(g, 0); tap(g, 2000);
        check(g.settle(2080 + TapGestures.TAP_GAP_MS) == null, "slow taps are not a double tap");
        // Swipes in four directions, long press, and a wobble that is neither.
        g = new TapGestures(200, 40);
        g.down(100, 100, 0); check(g.up(400, 120, 200) == Gesture.SWIPE_RIGHT, "swipe right");
        g.down(400, 100, 0); check(g.up(100, 90, 200) == Gesture.SWIPE_LEFT, "swipe left");
        g.down(100, 400, 0); check(g.up(110, 100, 200) == Gesture.SWIPE_UP, "swipe up");
        g.down(100, 100, 0); check(g.up(90, 400, 200) == Gesture.SWIPE_DOWN, "swipe down");
        g.down(100, 100, 0); check(g.up(105, 103, 1200) == Gesture.LONG_PRESS, "long press");
        g.down(100, 100, 0); check(g.up(180, 100, 200) == null && !g.waitingForTaps(), "wobble ignored");

        // Spoken commands, naturally worded, three languages.
        check(VoiceCommands.match("Alerts off.") == Command.ALERTS_OFF, "alerts off");
        check(VoiceCommands.match("please turn off the alerts") == Command.ALERTS_OFF, "turn off the alerts");
        check(VoiceCommands.match("Stop the alerts!") == Command.ALERTS_OFF, "stop the alerts");
        check(VoiceCommands.match("Désactive les alertes") == Command.ALERTS_OFF, "fr alerts off");
        check(VoiceCommands.match("أوقف التنبيهات") == Command.ALERTS_OFF, "ar alerts off");
        check(VoiceCommands.match("Turn on the alerts") == Command.ALERTS_ON, "alerts on");
        check(VoiceCommands.match("Active les alertes") == Command.ALERTS_ON, "fr alerts on");
        check(VoiceCommands.match("Stop listening.") == Command.STOP_LISTENING, "stop listening");
        check(VoiceCommands.match("Arrête d’écouter") == Command.STOP_LISTENING, "fr stop listening");
        check(VoiceCommands.match("توقف عن الاستماع") == Command.STOP_LISTENING, "ar stop listening");
        check(VoiceCommands.match("Options") == Command.OPTIONS, "options");
        check(VoiceCommands.match("الخيارات") == Command.OPTIONS, "ar options");
        check(VoiceCommands.match("Stop talking") == Command.STOP_SPEAKING, "stop talking");
        check(VoiceCommands.match("What are the gestures?") == Command.GESTURES, "gestures");
        // Real questions are not mistaken for commands.
        check(VoiceCommands.match("What is in front of me?") == null, "question");
        check(VoiceCommands.match("Can you tell me if the alerts on my phone said anything about the door ahead") == null, "long question");
        check(VoiceCommands.match("Read the text") == null, "reading question");
        check(VoiceCommands.match("Switch to English.") == Command.LANG_EN, "switch to english");
        check(VoiceCommands.match("Parle en français") == Command.LANG_FR, "fr french");
        check(VoiceCommands.match("تكلم بالعربي") == Command.LANG_AR, "ar arabic");
        check(VoiceCommands.match("Automatic language") == Command.LANG_AUTO, "auto language");
        check(VoiceCommands.match("Read it in English") == null, "translation request is a question");
        System.out.println("ok");
    }
}
