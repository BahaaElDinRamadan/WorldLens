package edu.mdip.worldlens;

/** Turns raw touches on the gesture area into blind-friendly gestures.
 * Pure Java (no Android types) so tests/android/GestureHarness.java can run it on the JVM.
 *
 * Taps are counted until TAP_GAP_MS passes without another tap; then {@link #settle} reports
 * 2 or 3 taps. A 4th tap is reported at once (SOS should not wait). A single tap does nothing,
 * so brushing the screen never triggers an action.
 */
final class TapGestures {
    enum Gesture { DOUBLE_TAP, TRIPLE_TAP, QUAD_TAP, SWIPE_LEFT, SWIPE_RIGHT, SWIPE_UP, SWIPE_DOWN, LONG_PRESS }

    static final long TAP_GAP_MS = 400, TAP_MAX_MS = 350, LONG_PRESS_MS = 900;
    private final float swipeMin, tapSlop;
    private float downX, downY;
    private long downAt, lastUpAt = -1_000_000;
    private int taps;

    TapGestures(float swipeMinPx, float tapSlopPx) { swipeMin = swipeMinPx; tapSlop = tapSlopPx; }

    void down(float x, float y, long time) { downX = x; downY = y; downAt = time; }

    /** Finger lifted: returns a gesture known right now (swipe, long press, 4th tap), else null. */
    TapGestures.Gesture up(float x, float y, long time) {
        float dx = x - downX, dy = y - downY;
        long held = time - downAt;
        if (Math.abs(dx) >= swipeMin || Math.abs(dy) >= swipeMin) {
            taps = 0;
            if (Math.abs(dx) > Math.abs(dy)) return dx > 0 ? Gesture.SWIPE_RIGHT : Gesture.SWIPE_LEFT;
            return dy > 0 ? Gesture.SWIPE_DOWN : Gesture.SWIPE_UP;
        }
        if (Math.hypot(dx, dy) > tapSlop) { taps = 0; return null; }   // a wobble, neither tap nor swipe
        if (held >= LONG_PRESS_MS) { taps = 0; return Gesture.LONG_PRESS; }
        if (held > TAP_MAX_MS) { taps = 0; return null; }
        taps = time - lastUpAt <= TAP_GAP_MS ? taps + 1 : 1;
        lastUpAt = time;
        if (taps >= 4) { taps = 0; return Gesture.QUAD_TAP; }
        return null;
    }

    /** Call TAP_GAP_MS after the last tap: the finished 2- or 3-tap gesture, else null. */
    TapGestures.Gesture settle(long time) {
        if (taps == 0 || time - lastUpAt < TAP_GAP_MS) return null;
        int count = taps;
        taps = 0;
        return count == 2 ? Gesture.DOUBLE_TAP : count == 3 ? Gesture.TRIPLE_TAP : null;
    }

    boolean waitingForTaps() { return taps > 0; }
}
