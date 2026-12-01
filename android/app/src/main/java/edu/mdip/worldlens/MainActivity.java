package edu.mdip.worldlens;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.net.ConnectivityManager;
import android.net.NetworkCapabilities;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.util.Log;
import android.os.Handler;
import android.os.Looper;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.speech.*;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.text.InputType;
import android.view.View;
import android.widget.*;
import com.google.zxing.integration.android.IntentIntegrator;
import com.google.zxing.integration.android.IntentResult;
import org.json.JSONArray;
import org.json.JSONObject;
import org.webrtc.EglBase;
import org.webrtc.RendererCommon;
import org.webrtc.SurfaceViewRenderer;
import java.util.*;
import java.util.concurrent.*;

/**
 * World Lens phone app.
 * Screens: Pair (scan the dashboard QR code once) -> Ready (big Start button) -> Assistant (talk, answers, SOS).
 * The connection heals itself (see {@link Api#locate} and {@link CameraPreview}); a foreground service keeps
 * everything running with the screen off. Every string is available in English, French and Arabic.
 */
public class MainActivity extends Activity {
    private final ExecutorService capture = Executors.newSingleThreadExecutor();
    private final ExecutorService questions = Executors.newSingleThreadExecutor();
    private final ExecutorService urgentQuestions = Executors.newSingleThreadExecutor();
    private boolean visualPending, urgentPending;
    private int answerSequence;
    private LinearLayout layout, root, pairPanel, readyPanel, assistantPanel, options, manualPair;
    private Button optionsToggle, repeat, sosButton, unpairButton;
    private EditText address, code, question;
    private Spinner language, mode;
    private TextView status, answer, linkChip, pairedAs;
    private Button start, ask, listen;
    private Api api;
    private final ScheduledExecutorService alerts = Executors.newSingleThreadScheduledExecutor();
    private ScheduledFuture<?> alertTask;
    private CheckBox alertSwitch, autoLanguage, showPreview;
    private long lastAlert;
    private volatile String cameraTransport = "disconnected";
    private volatile CameraStream stream; // Created and closed on the capture executor.
    private String device;
    private String lastAnswer = "";
    private String lastAnswerLanguage = "en";
    private boolean recognizing, handsFree, utteranceStarted;
    private int voiceErrors;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable nextListen = () -> resumeListening();
    private int generation;
    private TextToSpeech speech;
    private boolean speechReady;
    private SpeechRecognizer recognizer;
    private static final String TAG = VoiceCapture.TAG;
    // Microphone -> AudioRecord (VoiceCapture) -> server Whisper (/api/transcribe) -> /api/ask -> TextToSpeech.
    // Android's SpeechRecognizer is only a fallback when the server cannot transcribe.
    private final ExecutorService transcriber = Executors.newSingleThreadExecutor();
    private VoiceCapture voice;
    private boolean serverSpeech = true, micDenied, permissionPending, locationAsked, notificationsAsked;
    private volatile boolean userSpeaking;
    private SpeechQueue talk; // All speech goes through here: answers, urgent warnings, object cues.
    private boolean transcribing;
    private boolean announceVisibleNext;   // after an answer, one fresh ordinary cue may follow
    private long announceVisibleUntil;
    // Latency of the current spoken question (elapsedRealtime ms); logged as one line when speech starts.
    private long tEnd, tUpload, tText, tAskSent, tAnswer, tSpoken;
    private int tWhisperMs = -1, tServerMs = -1, tUtteranceMs;
    private String tRoute = "";
    private boolean voiceQuestion;
    private long lastSpeechEnd;

    // Connection, presence and safety
    private LocationTracker location;
    private ServerFinder finder;
    private final ScheduledExecutorService beats = Executors.newSingleThreadScheduledExecutor();
    private ScheduledFuture<?> beatTask;
    private volatile long lastServerOk;
    private Boolean linkOk;            // null = not running
    private long sosArmedUntil;
    private FrameLayout previewBox;
    private SurfaceViewRenderer renderer;
    private Palette c;

    /** Colours for light and dark mode (follows the system setting). */
    private static final class Palette {
        final boolean dark;
        final int bg, surface, ink, muted, accent, onAccent, danger, onDanger, ok, warn, line;
        Palette(boolean dark) {
            this.dark = dark;
            bg = dark ? 0xFF0E1416 : 0xFFF2F7F5;
            surface = dark ? 0xFF1B2427 : 0xFFFFFFFF;
            ink = dark ? 0xFFE7F0EE : 0xFF122C34;
            muted = dark ? 0xFFA9BCB9 : 0xFF4B6066;
            accent = dark ? 0xFF4FD1C5 : 0xFF005D58;
            onAccent = dark ? 0xFF00201E : 0xFFFFFFFF;
            danger = dark ? 0xFFFF8A80 : 0xFFB3261E;
            onDanger = dark ? 0xFF3B0906 : 0xFFFFFFFF;
            ok = dark ? 0xFF7BD88F : 0xFF1E6B3A;
            warn = dark ? 0xFFFFC66D : 0xFF8A5A00;
            line = dark ? 0xFF2C3A3E : 0xFFD5E2DF;
        }
    }

    private SharedPreferences prefs() { return getPreferences(0); }
    private boolean paired() { return !prefs().getString("token", "").isEmpty(); }

    public void onCreate(Bundle state) {
        super.onCreate(state);
        c = new Palette((getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES);
        device = prefs().getString("device", "android-" + UUID.randomUUID());
        prefs().edit().putString("device", device).apply();
        location = new LocationTracker(this);
        finder = new ServerFinder(this);
        getWindow().setStatusBarColor(c.bg);
        getWindow().setNavigationBarColor(c.bg);
        if (!c.dark) getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(c.bg);
        root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(16);
        root.setPadding(pad, pad, pad, pad);
        scroll.addView(root);
        setContentView(scroll);
        root.setFocusableInTouchMode(true);
        layout = root;

        // Header: app name + live connection state.
        LinearLayout header = new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        root.addView(header);
        layout = header;
        TextView title = label("World Lens");
        title.setTextSize(30);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1));
        if (Build.VERSION.SDK_INT >= 28) title.setAccessibilityHeading(true);
        linkChip = new TextView(this);
        linkChip.setTextSize(15);
        linkChip.setPadding(dp(12), dp(6), dp(12), dp(6));
        linkChip.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        linkChip.setVisibility(View.GONE);
        header.addView(linkChip);
        layout = root;
        language = choices("Language / Langue / اللغة", "English", "Français", "العربية");
        language.setSelection(prefs().getInt("language", 0));

        // 1. Pair this phone (only until it has a device token).
        pairPanel = card(root);
        layout = pairPanel;
        heading("Pair this phone");
        muted(label("On the laptop, open the dashboard, go to Users and choose “Pair a phone”. Then scan the code."));
        big(primary(button("Scan pairing code", v -> scan())), 88, 22);
        button("Enter the code by hand", v -> manualPair.setVisibility(manualPair.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE));
        manualPair = section(pairPanel);
        layout = manualPair;
        address = field("Laptop address (optional)");
        address.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        address.setHint("192.168.0.104");
        String savedServer = prefs().getString("server", "");
        // Old builds saved the USB-only default; it does not work over Wi-Fi, so start empty instead.
        address.setText(savedServer.startsWith("http://127.0.0.1") || savedServer.equals("https://") ? "" : savedServer);
        code = field("Pairing code");
        code.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        code.setImeOptions(EditorInfo.IME_ACTION_GO);
        Button pairNow = primary(button("Pair", v -> pairManually()));
        code.setOnEditorActionListener((v, id, event) -> { if (id != EditorInfo.IME_ACTION_GO) return false; pairNow.performClick(); return true; });
        manualPair.setVisibility(View.GONE);

        // 2. Ready: one big Start button.
        readyPanel = card(root);
        layout = readyPanel;
        heading("Ready");
        pairedAs = muted(label(""));
        start = big(primary(button("Start", v -> startCamera())), 120, 30);
        muted(label("The camera and microphone keep working with the screen off. Stop any time from here or the notification."));
        unpairButton = button("Forget this pairing", v -> confirmUnpair());

        // 3. Assistant: talk, answers, SOS.
        assistantPanel = card(root);
        layout = assistantPanel;
        previewBox = new FrameLayout(this);
        previewBox.setVisibility(View.GONE);
        assistantPanel.addView(previewBox, new LinearLayout.LayoutParams(-1, dp(220)));
        // Large touch area for blind users: gestures instead of finding small buttons (see onGesture).
        // The buttons below stay for sighted testing.
        gesturePad = new TextView(this);
        gesturePad.setGravity(Gravity.CENTER);
        gesturePad.setTextSize(18);
        gesturePad.setTextColor(c.ink);
        gesturePad.setPadding(dp(16), dp(16), dp(16), dp(16));
        gesturePad.setBackground(rounded(c.bg, c.line, 18));
        gestures = new TapGestures(dp(80), dp(24));
        gesturePad.setOnTouchListener((v, e) -> onPadTouch(v, e));
        gesturePad.setOnClickListener(v -> onGesture(TapGestures.Gesture.DOUBLE_TAP)); // TalkBack: double-tap = click
        assistantPanel.addView(gesturePad, new LinearLayout.LayoutParams(-1, dp(280)));
        listen = big(primary(button("Tap to talk", v -> toggleListening())), 72, 22);
        answer = label("");
        answer.setTextSize(22);
        answer.setTextColor(c.ink);
        answer.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        answer.setBackground(rounded(c.bg, c.line, 14));
        answer.setPadding(dp(14), dp(12), dp(14), dp(12));
        answer.setVisibility(View.GONE);
        LinearLayout actions = row(assistantPanel);
        layout = actions;
        repeat = button("Repeat answer", v -> speakAnswer());
        repeat.setEnabled(false);
        button("Stop speaking", v -> { if (talk != null) talk.reset(); scheduleListening(); });
        weigh(actions);
        layout = assistantPanel;
        question = field("Your question");
        question.setHint("Ask about your surroundings");
        question.setImeOptions(EditorInfo.IME_ACTION_SEND);
        question.setOnEditorActionListener((v,id,event) -> {
            if (id != EditorInfo.IME_ACTION_SEND && !(event != null && event.getKeyCode() == android.view.KeyEvent.KEYCODE_ENTER && event.getAction() == android.view.KeyEvent.ACTION_DOWN)) return false;
            submitInput(); return true;
        });
        ask = button("Send question", v -> submitInput());
        sosButton = big(danger(button("SOS · tap twice", v -> sos(false))), 72, 22);
        LinearLayout lower = row(assistantPanel);
        layout = lower;
        button("Stop recording", v -> stopRecording());
        optionsToggle = button("Show options", v -> showOptions(options.getVisibility() != View.VISIBLE));
        weigh(lower);
        options = section(assistantPanel);
        layout = options;
        alertSwitch = check("Speak camera alerts", "alerts", true);
        alertSwitch.setOnCheckedChangeListener((view, enabled) -> { prefs().edit().putBoolean("alerts", enabled).apply(); refreshAlerts(); });
        autoLanguage = check("Detect my language automatically", "autoLang", true);
        autoLanguage.setOnCheckedChangeListener((view, enabled) -> prefs().edit().putBoolean("autoLang", enabled).apply());
        showPreview = check("Show the camera on screen", "preview", true);
        showPreview.setOnCheckedChangeListener((view, enabled) -> { prefs().edit().putBoolean("preview", enabled).apply(); refreshPreview(); });
        mode = choices("Look at", "Live camera", "Recent memory", "Search memory");

        listen.setEnabled(false);
        ask.setEnabled(false);
        options.setVisibility(View.GONE);
        assistantPanel.setVisibility(View.GONE);
        layout = root;
        status = muted(label(""));
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        language.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            public void onNothingSelected(AdapterView<?> parent) {}
            public void onItemSelected(AdapterView<?> parent, View view, int pos, long id) {
                prefs().edit().putInt("language", pos).apply();
                applyLanguage();
                refreshAlerts();
            }
        });
        speech = new TextToSpeech(this, result -> { speechReady = result == TextToSpeech.SUCCESS;
            if (speechReady) speech.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                public void onStart(String id) {
                    Log.d(TAG, "tts: start " + id);
                    if (id.startsWith("a")) runOnUiThread(() -> logLatency());
                }
                public void onDone(String id) { runOnUiThread(() -> { if (talk != null) talk.onDone(id); }); }
                public void onError(String id) { runOnUiThread(() -> { if (talk != null) talk.onError(id); }); }
                public void onStop(String id, boolean interrupted) { runOnUiThread(() -> { if (talk != null) talk.onStop(id); }); }
            });
            if (speechReady) talk = new SpeechQueue(new SpeechQueue.Engine() {
                public boolean setLanguage(String code) { return speech.setLanguage(Locale.forLanguageTag(code)) >= 0; }
                public boolean speak(String text, boolean flush, String id) {
                    return speech.speak(text, flush ? TextToSpeech.QUEUE_FLUSH : TextToSpeech.QUEUE_ADD, null, id) == TextToSpeech.SUCCESS;
                }
                public void stop() { speech.stop(); }
                public boolean isSpeaking() { return speech.isSpeaking(); }
            }, new SpeechQueue.Host() {
                public void onAnswerCompleted() {
                    announceVisibleNext = true;
                    announceVisibleUntil = SystemClock.elapsedRealtime() + 10_000;
                    Log.i(TAG, "alert: answer finished; one fresh object cue may follow");
                }
                public void onIdle() { lastSpeechEnd = SystemClock.elapsedRealtime(); Log.d(TAG, "tts: idle"); scheduleListening(); }
                public void onUnspeakable(String lang, String reason) {
                    Log.e(TAG, "tts: cannot speak (" + lang + "): " + reason);
                    status.setText(local("The answer could not be spoken. Check Android voice settings.", "La réponse n’a pas pu être lue. Vérifiez les paramètres vocaux.", "تعذر نطق الجواب. تحقق من إعدادات الصوت."));
                    scheduleListening();
                }
                public void log(String message) { Log.i(TAG, "tts: " + message); }
            }, SystemClock::elapsedRealtime);
            if (speechReady && api == null && hasWindowFocus() && !((android.view.accessibility.AccessibilityManager)getSystemService(ACCESSIBILITY_SERVICE)).isTouchExplorationEnabled())
                speak(paired() ? local("World Lens is ready. Tap Start.", "World Lens est prêt. Touchez Démarrer.", "وورلد لنز جاهز. اضغط ابدأ.")
                        : local("Pair this phone: scan the code shown on the laptop dashboard.", "Associez ce téléphone : scannez le code affiché sur l’ordinateur.", "اربط هذا الهاتف: امسح الرمز الظاهر على الحاسوب."), lang());
        });
        showScreen();
        applyLanguage();
        handleIntent(getIntent());
    }

    private String local(String en, String fr, String ar) {
        int pos = language == null ? 0 : language.getSelectedItemPosition();
        return pos == 2 ? ar : pos == 1 ? fr : en;
    }
    private static final Map<String, String[]> STRINGS = new HashMap<>();
    static {
        String[][] table = {
            {"Pair this phone", "Associer ce téléphone", "ربط هذا الهاتف"},
            {"On the laptop, open the dashboard, go to Users and choose “Pair a phone”. Then scan the code.",
             "Sur l’ordinateur, ouvrez le tableau de bord, Utilisateurs, « Associer un téléphone », puis scannez le code.",
             "على الحاسوب افتح لوحة التحكم، ثم المستخدمون، ثم «ربط هاتف»، ثم امسح الرمز."},
            {"Scan pairing code", "Scanner le code", "مسح رمز الربط"},
            {"Enter the code by hand", "Saisir le code à la main", "إدخال الرمز يدويًا"},
            {"Laptop address (optional)", "Adresse de l’ordinateur (facultatif)", "عنوان الحاسوب (اختياري)"},
            {"Pairing code", "Code d’association", "رمز الربط"},
            {"Pair", "Associer", "ربط"},
            {"Ready", "Prêt", "جاهز"},
            {"Start", "Démarrer", "ابدأ"},
            {"The camera and microphone keep working with the screen off. Stop any time from here or the notification.",
             "La caméra et le micro continuent écran éteint. Arrêtez à tout moment ici ou depuis la notification.",
             "تبقى الكاميرا والميكروفون تعمل والشاشة مطفأة. يمكنك الإيقاف هنا أو من الإشعار."},
            {"Forget this pairing", "Oublier cette association", "إلغاء الربط"},
            {"Repeat answer", "Répéter", "أعد الجواب"},
            {"Stop speaking", "Arrêter la lecture", "إيقاف الصوت"},
            {"Your question", "Votre question", "سؤالك"},
            {"Send question", "Envoyer", "إرسال السؤال"},
            {"SOS · tap twice", "SOS · touchez deux fois", "نجدة · اضغط مرتين"},
            {"Stop recording", "Arrêter", "إيقاف"},
            {"Speak camera alerts", "Annoncer les alertes", "تنبيهات صوتية"},
            {"Detect my language automatically", "Détecter ma langue automatiquement", "اكتشاف لغتي تلقائيًا"},
            {"Show the camera on screen", "Afficher la caméra à l’écran", "عرض الكاميرا على الشاشة"},
            {"Look at", "Source des images", "مصدر الصور"},
        };
        for (String[] row : table) STRINGS.put(row[0], row);
    }
    private void translateControls(View view) {
        if (view instanceof Spinner) return;
        if (view instanceof android.view.ViewGroup) {
            android.view.ViewGroup group = (android.view.ViewGroup)view;
            for (int i = 0; i < group.getChildCount(); i++) translateControls(group.getChildAt(i));
        } else if (view instanceof TextView && view.getTag() instanceof String) {
            String[] row = STRINGS.get((String) view.getTag());
            if (row != null) ((TextView) view).setText(local(row[0], row[1], row[2]));
        }
    }
    private void applyLanguage() {
        translateControls(root);
        refreshListenButton();
        refreshGesturePad();
        question.setHint(local("Ask about your surroundings","Posez votre question","اسأل عن محيطك"));
        code.setHint("ABCD-2345");
        int selected = mode.getSelectedItemPosition();
        mode.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, new String[]{
                local("Live camera","Caméra en direct","الكاميرا المباشرة"),
                local("Recent memory","Mémoire récente","الذاكرة الحديثة"),
                local("Search memory","Rechercher","البحث في الذاكرة")}));
        mode.setSelection(Math.max(0, selected));
        root.setLayoutDirection(lang().equals("ar") ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        showOptions(options.getVisibility() == View.VISIBLE);
        showPairedAs();
        if (linkOk != null) paintLink(linkOk);
        if (status.getText().length() == 0) status.setText(paired() ? "" : local("Not paired yet.", "Pas encore associé.", "لم يتم الربط بعد."));
    }

    private void heading(String title) {
        TextView view = label(title);
        view.setTextSize(26);
        view.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        if (Build.VERSION.SDK_INT >= 28) view.setAccessibilityHeading(true);
    }
    private void showOptions(boolean open) {
        options.setVisibility(open ? View.VISIBLE : View.GONE);
        optionsToggle.setText(open ? local("Hide options","Masquer les options","إخفاء الخيارات") : local("Options","Options","الخيارات"));
    }
    private void stopRecording() {
        disconnect();
        speak(local("Recording stopped.","Enregistrement arrêté.","توقف التسجيل."), lang());
    }
    private void submitInput() {
        if (api == null || !ask.isEnabled()) return;
        String text = question.getText().toString().trim();
        if (text.isEmpty()) { question.setError(local("Enter a question", "Saisissez une question", "اكتب سؤالاً")); return; }
        ((InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(question.getWindowToken(), 0);
        if (command(text)) { question.setText(""); return; }
        ask();
    }
    private boolean command(String text) {
        VoiceCommands.Command spoken = VoiceCommands.match(text);
        if (spoken != null) {
            Log.i(TAG, "command: " + spoken);
            switch (spoken) {
                case OPTIONS: speakOptions(); return true;
                case ALERTS_OFF: setAlerts(false); return true;
                case ALERTS_ON: setAlerts(true); return true;
                case STOP_LISTENING: pauseListening(); return true;
                case STOP_SPEAKING: if (talk != null) talk.reset(); scheduleListening(); return true;
                case GESTURES: speak(gestureHelp(), lang()); return true;
                case LANG_EN: lockLanguage(0); return true;
                case LANG_FR: lockLanguage(1); return true;
                case LANG_AR: lockLanguage(2); return true;
                case LANG_AUTO:
                    autoLanguage.setChecked(true);
                    speak(local("Automatic language on.", "Langue automatique activée.", "تم تفعيل اللغة التلقائية."), lang());
                    return true;
            }
        }
        String cmd = text.toLowerCase(Locale.ROOT).replaceAll("[.!?؟]+$", "").trim();
        switch (cmd) {
            case "arrête l’enregistrement": case "arrête l'enregistrement": case "arrêter": case "وقف التسجيل": case "ايقاف التسجيل": case "stop recording": case "stop camera": case "arrête la caméra": case "اوقف التسجيل": case "إيقاف التسجيل": case "أوقف التسجيل":
                stopRecording(); return true;
            case "fermer les options": case "إغلاق الخيارات": case "close options": showOptions(false); break;
            case "english": case "anglais": case "الإنجليزية": language.setSelection(0); break;
            case "french": case "français": case "الفرنسية": language.setSelection(1); break;
            case "arabic": case "arabe": case "العربية": language.setSelection(2); break;
            case "caméra en direct": case "الكاميرا المباشرة": case "live camera": mode.setSelection(0); break;
            case "mémoire récente": case "الذاكرة الحديثة": case "recent memory": mode.setSelection(1); break;
            case "rechercher en mémoire": case "البحث في الذاكرة": case "search memory": mode.setSelection(2); break;
            case "activer les alertes": case "تشغيل التنبيهات": case "alerts on": alertSwitch.setChecked(true); break;
            case "désactiver les alertes": case "إيقاف التنبيهات": case "alerts off": alertSwitch.setChecked(false); break;
            case "répète la réponse": case "أعد الجواب": case "repeat answer": speakAnswer(); return true;
            case "sos": case "help me": case "call for help": case "au secours": case "à l'aide": case "à l’aide": case "النجدة": case "ساعدني": case "نجدة":
                sos(true); return true;
            case "cancel sos": case "annuler sos": case "annule le sos": case "الغاء النجدة": case "إلغاء النجدة":
                cancelSos(); return true;
            default: return false;
        }
        speak(local("Done.","Compris.","تم."), lang());
        return true;
    }
    /** A spoken "switch to English/French/Arabic": that language is used for every question until changed. */
    private void lockLanguage(int position) {
        autoLanguage.setChecked(false);
        language.setSelection(position);
        speak(local("English. I will keep listening in English.", "Français. Je continue d’écouter en français.",
                "العربية. سأستمر بالاستماع بالعربية."), lang());
    }
    // ---------- Blind-friendly controls: gestures on the large pad, natural voice commands ----------
    private TextView gesturePad;
    private TapGestures gestures;
    private final Runnable settleTaps = () -> {
        TapGestures.Gesture done = gestures.settle(SystemClock.uptimeMillis());
        if (done != null) onGesture(done);
    };
    private boolean onPadTouch(View pad, android.view.MotionEvent e) {
        switch (e.getActionMasked()) {
            case android.view.MotionEvent.ACTION_DOWN:
                // The screen is in a ScrollView, which would take vertical swipes as page scrolls
                // (cancelling them here). Keep the whole touch on the pad.
                pad.getParent().requestDisallowInterceptTouchEvent(true);
                handler.removeCallbacks(settleTaps);
                gestures.down(e.getX(), e.getY(), e.getEventTime());
                return true;
            case android.view.MotionEvent.ACTION_UP:
                TapGestures.Gesture now = gestures.up(e.getX(), e.getY(), e.getEventTime());
                if (now != null) onGesture(now);
                else if (gestures.waitingForTaps()) handler.postDelayed(settleTaps, TapGestures.TAP_GAP_MS + 30);
                return true;
            default:
                return true;
        }
    }
    private void onGesture(TapGestures.Gesture gesture) {
        if (api == null) return;
        Log.i(TAG, "gesture: " + gesture);
        buzz(TICK);
        switch (gesture) {
            case DOUBLE_TAP:                       // listen now (also resumes after "stop listening")
                if (talk != null) talk.reset();
                cancelListening();
                if (!handsFree) toggleListening(); else dictate();
                break;
            case TRIPLE_TAP: speakAnswer(); break;
            case QUAD_TAP: sos(true); break;       // deliberate: four taps in a row
            case SWIPE_RIGHT: speakOptions(); break;
            case SWIPE_LEFT: if (talk != null) talk.reset(); scheduleListening(); break;
            case SWIPE_UP: setAlerts(!alertSwitch.isChecked()); break;
            case SWIPE_DOWN: pauseListening(); break;
            case LONG_PRESS: speak(gestureHelp(), lang()); break;
        }
    }
    private String gestureHelp() {
        return local("Double-tap: listen. Three taps: repeat the answer. Four taps: SOS. Swipe right: options. Swipe left: stop speaking. Swipe up: alerts on or off. Swipe down: stop listening. Hold: hear this again.",
                "Deux touches : écouter. Trois touches : répéter. Quatre touches : SOS. Glisser à droite : options. Glisser à gauche : arrêter la lecture. Glisser vers le haut : alertes. Glisser vers le bas : arrêter l’écoute. Appui long : réentendre ceci.",
                "نقرتان: الاستماع. ثلاث نقرات: إعادة الجواب. أربع نقرات: نجدة. اسحب يمينًا: الخيارات. اسحب يسارًا: إيقاف الكلام. اسحب للأعلى: التنبيهات. اسحب للأسفل: إيقاف الاستماع. ضغطة طويلة: سماع هذا مجددًا.");
    }
    private void refreshGesturePad() {
        if (gesturePad == null) return;
        gesturePad.setText(local("Double-tap to talk\n\n4 taps: SOS · Swipe right: options\nSwipe up: alerts · Swipe down: stop listening\nHold for all gestures",
                "Touchez deux fois pour parler\n\n4 touches : SOS · Glisser à droite : options\nHaut : alertes · Bas : arrêter l’écoute\nAppui long : tous les gestes",
                "انقر مرتين للتحدث\n\n4 نقرات: نجدة · اسحب يمينًا: الخيارات\nللأعلى: التنبيهات · للأسفل: إيقاف الاستماع\nاضغط مطولًا لكل الإيماءات"));
        gesturePad.setContentDescription(local("Gesture area. ", "Zone de gestes. ", "منطقة الإيماءات. ") + gestureHelp());
    }
    /** Spoken options menu: current state of each setting and how to change it. */
    private void speakOptions() {
        showOptions(true);
        boolean alertsOn = alertSwitch.isChecked();
        String text = local("Options. Alerts are " + (alertsOn ? "on; say alerts off" : "off; say alerts on") + ", or swipe up. "
                        + (handsFree ? "Listening is on; say stop listening, or swipe down. " : "Listening is paused; double-tap the screen to listen. ")
                        + "Say gestures to hear all gestures.",
                "Options. Alertes " + (alertsOn ? "activées ; dites désactiver les alertes" : "désactivées ; dites activer les alertes") + ", ou glissez vers le haut. "
                        + (handsFree ? "Écoute active ; dites arrête d’écouter, ou glissez vers le bas. " : "Écoute en pause ; touchez deux fois l’écran pour écouter. ")
                        + "Dites gestes pour entendre tous les gestes.",
                "الخيارات. التنبيهات " + (alertsOn ? "مفعلة؛ قل إيقاف التنبيهات" : "متوقفة؛ قل تشغيل التنبيهات") + " أو اسحب للأعلى. "
                        + (handsFree ? "الاستماع مفعل؛ قل توقف عن الاستماع أو اسحب للأسفل. " : "الاستماع متوقف؛ انقر مرتين على الشاشة للاستماع. ")
                        + "قل الإيماءات لسماع كل الإيماءات.");
        speak(text, lang());
    }
    private void setAlerts(boolean on) {
        alertSwitch.setChecked(on);   // its listener saves the choice and restarts/stops alert polling
        speak(on ? local("Alerts on.", "Alertes activées.", "تم تشغيل التنبيهات.")
                 : local("Alerts off. Swipe up or say alerts on to turn them back on.", "Alertes désactivées. Glissez vers le haut ou dites activer les alertes pour les remettre.", "تم إيقاف التنبيهات. اسحب للأعلى أو قل تشغيل التنبيهات لإعادتها."), lang());
    }
    /** Stop the microphone until the user double-taps the screen (or presses Tap to talk). */
    private void pauseListening() {
        Log.i(TAG, "listening: paused by voice or gesture");
        setHandsFree(false);
        cancelListening();
        String text = local("Listening stopped. Double-tap the screen to listen again.",
                "Écoute arrêtée. Touchez deux fois l’écran pour écouter à nouveau.",
                "توقف الاستماع. انقر مرتين على الشاشة للاستماع مجددًا.");
        status.setText(text);
        speak(text, lang());
    }

    private void scheduleListening() {
        handler.removeCallbacks(nextListen);
        if (handsFree && api != null) handler.postDelayed(nextListen, 650);
    }
    private void resumeListening() {
        if (!handsFree || api == null || recognizing) return;
        if (talk != null) talk.watchdog();
        if (!ask.isEnabled() || (talk != null && talk.busy())) { scheduleListening(); return; }
        dictate();
    }
    private void setHandsFree(boolean on) {
        handsFree = on;
        refreshListenButton();
    }
    private void refreshListenButton() {
        if (listen == null) return;
        listen.setText(handsFree
                ? local("Listening · tap to pause","À l’écoute · touchez pour pause","أستمع · اضغط للإيقاف")
                : local("Tap to talk","Touchez pour parler","اضغط للتحدث"));
    }
    /** Single visible and accessible control: pause or resume continuous listening. */
    private void toggleListening() {
        if (api == null) return;
        if (handsFree) {
            Log.i(TAG, "listening: stopped by user");
            setHandsFree(false);
            cancelListening();
            status.setText(local("Listening stopped. Tap Speak now to resume.","Écoute arrêtée. Touchez Parler pour reprendre.","توقف الاستماع. اضغط تحدث الآن للمتابعة."));
            speak(local("Listening stopped.","Écoute arrêtée.","توقف الاستماع."), lang());
        } else {
            Log.i(TAG, "listening: started by user");
            voiceErrors = 0;
            micDenied = false;
            micDeniedAnnounced = false;
            setHandsFree(true);
            dictate();
        }
    }
    private void cancelListening() {
        handler.removeCallbacks(nextListen);
        recognizing = false;
        utteranceStarted = false;
        userSpeaking = false;
        if (voice != null) { voice.cancel(); voice = null; }
        if (recognizer != null) {
            recognizer.cancel();
            recognizer.destroy();
            recognizer = null;
        }
    }

    private int dp(int size) {
        return Math.round(size * getResources().getDisplayMetrics().density);
    }

    // ---------- Building blocks (programmatic UI, themed by Palette) ----------
    private GradientDrawable rounded(int fill, int stroke, int radiusDp) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(fill);
        bg.setCornerRadius(dp(radiusDp));
        if (stroke != 0) bg.setStroke(dp(1), stroke);
        return bg;
    }
    private LinearLayout section(LinearLayout parent) {
        LinearLayout section = new LinearLayout(this);
        section.setOrientation(LinearLayout.VERTICAL);
        parent.addView(section);
        return section;
    }
    private LinearLayout card(LinearLayout parent) {
        LinearLayout card = section(parent);
        card.setBackground(rounded(c.surface, c.line, 20));
        card.setPadding(dp(16), dp(12), dp(16), dp(16));
        LinearLayout.LayoutParams lp = (LinearLayout.LayoutParams) card.getLayoutParams();
        lp.topMargin = dp(12);
        card.setLayoutParams(lp);
        return card;
    }
    private LinearLayout row(LinearLayout parent) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        parent.addView(row);
        return row;
    }
    private void weigh(LinearLayout row) {
        for (int i = 0; i < row.getChildCount(); i++) {
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, -2, 1);
            lp.setMargins(i == 0 ? 0 : dp(4), dp(6), i == row.getChildCount() - 1 ? 0 : dp(4), 0);
            row.getChildAt(i).setLayoutParams(lp);
        }
    }
    private TextView label(String text) {
        TextView view = new TextView(this);
        view.setTag(text);
        view.setText(text);
        view.setTextColor(c.ink);
        view.setTextSize(17);
        view.setPadding(0, dp(8), 0, dp(4));
        layout.addView(view);
        return view;
    }
    private TextView muted(TextView view) { view.setTextColor(c.muted); view.setTextSize(15); return view; }
    private EditText field(String title) {
        TextView description = label(title);
        EditText view = new EditText(this);
        view.setSingleLine();
        view.setTextColor(c.ink);
        view.setHintTextColor(c.muted);
        view.setTextSize(18);
        view.setId(View.generateViewId());
        description.setLabelFor(view.getId());
        layout.addView(view);
        return view;
    }
    private Button button(String text, View.OnClickListener click) {
        Button view = new Button(this);
        view.setTag(text);
        view.setText(text);
        view.setMinHeight(dp(56));
        view.setAllCaps(false);
        view.setTextSize(18);
        view.setTextColor(c.accent);
        view.setBackground(new android.graphics.drawable.RippleDrawable(
                android.content.res.ColorStateList.valueOf(c.line), rounded(c.surface, c.line, 14), null));
        view.setOnClickListener(click);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = dp(8);
        layout.addView(view, lp);
        return view;
    }
    private Button primary(Button button) {
        button.setBackground(new android.graphics.drawable.RippleDrawable(
                android.content.res.ColorStateList.valueOf(0x44ffffff), rounded(c.accent, 0, 18), null));
        button.setTextColor(c.onAccent);
        button.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        return button;
    }
    private Button danger(Button button) {
        button.setBackground(new android.graphics.drawable.RippleDrawable(
                android.content.res.ColorStateList.valueOf(0x44ffffff), rounded(c.danger, 0, 18), null));
        button.setTextColor(c.onDanger);
        button.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        return button;
    }
    private Button big(Button button, int heightDp, int textSp) {
        button.setMinHeight(dp(heightDp));
        button.setTextSize(textSp);
        return button;
    }
    private CheckBox check(String text, String key, boolean fallback) {
        CheckBox box = new CheckBox(this);
        box.setTag(text);
        box.setText(text);
        box.setTextColor(c.ink);
        box.setTextSize(17);
        box.setMinHeight(dp(48));
        box.setChecked(prefs().getBoolean(key, fallback));
        layout.addView(box);
        return box;
    }
    private Spinner choices(String title, String... items) {
        TextView description = label(title);
        description.setTextColor(c.muted);
        description.setTextSize(15);
        Spinner view = new Spinner(this);
        view.setId(View.generateViewId());
        description.setLabelFor(view.getId());
        view.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, items));
        view.setMinimumHeight(dp(48));
        layout.addView(view);
        return view;
    }

    // ---------- Feedback: vibration, connection chip, friendly errors ----------
    private static final long[] TICK = {0, 30}, DOUBLE = {0, 40, 90, 40}, LONG = {0, 350}, SOS_PATTERN = {0, 200, 120, 200, 120, 200};
    private void buzz(long[] pattern) {
        try {
            Vibrator vibrator = getSystemService(Vibrator.class);
            if (vibrator != null && vibrator.hasVibrator()) vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1));
        } catch (RuntimeException ignored) {}
    }
    private void paintLink(boolean ok) {
        linkChip.setVisibility(View.VISIBLE);
        linkChip.setText(ok ? local("● Connected", "● Connecté", "● متصل")
                : local("○ Reconnecting…", "○ Reconnexion…", "○ جارٍ إعادة الاتصال…"));
        if (stream != null) linkChip.setText(linkChip.getText() + " | Video: " + cameraTransport);
        linkChip.setTextColor(ok ? c.ok : c.warn);
        linkChip.setBackground(rounded(c.surface, ok ? c.ok : c.warn, 20));
    }
    /** Shows the connection state; speaks only when it really changes (lost for > 8 s, or back). */
    private void setLink(boolean ok) {
        Boolean before = linkOk;
        linkOk = ok;
        paintLink(ok);
        if (before == null || before == ok || api == null) return;
        buzz(ok ? DOUBLE : LONG);
        speak(ok ? local("Connected again.", "Connexion rétablie.", "عاد الاتصال.")
                 : local("Connection lost. Reconnecting.", "Connexion perdue. Reconnexion.", "انقطع الاتصال. جارٍ إعادة الاتصال."), lang());
    }
    private void linkProblem() {
        if (api != null && SystemClock.elapsedRealtime() - lastServerOk > 8000) setLink(false);
    }
    private static boolean certificateProblem(Throwable error) {
        for (Throwable t = error; t != null; t = t.getCause())
            if (t instanceof javax.net.ssl.SSLException || t instanceof java.security.cert.CertificateException) return true;
        return false;
    }
    /** Plain-language error for the screen and for speech (no stack traces or HTTP jargon). */
    private String friendly(Exception ex) {
        if (ex instanceof Api.HttpException) {
            int code = ((Api.HttpException) ex).code;
            if (code == 401) return local("This phone is not paired any more. Pair it again from the dashboard.", "Ce téléphone n’est plus associé. Associez-le de nouveau depuis le tableau de bord.", "لم يعد هذا الهاتف مرتبطًا. اربطه من جديد من لوحة التحكم.");
            if (code == 429) return local("Too many attempts. Wait a minute and try again.", "Trop d’essais. Attendez une minute.", "محاولات كثيرة. انتظر دقيقة.");
            if (code == 503) return local("The server is still starting. Try again in a moment.", "Le serveur démarre encore. Réessayez dans un instant.", "الخادم ما زال يبدأ. حاول بعد لحظات.");
            return local("The server could not answer that. Try again.", "Le serveur n’a pas pu répondre. Réessayez.", "تعذر على الخادم الرد. حاول مجددًا.");
        }
        if (certificateProblem(ex)) return local("The laptop's security certificate changed. Pair this phone again.", "Le certificat de sécurité a changé. Associez de nouveau ce téléphone.", "تغيّرت شهادة الأمان. اربط الهاتف من جديد.");
        if (ex instanceof java.net.SocketTimeoutException) return local("The server is taking too long to answer. Try again.", "Le serveur met trop de temps à répondre. Réessayez.", "الخادم يتأخر في الرد. حاول مجددًا.");
        if (ex instanceof java.io.IOException) return local("Can't reach the laptop. Check that it is on and on the same network, or plug in the USB cable.", "Ordinateur injoignable. Vérifiez qu’il est allumé et sur le même réseau, ou branchez le câble USB.", "تعذر الوصول إلى الحاسوب. تأكد أنه يعمل وعلى الشبكة نفسها، أو صِل كابل USB.");
        return local("Something went wrong. Try again.", "Un problème est survenu. Réessayez.", "حدث خطأ. حاول مجددًا.");
    }

    // ---------- Pairing ----------
    private void showScreen() {
        boolean running = api != null;
        pairPanel.setVisibility(!running && !paired() ? View.VISIBLE : View.GONE);
        readyPanel.setVisibility(!running && paired() ? View.VISIBLE : View.GONE);
        assistantPanel.setVisibility(running ? View.VISIBLE : View.GONE);
        if (!running) { linkChip.setVisibility(View.GONE); linkOk = null; }
        showPairedAs();
    }
    private void showPairedAs() {
        if (pairedAs == null || !paired()) return;
        pairedAs.setText(local("This phone: ", "Ce téléphone : ", "هذا الهاتف: ") + prefs().getString("name", device));
    }
    private void scan() {
        IntentIntegrator scanner = new IntentIntegrator(this);
        scanner.setDesiredBarcodeFormats(IntentIntegrator.QR_CODE);
        scanner.setPrompt(local("Point the camera at the code on the dashboard", "Visez le code affiché sur le tableau de bord", "وجّه الكاميرا إلى الرمز في لوحة التحكم"));
        scanner.setBeepEnabled(true);
        scanner.setOrientationLocked(false);
        scanner.initiateScan();
    }
    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        IntentResult result = IntentIntegrator.parseActivityResult(requestCode, resultCode, data);
        if (result == null) { super.onActivityResult(requestCode, resultCode, data); return; }
        if (result.getContents() == null) { status.setText(local("Scan cancelled.", "Scan annulé.", "تم إلغاء المسح.")); return; }
        try {
            JSONObject payload = new JSONObject(result.getContents());
            if (!"worldlens".equals(payload.optString("app"))) throw new IllegalArgumentException();
            JSONArray list = payload.getJSONArray("urls");
            List<String> urls = new ArrayList<>();
            for (int i = 0; i < list.length(); i++) urls.add(list.getString(i));
            pair(urls, payload.optString("fp", ""), payload.getString("code"));
        } catch (Exception ex) {
            String text = local("This is not a World Lens pairing code.", "Ce n’est pas un code World Lens.", "هذا ليس رمز ربط لـ World Lens.");
            status.setText(text);
            speak(text, lang());
        }
    }
    private void pairManually() {
        String url = address.getText().toString().trim();
        String pairing = code.getText().toString().trim();
        if (pairing.isEmpty()) { code.setError(local("Enter the pairing code", "Saisissez le code", "أدخل رمز الربط")); code.requestFocus(); return; }
        prefs().edit().putString("server", url).apply();
        if (!url.isEmpty()) { pair(Collections.singletonList(completeAddress(url)), "", pairing); return; }
        // No address typed: find the laptop on this Wi-Fi (its announcement includes the certificate to pin).
        status.setText(local("Looking for the laptop on this Wi-Fi…", "Recherche de l’ordinateur sur ce Wi-Fi…", "جارٍ البحث عن الحاسوب على هذه الشبكة…"));
        capture.execute(() -> {
            List<String[]> servers = finder.findAny(5000);
            runOnUiThread(() -> {
                if (servers.isEmpty()) {
                    String text = local("I could not find the laptop on this Wi-Fi. Type the address shown under the QR code on the dashboard.",
                            "Ordinateur introuvable sur ce Wi-Fi. Saisissez l’adresse affichée sous le code QR.",
                            "لم أجد الحاسوب على هذه الشبكة. اكتب العنوان الظاهر تحت رمز QR.");
                    status.setText(text);
                    speak(text, lang());
                    address.requestFocus();
                    return;
                }
                List<String> urls = new ArrayList<>();
                for (String[] server : servers) if (server[1].equalsIgnoreCase(servers.get(0)[1])) urls.add(server[0]);
                pair(urls, servers.get(0)[1], pairing);
            });
        });
    }
    /** "192.168.0.104" -> "https://192.168.0.104:8000"; keeps an explicit scheme and port. */
    private static String completeAddress(String typed) {
        String url = typed.contains("://") ? typed : "https://" + typed;
        try {
            java.net.URI uri = new java.net.URI(url);
            if (uri.getHost() == null) return url;
            return uri.getScheme() + "://" + uri.getHost() + ":" + (uri.getPort() > 0 ? uri.getPort() : 8000);
        } catch (java.net.URISyntaxException e) { return url; }
    }
    private void pair(List<String> urls, String pin, String pairing) {
        status.setText(local("Pairing…", "Association…", "جارٍ الربط…"));
        capture.execute(() -> {
            try {
                Api.Paired done = Api.pair(urls, pin, pairing, device, Build.MODEL);
                runOnUiThread(() -> {
                    prefs().edit().putString("token", done.token).putString("pin", done.pin)
                            .putString("urls", new JSONArray(done.urls).toString()).putString("preferred", done.url)
                            .putString("name", done.name).apply();
                    code.setText("");
                    buzz(DOUBLE);
                    showScreen();
                    String text = local("Paired as ", "Associé sous le nom ", "تم الربط باسم ") + done.name + ". "
                            + local("Tap Start.", "Touchez Démarrer.", "اضغط ابدأ.");
                    status.setText(text);
                    speak(text, lang());
                });
            } catch (Exception ex) {
                Log.w(TAG, "pairing failed", ex);
                runOnUiThread(() -> {
                    boolean wrongCode = ex instanceof Api.HttpException && ((Api.HttpException) ex).code == 401;
                    String text = wrongCode ? local("This pairing code is wrong or expired. Create a new one on the dashboard.", "Code erroné ou expiré. Créez-en un nouveau sur le tableau de bord.", "رمز الربط خاطئ أو منتهي. أنشئ رمزًا جديدًا من لوحة التحكم.") : friendly(ex);
                    status.setText(text);
                    buzz(LONG);
                    speak(text, lang());
                });
            }
        });
    }
    private void confirmUnpair() {
        new android.app.AlertDialog.Builder(this)
                .setMessage(local("Forget this pairing? You will need a new code from the dashboard.", "Oublier cette association ? Il faudra un nouveau code.", "إلغاء الربط؟ ستحتاج إلى رمز جديد."))
                .setPositiveButton(local("Forget", "Oublier", "إلغاء"), (d, w) -> forgetPairing())
                .setNegativeButton(local("Cancel", "Annuler", "تراجع"), null).show();
    }
    private void forgetPairing() {
        prefs().edit().remove("token").remove("pin").remove("urls").remove("preferred").remove("name").apply();
        showScreen();
        status.setText(local("Not paired yet.", "Pas encore associé.", "لم يتم الربط بعد."));
    }
    /** The administrator removed this phone (HTTP 401 with a token). */
    private void revoked() {
        if (api != null) disconnect();
        forgetPairing();
        String text = local("This phone was removed by the administrator. Pair it again from the dashboard.", "Ce téléphone a été retiré par l’administrateur. Associez-le de nouveau.", "أزال المسؤول هذا الهاتف. اربطه من جديد من لوحة التحكم.");
        status.setText(text);
        buzz(LONG);
        speak(text, lang());
    }
    private Api buildApi() throws Exception {
        JSONArray list = new JSONArray(prefs().getString("urls", "[]"));
        List<String> urls = new ArrayList<>();
        for (int i = 0; i < list.length(); i++) urls.add(list.getString(i));
        return new Api(urls, prefs().getString("preferred", ""), prefs().getString("token", ""), prefs().getString("pin", ""), finder);
    }

    // ---------- Start / stop ----------
    private void startCamera() {
        if (!paired()) { showScreen(); return; }
        List<String> wanted = new ArrayList<>();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) wanted.add(Manifest.permission.CAMERA);
        if (!hasMicrophone() && !micDenied) wanted.add(Manifest.permission.RECORD_AUDIO);
        // Optional permissions are asked once per launch, so refusing them never blocks the camera.
        if (!locationAsked && !LocationTracker.permitted(this)) {
            wanted.add(Manifest.permission.ACCESS_FINE_LOCATION);
            wanted.add(Manifest.permission.ACCESS_COARSE_LOCATION);
        }
        if (Build.VERSION.SDK_INT >= 33 && !notificationsAsked && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
            wanted.add(Manifest.permission.POST_NOTIFICATIONS);
        if (!wanted.isEmpty()) {
            locationAsked = notificationsAsked = true;
            requestPermissions(wanted.toArray(new String[0]), 1);
            return;
        }
        Api session;
        try { session = buildApi(); }
        catch (Exception ex) { status.setText(friendly(ex)); return; }
        int current = ++generation;
        start.setEnabled(false);
        status.setText(local("Connecting…", "Connexion…", "جارٍ الاتصال…"));
        capture.execute(() -> {
            boolean reachable = session.locate();
            try {
                CameraStream camera = new CameraStream(getApplicationContext(), message -> runOnUiThread(() -> { if (api == session) { cameraTransport = message; if (linkOk != null) paintLink(linkOk); } }));
                stream = camera;
                camera.start(session, device, cameraLink(session), location);
                runOnUiThread(() -> { if (generation == current) running(session, reachable); });
            } catch (Exception ex) {
                Log.e(TAG, "camera start failed", ex);
                closeCamera();
                runOnUiThread(() -> {
                    if (generation != current) return;
                    status.setText(friendly(ex));
                    start.setEnabled(true);
                });
            }
        });
    }
    private CameraPreview.Link cameraLink(Api session) {
        return new CameraPreview.Link() {
            public void connected(int received, int saved) {
                lastServerOk = SystemClock.elapsedRealtime();
                runOnUiThread(() -> { if (api == session) setLink(true); });
            }
            public void reconnecting(String reason) { runOnUiThread(() -> { if (api == session) linkProblem(); }); }
            public void revoked(String reason) { runOnUiThread(() -> { if (api == session) MainActivity.this.revoked(); }); }
        };
    }
    /** Recording started: show the assistant, keep running in the background, start presence updates. */
    private void running(Api session, boolean reachable) {
        api = session;
        prefs().edit().putString("preferred", session.current()).apply();
        location.start(this);
        try { WorldLensService.start(this, LocationTracker.permitted(this)); }
        catch (RuntimeException ex) { Log.w(TAG, "foreground service unavailable", ex); }
        lastServerOk = reachable ? SystemClock.elapsedRealtime() : 0;
        showScreen();
        linkOk = null;
        paintLink(reachable);
        linkOk = reachable;
        status.setText(reachable ? local("Recording", "Enregistrement en cours", "التسجيل جارٍ")
                : local("Recording. Waiting for the laptop…", "Enregistrement. En attente de l’ordinateur…", "التسجيل جارٍ. بانتظار الحاسوب…"));
        buzz(DOUBLE);
        listen.post(() -> {
            listen.announceForAccessibility(local("Recording. Ask a question or say options.","Enregistrement. Posez une question ou dites options.","بدأ التسجيل. اطرح سؤالاً أو قل خيارات."));
        });
        refreshAlerts();
        startHeartbeat(session);
        setHandsFree(true);
        voiceErrors = 0;
        micDenied = false;
        scheduleListening();
        listen.setEnabled(true);
        ask.setEnabled(true);
        refreshPreview();
    }
    private void closeCamera() {
        CameraStream camera = stream;
        stream = null;
        if (camera != null) camera.close();
    }
    private void disconnect() {
        generation++;
        answerSequence++;
        visualPending = urgentPending = false;
        if (beatTask != null) beatTask.cancel(false);
        beatTask = null;
        location.stop();
        WorldLensService.stop(this);
        removePreview();
        showOptions(false);
        api = null;
        refreshAlerts();
        lastAlert = 0;
        setHandsFree(false);
        cancelListening();
        listen.setEnabled(false);
        ask.setEnabled(false);
        capture.execute(this::closeCamera);
        start.setEnabled(true);
        showScreen();
        status.setText(local("Recording stopped","Enregistrement arrêté","توقف التسجيل"));
    }

    // ---------- Presence: battery, network, location; admin messages ----------
    private void startHeartbeat(Api session) {
        if (beatTask != null) beatTask.cancel(false);
        beatTask = beats.scheduleWithFixedDelay(() -> beat(session), 0, 5, TimeUnit.SECONDS);
    }
    private void beat(Api session) {
        if (api != session) return;
        try {
            JSONObject body = location.into(new JSONObject());
            BatteryManager battery = getSystemService(BatteryManager.class);
            if (battery != null) {
                int level = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
                if (level >= 0 && level <= 100) body.put("battery", level);
                body.put("charging", battery.isCharging());
            }
            body.put("network", network());
            JSONObject reply = session.request("devices/" + device + "/heartbeat", body);
            lastServerOk = SystemClock.elapsedRealtime();
            JSONArray messages = reply.optJSONArray("messages");
            runOnUiThread(() -> { if (api != session) return; setLink(true); deliver(messages); });
        } catch (Exception ex) {
            int code = ex instanceof Api.HttpException ? ((Api.HttpException) ex).code : 0;
            if (code == 401) { runOnUiThread(() -> { if (api == session) revoked(); }); return; }
            if (code == 0) session.locate();
            runOnUiThread(() -> { if (api == session) linkProblem(); });
        }
    }
    private String network() {
        try {
            ConnectivityManager manager = getSystemService(ConnectivityManager.class);
            NetworkCapabilities caps = manager.getNetworkCapabilities(manager.getActiveNetwork());
            if (caps == null) return "none";
            if (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)) return "wifi";
            if (caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)) return "mobile";
            if (caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)) return "ethernet";
            if (Build.VERSION.SDK_INT >= 31 && caps.hasTransport(NetworkCapabilities.TRANSPORT_USB)) return "usb";
            return "other";
        } catch (RuntimeException e) { return ""; }
    }
    /** Speaks messages the administrator typed on the dashboard. */
    private void deliver(JSONArray messages) {
        if (messages == null || talk == null) return;
        for (int i = 0; i < messages.length(); i++) {
            JSONObject message = messages.optJSONObject(i);
            if (message == null) continue;
            if ("sos_ack".equals(message.optString("kind"))) {
                buzz(DOUBLE);
                String text = local("Your helper has seen your SOS.", "Votre accompagnant a vu votre SOS.", "رأى مساعدك طلب النجدة.");
                status.setText(text);
                cancelListening();
                talk.say(text, lang(), SpeechQueue.Kind.ANSWER);
                continue;
            }
            String messageLang = message.optString("lang", lang());
            if (!Arrays.asList("en", "fr", "ar").contains(messageLang)) messageLang = lang();
            String prefix = "fr".equals(messageLang) ? "Message de votre accompagnant : " : "ar".equals(messageLang) ? "رسالة من مساعدك: " : "Message from your helper: ";
            String text = prefix + message.optString("text", "");
            buzz(DOUBLE);
            answer.setVisibility(View.VISIBLE);
            answer.setText(text);
            lastAnswer = text;
            lastAnswerLanguage = messageLang;
            repeat.setEnabled(true);
            cancelListening();
            talk.say(text, messageLang, SpeechQueue.Kind.ANSWER);
        }
    }

    // ---------- SOS ----------
    /** Tap twice (within 5 s) so it is never sent by accident; a spoken "help"/"SOS" command is deliberate. */
    private void sos(boolean confirmed) {
        Api session = api;
        if (session == null) return;
        long now = SystemClock.elapsedRealtime();
        if (!confirmed && now > sosArmedUntil) {
            sosArmedUntil = now + 5000;
            buzz(LONG);
            sosButton.setText(local("Tap again to send SOS", "Touchez encore pour envoyer", "اضغط مجددًا للإرسال"));
            speak(local("Tap SOS again to call for help.", "Touchez SOS encore une fois pour appeler à l’aide.", "اضغط زر النجدة مرة أخرى لطلب المساعدة."), lang());
            handler.postDelayed(() -> { if (SystemClock.elapsedRealtime() >= sosArmedUntil) translateControls(sosButton); }, 5100);
            return;
        }
        sosArmedUntil = 0;
        translateControls(sosButton);
        buzz(SOS_PATTERN);
        beats.execute(() -> {
            try {
                session.request("devices/" + device + "/sos", location.into(new JSONObject()));
                runOnUiThread(() -> {
                    String text = local("SOS sent. Your helper has been alerted.", "SOS envoyé. Votre accompagnant est prévenu.", "تم إرسال طلب النجدة. تم تنبيه مساعدك.");
                    status.setText(text);
                    speak(text, lang());
                });
            } catch (Exception ex) {
                runOnUiThread(() -> {
                    String text = local("The SOS could not be sent. ", "Le SOS n’a pas pu être envoyé. ", "تعذر إرسال طلب النجدة. ") + friendly(ex);
                    status.setText(text);
                    buzz(LONG);
                    speak(text, lang());
                });
            }
        });
    }
    private void cancelSos() {
        Api session = api;
        if (session == null) return;
        beats.execute(() -> { try { session.delete("devices/" + device + "/sos"); } catch (Exception ignored) {} });
        speak(local("SOS cancelled.", "SOS annulé.", "تم إلغاء طلب النجدة."), lang());
    }

    // ---------- Optional on-screen camera preview ----------
    private void refreshPreview() {
        boolean want = api != null && showPreview.isChecked() && stream != null;
        if (want && renderer == null) {
            CameraStream camera = stream;
            EglBase.Context context = camera == null ? null : camera.eglContext();
            if (context == null) return;
            renderer = new SurfaceViewRenderer(this);
            renderer.init(context, null);
            renderer.setScalingType(RendererCommon.ScalingType.SCALE_ASPECT_FIT);
            renderer.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
            previewBox.addView(renderer, new FrameLayout.LayoutParams(-1, -1));
            previewBox.setVisibility(View.VISIBLE);
            camera.attach(renderer);
        } else if (!want) {
            removePreview();
        }
    }
    private void removePreview() {
        if (renderer == null) return;
        CameraStream camera = stream;
        if (camera != null) camera.detach(renderer);
        renderer.release();
        previewBox.removeView(renderer);
        renderer = null;
        previewBox.setVisibility(View.GONE);
    }
    private void refreshAlerts() {
        if (alertTask != null) alertTask.cancel(false);
        Api session = api;
        if (session == null || !alertSwitch.isChecked()) return;
        String alertLang = lang();
        alertTask = alerts.scheduleWithFixedDelay(() -> {
            long started = android.os.SystemClock.elapsedRealtime();
            try {
                JSONObject data = session.request("devices/" + device + "/assistance?lang=" + alertLang, null);
                JSONObject event = data.optJSONObject("event");
                if (!"active".equals(data.optString("state"))) return;
                JSONObject visible = data.optJSONObject("visible");
                if (event == null) {
                    if (visible != null && announceVisibleNext) runOnUiThread(() -> { if (api == session && lang().equals(alertLang)) speakVisibleCue(visible, alertLang); });
                    return;
                }
                long id = event.getLong("id");
                String cue = event.getString("text");
                boolean urgentCue = event.optBoolean("urgent", false);
                String kind = event.optString("kind", urgentCue ? "urgent" : "info");
                runOnUiThread(() -> {
                    if (api != session || !lang().equals(alertLang) || !alertSwitch.isChecked() || id <= lastAlert) return;
                    if (android.os.SystemClock.elapsedRealtime() - started > 2000 || talk == null) return;
                    lastAlert = id;
                    if (urgentCue) {
                        // Genuinely urgent: interrupts everything, even the user's own speech or an answer.
                        Log.w(TAG, "alert: URGENT warning \"" + cue + "\" (userSpeaking=" + userSpeaking + ")");
                        cancelListening();
                        talk.say(cue, alertLang, SpeechQueue.Kind.URGENT);
                        return;
                    }
                    boolean guidance = "guidance".equals(kind);
                    boolean quiet = !transcribing && !visualPending && !urgentPending && !userSpeaking && !utteranceStarted
                            && (guidance || android.os.SystemClock.elapsedRealtime() - lastSpeechEnd > 4000);
                    if (!quiet || (!guidance && !talk.acceptsInfo(cue))) {
                        Log.d(TAG, "alert: object announcement suppressed \"" + cue + "\" (busy, repeated or conversation in progress)");
                        return;
                    }
                    cancelListening();
                    talk.say(cue, alertLang, guidance ? SpeechQueue.Kind.GUIDANCE : SpeechQueue.Kind.INFO);
                });
            } catch (Exception ignored) { /* The next poll retries without a spoken error loop. */ }
        }, 0, 1, TimeUnit.SECONDS);
    }

    private String lang() { return new String[]{"en","fr","ar"}[language.getSelectedItemPosition()]; }
    private boolean urgentQuestion(String text) {
        String value = java.text.Normalizer.normalize(text.toLowerCase(Locale.ROOT), java.text.Normalizer.Form.NFD)
                .replaceAll("\\p{M}+", "");
        return value.matches("(?s).*(how far|how close|distance|closest|nearest|far away|plus proche|combien|safe|walk|cross|obstacle|danger|move|proceed|forward|advance|route|path|sur|secur|avancer|marcher|traverser|deplacer|chemin|itineraire|كم يبعد|كم تبعد|مسافة|المسافة|door|porte|باب|بواب|اقرب|امشي|اعبر|اتحرك|اتقدم|امن|عائق|عوائق|خطر|طريق|مسار|سلامة).*");
    }
    private void ask() {
        String text = question.getText().toString().trim();
        if (text.isEmpty()) { question.setError(local("Enter a question", "Saisissez une question", "اكتب سؤالاً")); return; }
        Api session = api;
        if (session == null || !ask.isEnabled()) return;
        boolean urgent = urgentQuestion(text);
        if ((urgent && urgentPending) || (!urgent && visualPending)) {
            status.setText(local("An answer is pending. Distance and obstacle questions can interrupt visual questions.",
                    "Réponse en cours. Les questions de distance et d’obstacles restent disponibles.",
                    "توجد إجابة قيد المعالجة. يمكنك طرح أسئلة عن المسافة والعوائق أثناء انتظار الإجابة البصرية."));
            scheduleListening();
            return;
        }
        if (urgent) urgentPending = true; else visualPending = true;
        int request = ++answerSequence;
        cancelListening();
        String locale = lang();
        String search = new String[]{"live","recent","search"}[mode.getSelectedItemPosition()];
        answer.setVisibility(View.VISIBLE);
        answer.setText(local("Finding evidence…", "Analyse en cours…", "جارٍ البحث عن أدلة…"));
        scheduleListening();
        final boolean timed = voiceQuestion;
        voiceQuestion = false;
        (urgent ? urgentQuestions : questions).execute(() -> {
            try {
                if (timed) tAskSent = android.os.SystemClock.elapsedRealtime();
                JSONObject response = session.request("ask", new JSONObject().put("device",device)
                        .put("question",text).put("lang",locale).put("mode",search));
                String result = response.getString("text");
                if (timed) {
                    tAnswer = android.os.SystemClock.elapsedRealtime();
                    JSONObject stages = response.optJSONObject("processing_timing");
                    tServerMs = stages == null ? -1 : stages.optInt("total_ms", -1);
                    tRoute = response.optString("route", "?") + "/" + response.optString("engine", "?") + "/build " + response.optString("server_build", "OLD-SERVER");
                }
                runOnUiThread(() -> {
                    if (api != session) return;
                    if (urgent) urgentPending = false; else visualPending = false;
                    if (request != answerSequence) { scheduleListening(); return; }
                    if (question.getText().toString().trim().equals(text)) question.setText("");
                    answer.setText(result);
                    buzz(TICK);
                    repeat.setEnabled(true);
                    lastAnswer = response.optString("spoken_text", result);
                    lastAnswerLanguage = response.optString("speech_lang", locale);
                    speakAnswer();
                    listen.setEnabled(true);
                    ask.setEnabled(true);
                });
            } catch (Exception ex) {
                runOnUiThread(() -> {
                    if (api != session) return;
                    if (urgent) urgentPending = false; else visualPending = false;
                    if (request != answerSequence) { scheduleListening(); return; }
                    if (ex instanceof Api.HttpException && ((Api.HttpException) ex).code == 401) { revoked(); return; }
                    String problem = friendly(ex);
                    answer.setText(problem);
                    buzz(LONG);
                    speak(problem, lang());
                    listen.setEnabled(true);
                    ask.setEnabled(true);
                });
            }
        });
    }
    /** One line per spoken question: where the time went. Read with: adb logcat -s WorldLensVoice */
    private void logLatency() {
        if (tEnd == 0 || tAnswer == 0 || tSpoken != 0) return;
        tSpoken = android.os.SystemClock.elapsedRealtime();
        Log.i(TAG, "latency: utterance=" + tUtteranceMs + "ms | after last word: upload+whisper=" + (tText - tUpload)
                + "ms (server whisper " + tWhisperMs + "ms) | routing->ask sent=" + (tAskSent - tText)
                + "ms | ask=" + (tAnswer - tAskSent) + "ms (server " + tServerMs + "ms) | tts start=" + (tSpoken - tAnswer)
                + "ms | TOTAL last word->speech=" + (tSpoken - tEnd) + "ms | route=" + tRoute);
    }

    /** After an answer: say one ordinary object cue, but only if the server still sees it right now. */
    private void speakVisibleCue(JSONObject visible, String cueLang) {
        long now = android.os.SystemClock.elapsedRealtime();
        if (!announceVisibleNext || now > announceVisibleUntil) { announceVisibleNext = false; return; }
        if (talk == null || talk.busy() || transcribing || visualPending || urgentPending || userSpeaking) return;
        announceVisibleNext = false;
        String cue = visible.optString("text", "");
        if (cue.isEmpty() || !talk.acceptsInfo(cue)) { Log.d(TAG, "alert: after-answer cue suppressed (repeated): " + cue); return; }
        Log.i(TAG, "alert: after-answer cue from a fresh observation: " + cue);
        cancelListening();
        talk.say(cue, cueLang, SpeechQueue.Kind.INFO);
    }

    /** Short system messages (errors, confirmations). Flushes whatever is playing. */
    private void speak(String text, String languageCode) {
        if (text.isEmpty() || talk == null) { scheduleListening(); return; }
        cancelListening();
        if (!talk.say(text, languageCode, SpeechQueue.Kind.SYSTEM)) {
            status.setText(local("Speech is unavailable for this language. Check Android voice settings.", "Voix indisponible pour cette langue. Vérifiez les paramètres vocaux.", "الصوت غير متاح لهذه اللغة. تحقق من إعدادات الصوت."));
        }
        scheduleListening();
    }
    /** The full answer shown on screen, spoken in sentence-sized parts that only urgent warnings can interrupt. */
    private void speakAnswer() {
        if (lastAnswer.isEmpty() || talk == null) { scheduleListening(); return; }
        cancelListening();
        Log.i(TAG, "answer: speaking " + lastAnswer.length() + " chars in " + lastAnswerLanguage);
        talk.say(lastAnswer, lastAnswerLanguage, SpeechQueue.Kind.ANSWER);
        scheduleListening();
    }
    private boolean micDeniedAnnounced;
    private void announceMicDenied() {
        setHandsFree(false);
        String text = local("Microphone permission denied. Voice questions need it. Open Android settings, Apps, World Lens, Permissions, Microphone.",
                "Microphone refusé. Ouvrez Paramètres, Applications, World Lens, Autorisations, Microphone.",
                "تم رفض الميكروفون. افتح الإعدادات ثم التطبيقات ثم World Lens ثم الأذونات ثم الميكروفون.");
        status.setText(text);
        Log.w(TAG, "permission: microphone denied");
        if (api != null && !micDeniedAnnounced) { micDeniedAnnounced = true; speak(text, lang()); }
    }
    private boolean hasMicrophone() {
        return checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
    }
    /** Starts one hands-free listening cycle. Never records while this app is speaking. */
    private void dictate() {
        if (api == null || !ask.isEnabled() || recognizing) return;
        if (!hasMicrophone()) {
            if (micDenied) { announceMicDenied(); return; }
            if (!permissionPending) {
                Log.i(TAG, "permission: requesting RECORD_AUDIO");
                permissionPending = true;
                status.setText(local("Allow the microphone to ask questions by voice.", "Autorisez le microphone pour poser des questions \u00e0 voix haute.", "\u0627\u0633\u0645\u062d \u0628\u0627\u0644\u0645\u064a\u0643\u0631\u0648\u0641\u0648\u0646 \u0644\u0637\u0631\u062d \u0627\u0644\u0623\u0633\u0626\u0644\u0629 \u0628\u0635\u0648\u062a\u0643."));
                requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 2);
            }
            return;
        }
        if (talk != null && talk.busy()) { scheduleListening(); return; }
        if (!serverSpeech) { startSystemRecognizer(); return; }
        if (speechReady) speech.stop();
        setHandsFree(true);
        recognizing = true;
        utteranceStarted = false;
        // Auto: Whisper detects the spoken language; otherwise the chosen language is preferred.
        // Chosen language: used as is. Automatic: the current language is preferred unless Whisper
        // clearly hears another one (live, accented English was guessed as Arabic or French).
        final String hint = autoLanguage.isChecked() ? lang() + "&auto=1" : lang();
        voice = new VoiceCapture(new VoiceCapture.Listener() {
            public void onListening() {
                runOnUiThread(() -> { if (recognizing) buzz(TICK); if (recognizing) status.setText(local("Listening. Ask your question.", "\u00c0 l\u2019\u00e9coute. Posez votre question.", "\u0623\u0633\u062a\u0645\u0639. \u0627\u0637\u0631\u062d \u0633\u0624\u0627\u0644\u0643.")); });
            }
            public void onSpeechStart() { utteranceStarted = true; userSpeaking = true; }
            public void onUtterance(byte[] wav, int milliseconds) {
                runOnUiThread(() -> sendUtterance(wav, milliseconds, hint));
            }
            public void onError(String code, String message) {
                runOnUiThread(() -> micFailed(message));
            }
        });
        voice.start();
    }
    private void sendUtterance(byte[] wav, int milliseconds, String hint) {
        Api session = api;
        tEnd = android.os.SystemClock.elapsedRealtime();
        tUtteranceMs = milliseconds;
        tUpload = tText = tAskSent = tAnswer = tSpoken = 0; tWhisperMs = tServerMs = -1; tRoute = "";
        userSpeaking = false;
        utteranceStarted = false;
        voice = null;
        if (session == null || !handsFree) { recognizing = false; return; }
        status.setText(local("Recognizing your question\u2026", "Reconnaissance de votre question\u2026", "\u062c\u0627\u0631\u064d \u0627\u0644\u062a\u0639\u0631\u0641 \u0639\u0644\u0649 \u0633\u0624\u0627\u0644\u0643\u2026"));
        Log.i(TAG, "transcribe: uploading " + wav.length + " bytes (" + milliseconds + " ms), hint=" + hint);
        long started = android.os.SystemClock.elapsedRealtime();
        transcribing = true;
        tUpload = android.os.SystemClock.elapsedRealtime();
        transcriber.execute(() -> {
            try {
                JSONObject result = session.upload("transcribe?lang=" + hint, "question.wav", "audio/wav", wav);
                runOnUiThread(() -> transcribed(session, result, started));
            } catch (Exception ex) {
                runOnUiThread(() -> transcriptionFailed(session, ex));
            }
        });
    }
    private void transcribed(Api session, JSONObject result, long started) {
        recognizing = false;
        transcribing = false;
        if (api != session) return;
        String text = result.optString("text", "").trim();
        String detected = result.optString("language", lang());
        tText = android.os.SystemClock.elapsedRealtime();
        JSONObject whisper = result.optJSONObject("timing");
        tWhisperMs = whisper == null ? -1 : whisper.optInt("total_ms", -1);
        Log.i(TAG, "transcribe: " + (android.os.SystemClock.elapsedRealtime() - started) + " ms, language=" + detected + ", chars=" + text.length());
        if (!result.optBoolean("supported", true) || text.isEmpty()) {
            // Silence or noise is normal while hands-free; stay quiet and keep listening.
            status.setText(local("I did not catch a question. Listening again.", "Je n\u2019ai pas compris. J\u2019\u00e9coute encore.", "\u0644\u0645 \u0623\u0641\u0647\u0645 \u0633\u0624\u0627\u0644\u0627\u064b. \u0623\u0633\u062a\u0645\u0639 \u0645\u062c\u062f\u062f\u0627\u064b."));
            scheduleListening();
            return;
        }
        voiceErrors = 0;
        int position = "fr".equals(detected) ? 1 : "ar".equals(detected) ? 2 : 0;
        if (language.getSelectedItemPosition() != position) language.setSelection(position);
        question.setText(text);
        status.setText(local("Heard: ", "J\u2019ai entendu : ", "\u0633\u0645\u0639\u062a: ") + text);
        if (command(text)) { question.setText(""); scheduleListening(); return; }
        Log.i(TAG, "ask: submitting recognized question (" + text.length() + " chars) in " + lang());
        voiceQuestion = true;
        ask();
    }
    private void transcriptionFailed(Api session, Exception ex) {
        recognizing = false;
        transcribing = false;
        if (api != session) return;
        int code = ex instanceof Api.HttpException ? ((Api.HttpException) ex).code : 0;
        Log.e(TAG, "transcribe: failed, http=" + code, ex);
        if (code == 503) {
            // The server has no working Whisper: use Android's own recognizer instead of going deaf.
            serverSpeech = false;
            status.setText(local("Server speech recognition is unavailable. Using this phone's recognizer.", "La reconnaissance du serveur est indisponible. J\u2019utilise celle du t\u00e9l\u00e9phone.", "\u0627\u0644\u062a\u0639\u0631\u0641 \u0627\u0644\u0635\u0648\u062a\u064a \u0641\u064a \u0627\u0644\u062e\u0627\u062f\u0645 \u063a\u064a\u0631 \u0645\u062a\u0627\u062d. \u0633\u0623\u0633\u062a\u062e\u062f\u0645 \u062a\u0639\u0631\u0641 \u0627\u0644\u0647\u0627\u062a\u0641."));
            scheduleListening();
            return;
        }
        if (code == 401) { revoked(); return; }
        if (++voiceErrors >= 3) {
            micFailed(friendly(ex));
            return;
        }
        status.setText(local("Could not recognize speech. Trying again.", "Reconnaissance impossible. Nouvel essai.", "\u062a\u0639\u0630\u0631 \u0627\u0644\u062a\u0639\u0631\u0641 \u0639\u0644\u0649 \u0627\u0644\u0643\u0644\u0627\u0645. \u0623\u062d\u0627\u0648\u0644 \u0645\u062c\u062f\u062f\u0627\u064b."));
        scheduleListening();
    }
    /** Stops hands-free listening and tells the user, aloud and on screen, how to continue. */
    private void micFailed(String message) {
        recognizing = false;
        userSpeaking = false;
        utteranceStarted = false;
        voice = null;
        setHandsFree(false);
        handler.removeCallbacks(nextListen);
        String help = message + " " + local("Tap to talk to try again, or type your question.", "Touchez Parler pour r\u00e9essayer, ou \u00e9crivez votre question.", "\u0627\u0636\u063a\u0637 \u062a\u062d\u062f\u062b \u0627\u0644\u0622\u0646 \u0644\u0644\u0645\u062d\u0627\u0648\u0644\u0629 \u0645\u062c\u062f\u062f\u0627\u064b \u0623\u0648 \u0627\u0643\u062a\u0628 \u0633\u0624\u0627\u0644\u0643.");
        status.setText(help);
        Log.e(TAG, "voice stopped: " + message);
        if (speechReady) speak(help, lang());
    }
    private void startSystemRecognizer() {
        if (api == null || !ask.isEnabled() || recognizing) return;
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Log.e(TAG, "fallback: Android speech recognition unavailable");
            micFailed(local("Speech recognition is unavailable. Type your question.", "Reconnaissance vocale indisponible. Écrivez votre question.", "التعرف الصوتي غير متاح. اكتب سؤالك."));
            return;
        }
        if (recognizer == null) {
            recognizer = SpeechRecognizer.createSpeechRecognizer(this);
            final SpeechRecognizer owner = recognizer;
            recognizer.setRecognitionListener(new RecognitionListener() {
                public void onReadyForSpeech(Bundle b) { status.setText(local("Listening","À l’écoute","أستمع")); }
                public void onResults(Bundle b) {
                    if (recognizer != owner || !recognizing || api == null) return;
                    recognizing = false;
                    utteranceStarted = false;
                    voiceErrors = 0;
                    ArrayList<String> words = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    ask.setEnabled(true);
                    listen.setEnabled(true);
                    if (words == null || words.isEmpty() || words.get(0).trim().isEmpty()) {
                        status.setText(local("No question heard. Try again or type.", "Aucune question entendue. Réessayez ou écrivez.", "لم أسمع سؤالاً. حاول مجددًا أو اكتب."));
                        scheduleListening(); return;
                    }
                    if (command(words.get(0))) { scheduleListening(); return; }
                    question.setText(words.get(0));
                    Log.i(TAG, "fallback: recognized " + words.get(0).length() + " chars");
                    status.setText(local("Heard: ", "J\u2019ai entendu : ", "\u0633\u0645\u0639\u062a: ") + words.get(0));
                    ask();
                }
                public void onError(int error) {
                    Log.w(TAG, "fallback: SpeechRecognizer error " + error);
                    if (recognizer != owner || !recognizing || api == null) return;
                    recognizing = false;
                    utteranceStarted = false;
                    if (error != SpeechRecognizer.ERROR_NO_MATCH && error != SpeechRecognizer.ERROR_SPEECH_TIMEOUT && ++voiceErrors >= 3) setHandsFree(false);
                    status.setText(handsFree ? local("Listening again shortly.", "Nouvelle écoute dans un instant.", "سأستمع مجددًا بعد لحظات.") : local("Voice paused. Tap to talk, or type.", "Voix en pause. Touchez pour parler, ou écrivez.", "الصوت متوقف. اضغط للتحدث أو اكتب."));
                    scheduleListening();
                    ask.setEnabled(true);
                    listen.setEnabled(true);
                }
                public void onBeginningOfSpeech() { if (recognizer == owner) utteranceStarted = true; }
                public void onRmsChanged(float rms) {}
                public void onBufferReceived(byte[] data) {}
                public void onEndOfSpeech() {}
                public void onPartialResults(Bundle b) {}
                public void onEvent(int event, Bundle b) {}
            });
        }
        if (speechReady) speech.stop();
        setHandsFree(true);
        recognizing = true;
        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang());
        recognizer.startListening(intent);
        Log.i(TAG, "fallback: SpeechRecognizer listening, lang=" + lang());
    }
    @Override public void onRequestPermissionsResult(int id, String[] names, int[] grants) {
        super.onRequestPermissionsResult(id, names, grants);
        permissionPending = false;
        for (int i = 0; i < names.length && i < grants.length; i++) {
            boolean granted = grants[i] == PackageManager.PERMISSION_GRANTED;
            Log.i(TAG, "permission: " + names[i] + " granted=" + granted);
            if (Manifest.permission.RECORD_AUDIO.equals(names[i])) micDenied = !granted;
        }
        if (id == 1) {
            if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                String text = local("Camera permission is needed. Allow it in Android settings, Apps, World Lens, Permissions.", "La caméra est nécessaire. Autorisez-la dans Paramètres, Applications, World Lens, Autorisations.", "الكاميرا مطلوبة. اسمح بها من الإعدادات، التطبيقات، World Lens، الأذونات.");
                status.setText(text);
                speak(text, lang());
                return;
            }
            startCamera(); // Continues even if the microphone or location was refused; typing still works.
            return;
        }
        if (micDenied) { announceMicDenied(); return; }
        if (id == 2) dictate();
    }
    @Override protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }
    /** "Stop" in the notification. */
    private void handleIntent(Intent intent) {
        if (intent != null && WorldLensService.ACTION_STOP.equals(intent.getAction()) && api != null) stopRecording();
    }
    @Override protected void onStop() {
        super.onStop();
        // While recording, the foreground service keeps camera, microphone and speech running with the
        // screen off or another app open. Only an idle screen stops talking.
        if (api != null) return;
        if (talk != null) talk.reset();
        else if (speechReady) speech.stop();
    }
    @Override protected void onDestroy() {
        if (api != null) disconnect();
        WorldLensService.stop(this);
        if (voice != null) voice.cancel();
        transcriber.shutdownNow();
        if (recognizer != null) recognizer.destroy();
        if (speech != null) speech.shutdown();
        capture.shutdown();
        questions.shutdownNow();
        urgentQuestions.shutdownNow();
        alerts.shutdownNow();
        beats.shutdownNow();
        super.onDestroy();
    }
}
