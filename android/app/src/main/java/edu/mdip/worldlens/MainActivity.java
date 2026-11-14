package edu.mdip.worldlens;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.util.Log;
import android.os.Handler;
import android.os.Looper;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.speech.*;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.text.InputType;
import android.view.View;
import android.widget.*;
import org.json.JSONObject;
import java.util.*;
import java.util.concurrent.*;

public class MainActivity extends Activity {
    private final ExecutorService capture = Executors.newSingleThreadExecutor();
    private final ExecutorService questions = Executors.newSingleThreadExecutor();
    private final ExecutorService urgentQuestions = Executors.newSingleThreadExecutor();
    private boolean visualPending, urgentPending;
    private int answerSequence;
    private LinearLayout layout, setup, assistantPanel, options, languagePicker;
    private Button optionsToggle, repeat;
    private EditText address, code, question;
    private Spinner language, mode;
    private TextView status, answer;
    private Button start, ask, listen;
    private Api api;
    private final ScheduledExecutorService alerts = Executors.newSingleThreadScheduledExecutor();
    private ScheduledFuture<?> alertTask;
    private CheckBox alertSwitch;
    private long lastAlert;
    private CameraStream stream; // Owned by capture executor.
    private String device;
    private String lastAnswer = "";
    private String lastAnswerLanguage = "en";
    private boolean recognizing, handsFree, utteranceStarted;
    private int voiceErrors;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable nextListen = () -> resumeListening();
    private static final int INK = Color.rgb(18, 44, 52), TEAL = Color.rgb(0, 93, 88);
    private int generation;
    private TextToSpeech speech;
    private boolean speechReady;
    private SpeechRecognizer recognizer;
    private static final String TAG = VoiceCapture.TAG;
    // Microphone -> AudioRecord (VoiceCapture) -> server Whisper (/api/transcribe) -> /api/ask -> TextToSpeech.
    // Android's SpeechRecognizer is only a fallback when the server cannot transcribe.
    private final ExecutorService transcriber = Executors.newSingleThreadExecutor();
    private VoiceCapture voice;
    private boolean serverSpeech = true, micDenied, permissionPending;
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

    public void onCreate(Bundle state) {
        super.onCreate(state);
        device = getPreferences(0).getString("device", "android-" + UUID.randomUUID());
        getPreferences(0).edit().putString("device", device).apply();
        ScrollView scroll = new ScrollView(this);
        layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int pad = Math.round(16 * getResources().getDisplayMetrics().density);
        layout.setPadding(pad, pad, pad, pad);
        scroll.addView(layout);
        setContentView(scroll);
        LinearLayout root = layout;
        root.setFocusableInTouchMode(true);
        setup = section(root);
        layout = setup;
        getWindow().setStatusBarColor(INK);
        root.setBackgroundColor(Color.rgb(242, 247, 245));
        languagePicker = section(setup);
        layout = languagePicker;
        language = choices("Language / Langue / اللغة", "English", "Français", "العربية");
        language.setSelection(getPreferences(0).getInt("language", 0));
        layout = setup;
        heading("Start recording?");
        label("Connect to your laptop to use the camera. You can say “stop recording” at any time while listening.");
        address = field("Laptop server address");
        address.setText(getPreferences(0).getString("server", BuildConfig.DEBUG ? "http://127.0.0.1:8000" : ""));
        code = field("Server access code");
        code.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        start = button("Start recording", v -> startCamera());
        primary(start);
        code.setImeOptions(EditorInfo.IME_ACTION_GO);
        code.setOnEditorActionListener((v,id,event) -> {
            if (id != EditorInfo.IME_ACTION_GO) return false;
            start.performClick(); return true;
        });
        assistantPanel = section(root);
        layout = assistantPanel;
        heading("Camera assistant");
        listen = button("Speak now", v -> toggleListening());
        primary(listen);
        listen.setTextSize(24);
        listen.setMinHeight(dp(80));
        question = field("Your question");
        question.setHint("Ask about your surroundings");
        question.setImeOptions(EditorInfo.IME_ACTION_SEND);
        question.setOnEditorActionListener((v,id,event) -> {
            if (id != EditorInfo.IME_ACTION_SEND && !(event != null && event.getKeyCode() == android.view.KeyEvent.KEYCODE_ENTER && event.getAction() == android.view.KeyEvent.ACTION_DOWN)) return false;
            submitInput(); return true;
        });
        ask = button("Send question", v -> submitInput());
        ask.setTextColor(TEAL);
        answer = label("");
        answer.setTextSize(21);
        LinearLayout actions = new LinearLayout(this);
        assistantPanel.addView(actions);
        layout = actions;
        repeat = button("Repeat answer", v -> speakAnswer());
        repeat.setEnabled(false);
        button("Stop speaking", v -> { if (talk != null) talk.reset(); scheduleListening(); });
        for (int i = 0; i < actions.getChildCount(); i++) {
            actions.getChildAt(i).setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1));
        }
        layout = assistantPanel;
        button("Stop recording", v -> stopRecording());
        optionsToggle = button("Show options", v -> showOptions(options.getVisibility() != View.VISIBLE));
        options = section(assistantPanel);
        layout = options;
        alertSwitch = new CheckBox(this);
        alertSwitch.setText("Speak short camera alerts (English)");
        alertSwitch.setChecked(getPreferences(0).getBoolean("alerts", true));
        layout.addView(alertSwitch);
        alertSwitch.setOnCheckedChangeListener((view, enabled) -> {
            getPreferences(0).edit().putBoolean("alerts", enabled).apply();
            refreshAlerts();
        });
        mode = choices("Look at", "Live camera", "Recent memory", "Search memory");

        listen.setEnabled(false);
        ask.setEnabled(false);
        options.setVisibility(View.GONE);
        assistantPanel.setVisibility(View.GONE);
        layout = root;
        status = label("Camera stopped");
        language.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            public void onNothingSelected(AdapterView<?> parent) {}
            public void onItemSelected(AdapterView<?> parent, View view, int pos, long id) {
                getPreferences(0).edit().putInt("language", pos).apply();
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
                    announceVisibleUntil = android.os.SystemClock.elapsedRealtime() + 10_000;
                    Log.i(TAG, "alert: answer finished; one fresh object cue may follow");
                }
                public void onIdle() { lastSpeechEnd = android.os.SystemClock.elapsedRealtime(); Log.d(TAG, "tts: idle"); scheduleListening(); }
                public void onUnspeakable(String lang, String reason) {
                    Log.e(TAG, "tts: cannot speak (" + lang + "): " + reason);
                    status.setText(local("The answer could not be spoken: ", "La r\u00e9ponse n\u2019a pas pu \u00eatre lue : ", "\u062a\u0639\u0630\u0631 \u0646\u0637\u0642 \u0627\u0644\u062c\u0648\u0627\u0628: ") + reason + ". " + local("Check Android voice settings.", "V\u00e9rifiez les param\u00e8tres vocaux.", "\u062a\u062d\u0642\u0642 \u0645\u0646 \u0625\u0639\u062f\u0627\u062f\u0627\u062a \u0627\u0644\u0635\u0648\u062a."));
                    scheduleListening();
                }
                public void log(String message) { Log.i(TAG, "tts: " + message); }
            }, android.os.SystemClock::elapsedRealtime); if (speechReady && api == null && hasWindowFocus() && !((android.view.accessibility.AccessibilityManager)getSystemService(ACCESSIBILITY_SERVICE)).isTouchExplorationEnabled()) speak(local("Start recording? Enter your access code.", "Commencer ? Saisissez votre code.", "هل تريد بدء التسجيل؟ أدخل رمز الدخول."), lang()); });
    }

    private String local(String en, String fr, String ar) {
        int pos = language == null ? 0 : language.getSelectedItemPosition();
        return pos == 2 ? ar : pos == 1 ? fr : en;
    }
    private void translateControls(View view) {
        if (view instanceof Spinner) return;
        if (view instanceof android.view.ViewGroup) {
            android.view.ViewGroup group = (android.view.ViewGroup)view;
            for (int i = 0; i < group.getChildCount(); i++) translateControls(group.getChildAt(i));
        } else if (view instanceof TextView && view.getTag() instanceof String) {
            TextView control = (TextView)view;
            String key = (String)view.getTag();
            switch (key) {
                case "Start recording?": control.setText(local(key,"Commencer l’enregistrement ?","هل تريد بدء التسجيل؟")); break;
                case "Laptop server address": control.setText(local(key,"Adresse du serveur","عنوان الخادم")); break;
                case "Server access code": control.setText(local(key,"Code d’accès","رمز الدخول")); break;
                case "Camera assistant": control.setText(local(key,"Assistant caméra","مساعد الكاميرا")); break;
                case "Your question": control.setText(local(key,"Votre question","سؤالك")); break;
                case "Look at": control.setText(local(key,"Source des images","مصدر الصور")); break;
                case "Stop recording": control.setText(local(key,"Arrêter l’enregistrement","إيقاف التسجيل")); break;
                case "Stop speaking": control.setText(local(key,"Arrêter la lecture","إيقاف الصوت")); break;
                case "Connect to your laptop to use the camera. You can say “stop recording” at any time while listening.":
                    control.setText(local(key,"Connectez-vous au serveur. Pour arrêter, dites « arrêter ».","اتصل بالخادم. لإنهاء الجلسة قل «أوقف التسجيل».")); break;
            }
        }
    }
    private void applyLanguage() {
        translateControls(layout);
        start.setText(local("Start recording","Démarrer","بدء التسجيل"));
        refreshListenButton();
        ask.setText(local("Send question","Envoyer","إرسال السؤال"));
        repeat.setText(local("Repeat answer","Répéter la réponse","أعد الجواب"));
        question.setHint(local("Ask about your surroundings","Posez votre question","اسأل عن محيطك"));
        alertSwitch.setText(local("Speak camera alerts","Annoncer les alertes","تنبيهات صوتية"));
        mode.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, new String[]{
                local("Live camera","Caméra en direct","الكاميرا المباشرة"),
                local("Recent memory","Mémoire récente","الذاكرة الحديثة"),
                local("Search memory","Rechercher","البحث في الذاكرة")}));
        layout.setLayoutDirection(lang().equals("ar") ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        showOptions(options.getVisibility() == View.VISIBLE);
    }

    private void heading(String title) {
        TextView view = label(title);
        view.setTextSize(32);
        view.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        if (android.os.Build.VERSION.SDK_INT >= 28) view.setAccessibilityHeading(true);
    }
    private void primary(Button button) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(TEAL);
        bg.setCornerRadius(dp(16));
        button.setBackground(new android.graphics.drawable.RippleDrawable(
                android.content.res.ColorStateList.valueOf(0x44ffffff), bg, null));
        button.setTextColor(Color.WHITE);
    }
    private void showOptions(boolean open) {
        options.setVisibility(open ? View.VISIBLE : View.GONE);
        optionsToggle.setText(open ? local("Hide options","Masquer les options","إخفاء الخيارات") : local("Show options","Afficher les options","عرض الخيارات"));
    }
    private void stopRecording() {
        disconnect();
        speak(local("Recording stopped.","Enregistrement arrêté.","توقف التسجيل."), lang());
    }
    private void submitInput() {
        if (api == null || !ask.isEnabled()) return;
        String text = question.getText().toString().trim();
        if (text.isEmpty()) { question.setError("Enter a question"); return; }
        ((InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(question.getWindowToken(), 0);
        if (command(text)) { question.setText(""); return; }
        ask();
    }
    private boolean command(String text) {
        String cmd = text.toLowerCase(Locale.ROOT).replaceAll("[.!?؟]+$", "").trim();
        switch (cmd) {
            case "arrête l’enregistrement": case "arrête l'enregistrement": case "arrêter": case "وقف التسجيل": case "ايقاف التسجيل": case "stop recording": case "stop camera": case "arrête la caméra": case "اوقف التسجيل": case "إيقاف التسجيل": case "أوقف التسجيل":
                stopRecording(); return true;
            case "الخيارات": case "الإعدادات": case "paramètres": case "options": case "settings": case "خيارات":
                showOptions(true);
                speak(local("Say live camera, recent memory, search memory, alerts on or alerts off.", "Dites caméra en direct, mémoire récente, rechercher en mémoire, activer les alertes ou désactiver les alertes.", "قل الكاميرا المباشرة، الذاكرة الحديثة، البحث في الذاكرة، تشغيل التنبيهات أو إيقاف التنبيهات."), lang()); return true;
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
            default: return false;
        }
        speak(local("Done.","Compris.","تم."), lang());
        return true;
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
                ? local("Stop listening","Arrêter l’écoute","إيقاف الاستماع")
                : local("Speak now","Parler","تحدث الآن"));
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
    private LinearLayout section(LinearLayout parent) {
        LinearLayout section = new LinearLayout(this);
        section.setOrientation(LinearLayout.VERTICAL);
        parent.addView(section);
        return section;
    }
    private TextView label(String text) {
        TextView view = new TextView(this);
        view.setTag(text);
        view.setText(text);
        view.setTextColor(INK);
        view.setTextSize(17);
        view.setPadding(0, dp(8), 0, dp(4));
        layout.addView(view);
        return view;
    }
    private EditText field(String title) {
        TextView description = label(title);
        EditText view = new EditText(this);
        view.setSingleLine();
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
        view.setOnClickListener(click);
        layout.addView(view);
        return view;
    }
    private Spinner choices(String title, String... items) {
        TextView description = label(title);
        Spinner view = new Spinner(this);
        view.setId(View.generateViewId());
        description.setLabelFor(view.getId());
        view.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, items));
        layout.addView(view);
        return view;
    }
    private void startCamera() {
        if (code.getText().toString().trim().isEmpty()) { code.setError("Enter the server access code"); code.requestFocus(); return; }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED
                || (!hasMicrophone() && !micDenied)) {
            requestPermissions(new String[]{Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO}, 1);
            return;
        }
        String url = address.getText().toString().trim();
        String token = code.getText().toString().trim();
        int current = ++generation;
        start.setEnabled(false);
        layout.setKeepScreenOn(true);
        status.setText("Connecting camera…");
        capture.execute(() -> {
            try {
                Api session = new Api(url);
                session.request("login", new JSONObject().put("code", token));
                stream = new CameraStream(getApplicationContext(), message -> runOnUiThread(() -> {
                    if (generation == current && !message.startsWith("Camera live")) status.setText(message);
                }));
                stream.start(session, device);
                runOnUiThread(() -> {
                    if (generation != current) return;
                    api = session;
                    status.setText(local("Recording","Enregistrement en cours","التسجيل جارٍ"));
                    setup.removeView(languagePicker);
                    options.addView(languagePicker, 0);
                    setup.setVisibility(View.GONE);
                    assistantPanel.setVisibility(View.VISIBLE);
                    listen.post(() -> {
                        listen.announceForAccessibility(local("Recording. Ask a question or say options.","Enregistrement. Posez une question ou dites options.","بدأ التسجيل. اطرح سؤالاً أو قل خيارات."));
                        listen.performAccessibilityAction(android.view.accessibility.AccessibilityNodeInfo.ACTION_ACCESSIBILITY_FOCUS, null);
                    });
                    refreshAlerts();
                    setHandsFree(true);
                    voiceErrors = 0;
                    micDenied = false;
                    scheduleListening();
                    listen.setEnabled(true);
                    ask.setEnabled(true);
                    getPreferences(0).edit().putString("server", url).apply();
                });
            } catch (Exception ex) {
                closeCamera();
                runOnUiThread(() -> {
                    if (generation != current) return;
                    status.setText("Connection failed: " + ex.getLocalizedMessage());
                    layout.setKeepScreenOn(false);
                    start.setEnabled(true);
                });
            }
        });
    }
    private void closeCamera() {
        if (stream != null) { stream.close(); stream = null; }
    }
    private void disconnect() {
        layout.setKeepScreenOn(false);
        generation++;
        answerSequence++;
        visualPending = urgentPending = false;
        assistantPanel.setVisibility(View.GONE);
        if (languagePicker.getParent() == options) {
            options.removeView(languagePicker);
            setup.addView(languagePicker, 0);
        }
        setup.setVisibility(View.VISIBLE);
        options.setVisibility(View.GONE);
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
        status.setText(local("Recording stopped","Enregistrement arrêté","توقف التسجيل"));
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
                            && (guidance || android.os.SystemClock.elapsedRealtime() - lastSpeechEnd > 6000);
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
        if (text.isEmpty()) { question.setError("Enter or dictate a question"); return; }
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
                    answer.setText(ex.getLocalizedMessage());
                    scheduleListening();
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
            status.setText("Speech unavailable for this language. Check Android voice settings.");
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
        final String hint = lang();
        voice = new VoiceCapture(new VoiceCapture.Listener() {
            public void onListening() {
                runOnUiThread(() -> { if (recognizing) status.setText(local("Listening. Ask your question.", "\u00c0 l\u2019\u00e9coute. Posez votre question.", "\u0623\u0633\u062a\u0645\u0639. \u0627\u0637\u0631\u062d \u0633\u0624\u0627\u0644\u0643.")); });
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
        if (code == 401) { micFailed(local("Session expired. Stop recording and connect again.", "Session expir\u00e9e. Reconnectez-vous.", "\u0627\u0646\u062a\u0647\u062a \u0627\u0644\u062c\u0644\u0633\u0629. \u0623\u0639\u062f \u0627\u0644\u0627\u062a\u0635\u0627\u0644.")); return; }
        if (++voiceErrors >= 3) {
            micFailed(local("Speech recognition keeps failing: " + ex.getLocalizedMessage(), "La reconnaissance \u00e9choue : " + ex.getLocalizedMessage(), "\u0641\u0634\u0644 \u0627\u0644\u062a\u0639\u0631\u0641 \u0627\u0644\u0635\u0648\u062a\u064a: " + ex.getLocalizedMessage()));
            return;
        }
        status.setText(local("Could not recognize speech (" + ex.getLocalizedMessage() + "). Trying again.", "Reconnaissance impossible. Nouvel essai.", "\u062a\u0639\u0630\u0631 \u0627\u0644\u062a\u0639\u0631\u0641 \u0639\u0644\u0649 \u0627\u0644\u0643\u0644\u0627\u0645. \u0623\u062d\u0627\u0648\u0644 \u0645\u062c\u062f\u062f\u0627\u064b."));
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
        String help = message + " " + local("Tap Speak now to try again, or type your question.", "Touchez Parler pour r\u00e9essayer, ou \u00e9crivez votre question.", "\u0627\u0636\u063a\u0637 \u062a\u062d\u062f\u062b \u0627\u0644\u0622\u0646 \u0644\u0644\u0645\u062d\u0627\u0648\u0644\u0629 \u0645\u062c\u062f\u062f\u0627\u064b \u0623\u0648 \u0627\u0643\u062a\u0628 \u0633\u0624\u0627\u0644\u0643.");
        status.setText(help);
        Log.e(TAG, "voice stopped: " + message);
        if (speechReady) speak(help, lang());
    }
    private void startSystemRecognizer() {
        if (api == null || !ask.isEnabled() || recognizing) return;
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Log.e(TAG, "fallback: Android speech recognition unavailable");
            micFailed("Speech recognition is unavailable on this phone and on the server. Type your question.");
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
                        status.setText("No question heard. Try again or type.");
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
                    status.setText(handsFree ? "Listening again shortly (recognizer error " + error + ")" : "Voice paused. Tap Speak now or type.");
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
        boolean camera = false;
        for (int i = 0; i < names.length && i < grants.length; i++) {
            boolean granted = grants[i] == PackageManager.PERMISSION_GRANTED;
            Log.i(TAG, "permission: " + names[i] + " granted=" + granted);
            if (Manifest.permission.CAMERA.equals(names[i])) camera = granted;
            if (Manifest.permission.RECORD_AUDIO.equals(names[i])) micDenied = !granted;
        }
        if (id == 1) {
            if (!camera) { status.setText("Camera permission denied. You can enable it in Android settings."); return; }
            startCamera(); // Continues even if the microphone was refused; typing still works.
            return;
        }
        if (micDenied) { announceMicDenied(); return; }
        if (id == 2) dictate();
    }
    @Override protected void onStop() {
        super.onStop();
        disconnect();
        if (talk != null) talk.reset();
        else if (speechReady) speech.stop();
    }
    @Override protected void onDestroy() {
        if (voice != null) voice.cancel();
        transcriber.shutdownNow();
        if (recognizer != null) recognizer.destroy();
        if (speech != null) speech.shutdown();
        capture.shutdown();
        questions.shutdownNow();
        urgentQuestions.shutdownNow();
        alerts.shutdownNow();
        super.onDestroy();
    }
}
