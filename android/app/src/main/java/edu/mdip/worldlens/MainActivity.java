package edu.mdip.worldlens;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.speech.*;
import android.speech.tts.TextToSpeech;
import android.text.InputType;
import android.view.View;
import android.widget.*;
import org.json.JSONObject;
import java.util.*;
import java.util.concurrent.*;

public class MainActivity extends Activity {
    private final ExecutorService capture = Executors.newSingleThreadExecutor();
    private final ExecutorService questions = Executors.newSingleThreadExecutor();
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
        listen = button("Speak now", v -> { voiceErrors = 0; dictate(); });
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
        repeat = button("Repeat answer", v -> speak(lastAnswer, lastAnswerLanguage));
        repeat.setEnabled(false);
        button("Stop speaking", v -> { if (speechReady) speech.stop(); });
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
        speech = new TextToSpeech(this, result -> { speechReady = result == TextToSpeech.SUCCESS; if (speechReady && api == null && hasWindowFocus() && !((android.view.accessibility.AccessibilityManager)getSystemService(ACCESSIBILITY_SERVICE)).isTouchExplorationEnabled()) speak(local("Start recording? Enter your access code.", "Commencer ? Saisissez votre code.", "هل تريد بدء التسجيل؟ أدخل رمز الدخول."), lang()); });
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
        listen.setText(local("Speak now","Parler","تحدث الآن"));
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
            case "répète la réponse": case "أعد الجواب": case "repeat answer": speak(lastAnswer, lastAnswerLanguage); return true;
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
        if (!ask.isEnabled() || (speechReady && speech.isSpeaking())) { scheduleListening(); return; }
        dictate();
    }
    private void cancelListening() {
        handler.removeCallbacks(nextListen);
        recognizing = false;
        utteranceStarted = false;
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
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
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
                    handsFree = true;
                    voiceErrors = 0;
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
        handsFree = false;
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
                if (event == null || !"active".equals(data.optString("state"))) return;
                long id = event.getLong("id");
                String cue = event.getString("text");
                runOnUiThread(() -> {
                    if (api != session || !lang().equals(alertLang) || !alertSwitch.isChecked() || id <= lastAlert) return;
                    if (android.os.SystemClock.elapsedRealtime() - started > 2000) return;
                    if (utteranceStarted || !ask.isEnabled() || !speechReady || speech.isSpeaking()) return;
                    lastAlert = id;
                    speak(cue, alertLang);
                });
            } catch (Exception ignored) { /* The next poll retries without a spoken error loop. */ }
        }, 0, 1, TimeUnit.SECONDS);
    }

    private String lang() { return new String[]{"en","fr","ar"}[language.getSelectedItemPosition()]; }
    private void ask() {
        String text = question.getText().toString().trim();
        if (text.isEmpty()) { question.setError("Enter or dictate a question"); return; }
        Api session = api;
        if (session == null || !ask.isEnabled()) return;
        cancelListening();
        String locale = lang();
        String search = new String[]{"live","recent","search"}[mode.getSelectedItemPosition()];
        ask.setEnabled(false);
        listen.setEnabled(false);
        answer.setText("Finding evidence…");
        questions.execute(() -> {
            try {
                JSONObject response = session.request("ask", new JSONObject().put("device",device)
                        .put("question",text).put("lang",locale).put("mode",search));
                String result = response.getString("text");
                runOnUiThread(() -> {
                    if (api != session) return;
                    if (question.getText().toString().trim().equals(text)) question.setText("");
                    answer.setText(result);
                    repeat.setEnabled(true);
                    lastAnswer = response.optString("spoken_text", result);
                    lastAnswerLanguage = response.optString("speech_lang", locale);
                    speak(lastAnswer, lastAnswerLanguage);
                    listen.setEnabled(true);
                    ask.setEnabled(true);
                });
            } catch (Exception ex) {
                runOnUiThread(() -> {
                    if (api != session) return;
                    answer.setText(ex.getLocalizedMessage());
                    scheduleListening();
                    listen.setEnabled(true);
                    ask.setEnabled(true);
                });
            }
        });
    }
    private void speak(String text, String languageCode) {
        if (text.isEmpty()) { scheduleListening(); return; }
        if (!speechReady || speech.setLanguage(Locale.forLanguageTag(languageCode)) < 0) {
            status.setText("Speech unavailable for this language. Check Android voice settings.");
            scheduleListening();
            return;
        }
        cancelListening();
        speech.speak(text, TextToSpeech.QUEUE_FLUSH, null, "answer");
        scheduleListening();
    }
    private void dictate() {
        if (api == null || !ask.isEnabled() || recognizing) return;
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            status.setText("Android speech recognition unavailable. Type your question."); return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 2); return;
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
                    status.setText("Question received");
                    ask();
                }
                public void onError(int error) {
                    if (recognizer != owner || !recognizing || api == null) return;
                    recognizing = false;
                    utteranceStarted = false;
                    if (error != SpeechRecognizer.ERROR_NO_MATCH && error != SpeechRecognizer.ERROR_SPEECH_TIMEOUT && ++voiceErrors >= 3) handsFree = false;
                    status.setText(handsFree ? "Listening again shortly" : "Voice paused. Tap Speak now or type.");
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
        handsFree = true;
        recognizing = true;
        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang());
        intent.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true);
        recognizer.startListening(intent);
    }
    @Override public void onRequestPermissionsResult(int id, String[] names, int[] grants) {
        super.onRequestPermissionsResult(id,names,grants);
        if (grants.length == 0 || grants[0] != PackageManager.PERMISSION_GRANTED) {
            if (id == 2) handsFree = false;
            status.setText("Permission denied. You can enable it in Android settings."); return;
        }
        if (id == 1) startCamera();
        if (id == 2) dictate();
    }
    @Override protected void onStop() {
        super.onStop();
        disconnect();
        if (speechReady) speech.stop();
    }
    @Override protected void onDestroy() {
        if (recognizer != null) recognizer.destroy();
        if (speech != null) speech.shutdown();
        capture.shutdown();
        questions.shutdownNow();
        alerts.shutdownNow();
        super.onDestroy();
    }
}
