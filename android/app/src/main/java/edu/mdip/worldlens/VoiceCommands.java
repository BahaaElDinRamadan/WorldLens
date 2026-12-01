package edu.mdip.worldlens;

import java.util.Locale;

/** Recognises spoken control commands in English, French and Arabic, worded naturally
 * ("stop the alerts", "désactive les alertes", "أوقف التنبيهات"), not only one exact phrase.
 * Pure Java so tests/android/GestureHarness.java can run it on the JVM.
 *
 * A phrase may appear inside a short utterance (up to MAX_WORDS words), so "please turn off the
 * alerts" works, but a real question that merely mentions alerts is not taken as a command.
 */
final class VoiceCommands {
    enum Command { OPTIONS, ALERTS_OFF, ALERTS_ON, STOP_LISTENING, STOP_SPEAKING, GESTURES,
                   LANG_EN, LANG_FR, LANG_AR, LANG_AUTO }

    static final int MAX_WORDS = 6;

    // Checked in this order: the more specific "off" phrases before "on".
    private static final Object[][] PHRASES = {
        {Command.ALERTS_OFF, new String[]{
            "alerts off", "alert off", "stop alerts", "stop the alerts", "turn off alerts", "turn off the alerts",
            "turn alerts off", "disable alerts", "mute alerts", "mute the alerts",
            "desactiver les alertes", "desactive les alertes", "arrete les alertes", "coupe les alertes",
            "ايقاف التنبيهات", "اوقف التنبيهات", "وقف التنبيهات", "اطفئ التنبيهات", "الغاء التنبيهات"}},
        {Command.ALERTS_ON, new String[]{
            "alerts on", "alert on", "start alerts", "turn on alerts", "turn on the alerts", "turn alerts on",
            "enable alerts", "activer les alertes", "active les alertes", "remets les alertes",
            "تشغيل التنبيهات", "شغل التنبيهات", "فعل التنبيهات"}},
        {Command.STOP_LISTENING, new String[]{
            "stop listening", "pause listening", "stop the microphone", "turn off the microphone", "mute the microphone",
            "arrete d ecouter", "arrete l ecoute", "arreter l ecoute", "coupe le micro", "pause ecoute",
            "توقف عن الاستماع", "اوقف الاستماع", "ايقاف الاستماع", "وقف الاستماع", "اطفئ الميكروفون"}},
        {Command.STOP_SPEAKING, new String[]{
            "stop speaking", "stop talking", "be quiet", "arrete de parler", "tais toi",
            "توقف عن الكلام", "اسكت"}},
        // Language: these lock the language (no more automatic guessing) until "automatic language".
        // Bare words like "in English" are left out: "read it in English" is a question.
        {Command.LANG_EN, new String[]{
            "switch to english", "change to english", "speak english", "speak in english", "english language",
            "passe en anglais", "parle anglais", "parle en anglais",
            "بالانجليزي", "بالانجليزية", "تكلم انجليزي", "تكلم بالانجليزي", "اللغة الانجليزية"}},
        {Command.LANG_FR, new String[]{
            "switch to french", "change to french", "speak french", "speak in french", "french language",
            "passe en francais", "parle francais", "parle en francais",
            "بالفرنسي", "بالفرنسية", "تكلم فرنسي", "تكلم بالفرنسي", "اللغة الفرنسية"}},
        {Command.LANG_AR, new String[]{
            "switch to arabic", "change to arabic", "speak arabic", "speak in arabic", "arabic language",
            "passe en arabe", "parle arabe", "parle en arabe",
            "بالعربي", "بالعربية", "تكلم عربي", "تكلم بالعربي", "اللغة العربية"}},
        {Command.LANG_AUTO, new String[]{
            "automatic language", "detect my language", "detect the language", "language automatic",
            "langue automatique", "detecte ma langue", "لغة تلقائية", "اكتشف لغتي"}},
        {Command.GESTURES, new String[]{
            "gestures", "what are the gestures", "list the gestures", "commands", "list the commands",
            "gestes", "les gestes", "commandes", "les commandes", "الايماءات", "الاوامر"}},
        {Command.OPTIONS, new String[]{
            "options", "settings", "the options", "open options", "parametres", "les options",
            "الخيارات", "خيارات", "الاعدادات"}},
    };

    /** Lower case, no accents/punctuation, unified apostrophes and Arabic letter variants. */
    static String normalize(String text) {
        String value = java.text.Normalizer.normalize(text.toLowerCase(Locale.ROOT), java.text.Normalizer.Form.NFD)
                .replaceAll("\\p{M}+", "")              // é -> e, also removes Arabic diacritics
                .replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
                .replaceAll("[’'`\\-]", " ")
                .replaceAll("[^\\p{L}\\p{N} ]+", " ")
                .replaceAll("\\s+", " ").trim();
        return value.replaceAll("^(please|ok|okay|hey) ", "").replaceAll(" please$", "");
    }

    static Command match(String text) {
        String said = normalize(text);
        if (said.isEmpty()) return null;
        int words = said.split(" ").length;
        String padded = " " + said + " ";
        for (Object[] row : PHRASES) {
            for (String phrase : (String[]) row[1]) {
                String target = normalize(phrase);
                if (said.equals(target) || (words <= MAX_WORDS && padded.contains(" " + target + " "))) {
                    return (Command) row[0];
                }
            }
        }
        return null;
    }
}
