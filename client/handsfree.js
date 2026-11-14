
'use strict';

// WorldLens hands-free voice assistant.
// Uses the existing authenticated /api endpoints.

(() => {
  const get = id => document.getElementById(id);

  const languages = {
    en: 'en-US',
    fr: 'fr-FR',
    ar: 'ar-LB'
  };

  let enabled = false;
  let microphone = null;
  let audioContext = null;
  let analyser = null;
  let source = null;

  let recorder = null;
  let animationId = null;
  let chunks = [];

  let state = 'idle';
  let speechGeneration = 0;
  let activeSpeechDone = null;
  let resolveActiveSpeech = null;
  let activeSpeechFinish = null;
  let activeSpeechKind = null;
  let startedAt = 0;
  let voiceStartedAt = 0;
  let lastVoiceAt = 0;
  let speechDetected = false;
  let noiseFloor = 0.004;
  let autoStartAttempted = false;
  let enablePromise = null;
  let pendingAlerts = [];
  let lastAlertText = '';
  let lastAlertAt = 0;
  let activeSpeechText = '';
  let activeSpeechLang = 'en';
  let resumeAnswer = null;      // answer cut short by an urgent warning; spoken again afterwards
  const infoSpoken = new Map(); // ordinary object announcements: never repeated inside the cooldown
  let lastInfoAt = 0;
  let lastSpeechEndAt = 0;
  const infoCooldownMs = 30000;
  const infoGapMs = 8000;

  const minimumSpeechMs = 350;
  const silenceMs = 850;
  const maximumRecordingMs = 15000;

  // Focused diagnostics: pipeline stage and sizes only, never audio or transcripts.
  const log = (stage, detail = '') => console.info('[WorldLens voice]', stage, detail);

  const button = get('micButton');
  const voiceCard = document.querySelector('.wl-voice-card');

  function show(message, title = 'Your voice assistant') {
    get('speechStatus').textContent = message;
    get('askTitle').textContent = title;
  }

  function updateVisualState(isListening) {
    voiceCard?.classList.toggle(
      'is-listening',
      isListening
    );
  }

  function chooseAudioType() {
    const candidates = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/mp4',
      'audio/ogg;codecs=opus'
    ];

    for (const type of candidates) {
      if (MediaRecorder.isTypeSupported(type)) {
        return type;
      }
    }

    return '';
  }

  async function enable() {
    if (enabled) return;

    if (window.isSecureContext === false) {
      log('mic-blocked', 'insecure context ' + window.location?.origin);
      show(
        'The microphone needs HTTPS (or localhost). Open the https:// address of this server.',
        'Microphone unavailable'
      );
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia ||
        !window.MediaRecorder) {
      log('mic-blocked', 'getUserMedia or MediaRecorder missing');
      show(
        'Microphone recording is not supported by this browser.'
      );
      return;
    }

    try {
      // User activation may be required by the browser.
      microphone = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        },
        video: false
      });
      const audioTrack = microphone.getAudioTracks()[0];
      log('mic-open', audioTrack ? audioTrack.label : 'no audio track');
      if (audioTrack) {
        audioTrack.onended = () => {
          if (enabled) {
            void disable().then(() =>
              show('Microphone disconnected. Tap Start listening to reconnect.', 'Microphone unavailable')
            );
          }
        };
      }

      audioContext = new (
        window.AudioContext ||
        window.webkitAudioContext
      )();

      source = audioContext.createMediaStreamSource(
        microphone
      );

      analyser = audioContext.createAnalyser();
      analyser.fftSize = 2048;

      source.connect(analyser);

      await audioContext.resume();
      if (audioContext.state !== 'running') {
        throw new Error('Tap Start listening once to allow microphone audio.');
      }

      enabled = true;
      button.textContent = 'Stop listening';
      button.setAttribute('aria-pressed', 'true');

      await startListening();

    } catch (error) {
      enabled = false;
      window.worldLensListening = false;
      button.setAttribute('aria-pressed', 'false');
      log('mic-failed', error.name + ': ' + error.message);

      if (microphone) {
        microphone.getTracks().forEach(track => track.stop());
      }

      microphone = null;

      if (audioContext) {
        await audioContext.close().catch(() => {});
      }

      audioContext = null;
      source = null;
      analyser = null;

      button.textContent = 'Start listening';

      show(
        error.name === 'NotAllowedError'
          ? 'Microphone permission denied. Allow microphone access, then tap Start listening once.'
          : 'Unable to start microphone: ' + error.message
      );
    }
  }

  async function disable() {
    enabled = false;
    speechGeneration++;
    window.worldLensListening = false;
    button.setAttribute('aria-pressed', 'false');
    state = 'stopped';

    updateVisualState(false);

    if (animationId !== null) {
      cancelAnimationFrame(animationId);
      animationId = null;
    }

    if (recorder && recorder.state !== 'inactive') {
      recorder.onstop = null;
      recorder.stop();
    }

    recorder = null;
    chunks = [];

    if (source) {
      source.disconnect();
      source = null;
    }

    if (microphone) {
      microphone.getTracks().forEach(
        track => track.stop()
      );
      microphone = null;
    }

    if (audioContext) {
      await audioContext.close().catch(() => {});
      audioContext = null;
    }

    analyser = null;

    window.speechSynthesis?.cancel();

    button.textContent = 'Start listening';
    button.setAttribute('aria-pressed', 'false');

    show('Microphone stopped.', 'Voice assistant paused');
  }

  async function startListening() {
    if (!enabled || !microphone || !analyser ||
        ['processing', 'answering', 'speaking'].includes(state)) return;

    if (recorder && recorder.state !== 'inactive') {
      return;
    }

    try {
      if (audioContext.state === 'suspended') {
        await audioContext.resume();
      }
      if (!enabled) return;
      if (audioContext.state !== 'running') {
        throw new Error('Microphone audio is paused by the browser. Tap Start listening to resume.');
      }

      chunks = [];
      speechDetected = false;

      startedAt = performance.now();
      voiceStartedAt = 0;
      lastVoiceAt = 0;

      const type = chooseAudioType();

      recorder = type
        ? new MediaRecorder(microphone, { mimeType: type })
        : new MediaRecorder(microphone);

      const currentRecorder = recorder;

      recorder.ondataavailable = event => {
        if (event.data.size > 0) {
          chunks.push(event.data);
        }
      };

      recorder.onstop = async () => {
        if (!enabled || recorder !== currentRecorder) {
          return;
        }

        const blob = new Blob(chunks, {
          type: currentRecorder.mimeType || type || 'audio/webm'
        });

        chunks = [];

        if (!speechDetected ||
            voiceStartedAt === 0 ||
            lastVoiceAt - voiceStartedAt < minimumSpeechMs) {
          state = 'idle';
          window.worldLensListening = false;
          setTimeout(() => {
            if (enabled) void startListening();
          }, 250);
          return;
        }

        state = 'processing';
        window.worldLensListening = false;
        log('recording-end', blob.size + ' bytes, voiced ' + Math.round(lastVoiceAt - voiceStartedAt) + ' ms');
        await processRecording(blob);
      };

      currentRecorder.start();
      log('recording-start', type || 'default type');

      state = 'listening';
      window.worldLensListening = true;

      show(
        'Speak naturally in Arabic, French or English.',
        'Listening...'
      );

      updateVisualState(true);

      monitorVoice(currentRecorder);
    } catch (error) {
      if (!enabled) return;
      await disable();
      show('Microphone listening failed: ' + error.message, 'Voice assistant unavailable');
    }
  }

  function monitorVoice(currentRecorder) {
    if (!enabled ||
        !analyser ||
        currentRecorder.state !== 'recording') {
      return;
    }

    const samples = new Uint8Array(
      analyser.fftSize
    );

    analyser.getByteTimeDomainData(samples);

    let sum = 0;

    for (const value of samples) {
      const normalized = (value - 128) / 128;
      sum += normalized * normalized;
    }

    const rms = Math.sqrt(sum / samples.length);
    const now = performance.now();

    const threshold = Math.max(0.012, Math.min(0.04, noiseFloor * 2.4 + 0.008));
    if (rms > threshold) {
      if (!speechDetected) {
        speechDetected = true;
        voiceStartedAt = now;
      }

      lastVoiceAt = now;
    } else if (speechDetected && rms > threshold * 0.62) {
      lastVoiceAt = now;
    } else if (!speechDetected) {
      noiseFloor = Math.min(0.018, noiseFloor * 0.98 + rms * 0.02);
    }

    const finishedSpeaking =
      speechDetected &&
      now - lastVoiceAt >= silenceMs;

    const reachedLimit =
      now - startedAt >= maximumRecordingMs;

    if (finishedSpeaking || reachedLimit) {
      updateVisualState(false);
      state = 'processing';
      window.worldLensListening = false;

      if (currentRecorder.state === 'recording') {
        currentRecorder.stop();
      }

      return;
    }

    animationId = requestAnimationFrame(
      () => monitorVoice(currentRecorder)
    );
  }

  async function processRecording(blob) {
    if (!enabled) return;

    state = 'processing';
    window.worldLensListening = false;
    updateVisualState(false);

    show(
      'Processing speech and recognizing your question...',
      'Processing...'
    );

    try {
      const formData = new FormData();

      formData.append(
        'file',
        blob,
        'question-audio'
      );

      const hint = ['en', 'fr', 'ar'].includes(get('language').value) ? get('language').value : '';
      const started = performance.now();
      const response = await fetch('/api/transcribe' + (hint ? '?lang=' + hint : ''), {
        method: 'POST',
        body: formData
      });

      const transcription = await response.json().catch(() => ({}));
      log('transcribed', 'http ' + response.status + ', ' + Math.round(performance.now() - started) +
        ' ms, language ' + transcription.language + ', ' + (transcription.text || '').length + ' chars');
      if (response.status === 401) window.dispatchEvent(new Event('authlost'));

      if (!response.ok) {
        throw new Error(
          transcription.detail ||
          'Speech recognition failed.'
        );
      }

      if (!enabled) return;

      if (!transcription.supported) {
        show(
          'Please speak in English, French or Arabic.',
          'Language not supported'
        );

        await resumeListening();
        return;
      }

      const question = (
        transcription.text || ''
      ).trim();

      if (!question) {
        await resumeListening();
        return;
      }

      const lang = transcription.language;
      log('question', lang + ', ' + question.length + ' chars -> /ask');

      get('question').value = question;
      get('language').value = lang;
      const displayedQuestion = question.length > 240
        ? question.slice(0, 237) + '...'
        : question;
      show(`You asked: “${displayedQuestion}”`, 'Processing...');

      await askQuestion(question, lang);

    } catch (error) {
      if (!enabled) return;

      show(
        'Voice error: ' + error.message,
        'Unable to understand'
      );

      await new Promise(resolve =>
        setTimeout(resolve, 1200)
      );

      if (enabled) {
        await resumeListening();
      }
    }
  }

  async function askQuestion(question, lang) {
    if (!enabled) return;

    state = 'answering';
    window.worldLensListening = false;

    const displayedQuestion = question.length > 240
      ? question.slice(0, 237) + '...'
      : question;
    show(`You asked: “${displayedQuestion}” Checking the current camera view...`, 'Answering...');

    get('answerText').textContent =
      'Analyzing the available visual evidence...';

    get('answerNotice').textContent = '';

    try {
      // Uses the existing WorldLens API.
      const result = await post('/ask', {
        device: device,
        question: question,
        lang: lang,
        mode: 'live',
        understanding: 'auto'
      });

      if (!enabled) return;

      get('answerText').textContent = result.text;
      get('answerText').dir =
        result.text_direction || (lang === 'ar' ? 'rtl' : 'auto');

      get('answerMeta').textContent =
        `${result.engine} · ${
          (result.latency_ms / 1000).toFixed(1)
        }s`;

      get('answerNotice').textContent =
        result.notice || '';

      evidenceLinks(
        result.frames || [],
        get('evidenceLinks')
      );

      const answerLanguage =
        result.speech_lang || lang;

      resumeAnswer = null;
      log('answer', (result.engine || '?') + ', speech ' + answerLanguage);
      show('Answer ready. Starting speech playback...', 'Answering...');
      if (state === 'speaking' && activeSpeechKind === 'alert' && activeSpeechDone) {
        await activeSpeechDone;
      }
      if (pendingAlerts.length) {
        state = 'ready';
        await drainAlerts(false);
      }
      await speakAnswer(
        result.spoken_text || result.text,
        answerLanguage,
        'response'
      );

    } catch (error) {
      if (!enabled) return;

      get('answerText').textContent =
        error.message;

      await speakAnswer(
        lang === 'ar'
          ? 'حدث خطأ أثناء معالجة السؤال.'
          : lang === 'fr'
            ? 'Une erreur est survenue.'
            : 'An error occurred.',
        lang
      );
    }

    if (enabled) {
      await resumeListening();
    }
  }

  async function resumeListening() {
    if (!enabled) return;
    if (state === 'speaking' && activeSpeechKind === 'alert') return;
    state = 'ready';
    show('Ready. Listening for your next question.', 'Ready');
    await drainAlerts();
    // Let the loudspeaker tail die away so WorldLens never records its own answer.
    await new Promise(resolve => setTimeout(resolve, 450));
    if (enabled && state === 'ready') await startListening();
  }

  function speakAnswer(text, lang, kind = 'alert') {
    return new Promise(resolve => {
      if (!enabled || !text) {
        if (enabled) {
          state = 'ready';
          show('The text answer is ready.', 'Ready');
        }
        resolve();
        return;
      }

      if (!('speechSynthesis' in window)) {
        state = 'ready';
        show('The text answer is ready; speech output is unavailable.', 'Ready');
        resolve();
        return;
      }

      const generation = ++speechGeneration;
      log('speech-start', kind + ' ' + lang + ' ' + text.length + ' chars');
      state = 'speaking';
      window.worldLensListening = false;

      show('Speaking the answer...', 'Answering...');

      let completed = false;

      function finish(message = 'Answer ready. Listening for your next question.') {
        if (completed) return;
        completed = true;
        clearTimeout(timeout);
        if (activeSpeechFinish === finish) {
          resolveActiveSpeech?.();
          resolveActiveSpeech = null;
          activeSpeechDone = null;
          activeSpeechFinish = null;
          activeSpeechKind = null;
        }
        lastSpeechEndAt = Date.now();
        log('speech-end', kind + ' ' + (message || ''));
        if (enabled && generation === speechGeneration) {
          state = 'ready';
          show(message, 'Ready');
        }
        resolve();
      }

      activeSpeechDone = new Promise(done => { resolveActiveSpeech = done; });
      activeSpeechFinish = finish;
      activeSpeechKind = kind;
      if (kind === 'response') { activeSpeechText = text; activeSpeechLang = lang; }
      const timeout = setTimeout(() => {
        finish('Speech playback timed out. The text answer is ready.');
        speechSynthesis.cancel();
      }, Math.min(180000, Math.max(60000, text.length * 85)));

      try {
        if (recorder && recorder.state !== 'inactive') {
          recorder.onstop = null;
          recorder.stop();
          recorder = null;
          chunks = [];
        }
        if (animationId !== null) {
          cancelAnimationFrame(animationId);
          animationId = null;
        }

        speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = languages[lang] || 'en-US';
        utterance.rate = 0.95;

        const voice = speechSynthesis.getVoices().find(v =>
          v.lang.toLowerCase().startsWith(lang.toLowerCase())
        );
        if (voice) utterance.voice = voice;

        utterance.onend = () => finish();
        utterance.onerror = event => {
          const reason = event && (event.error === 'interrupted' || event.error === 'canceled')
            ? 'Speech was interrupted.'
            : 'Speech playback failed.';
          finish(`${reason} The text answer is ready.`);
        };
        speechSynthesis.speak(utterance);
      } catch {
        finish('Speech playback failed. The text answer is ready.');
      }
    });
  }

  function queueSpeech(text, lang = 'en', kind = 'alert') {
    if (!text) return;
    if ((kind === 'alert' || kind === 'info' || kind === 'guidance') && !get('obstacleAlerts').checked) return;
    if (kind === 'info' || kind === 'guidance') {
      const now = Date.now();
      const quiet = !enabled || state === 'idle' || state === 'ready';
      const repeated = now - (infoSpoken.get(text) || 0) < infoCooldownMs;
      const tooSoon = kind === 'info' && (now - lastInfoAt < infoGapMs || now - lastSpeechEndAt < 6000);
      if (!quiet || pendingAlerts.length || (kind === 'info' && (repeated || tooSoon)) || speechSynthesis?.speaking) {
        log('info-suppressed', text + ' (state ' + state + (repeated ? ', repeated' : '') + ')');
        return;
      }
      if (kind === 'info') { infoSpoken.set(text, now); lastInfoAt = now; }
    }
    if (!enabled) {
      if ('speechSynthesis' in window && 'SpeechSynthesisUtterance' in window) {
        if (kind === 'alert') window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = languages[lang] || 'en-US';
        window.speechSynthesis.speak(utterance);
      }
      return;
    }
    if (kind === 'alert') {
      log('urgent', text);
      const now = Date.now();
      if (text === lastAlertText && now - lastAlertAt < 12000) return;
      lastAlertText = text;
      lastAlertAt = now;
    }
    pendingAlerts.push({text, lang, kind});
    if (pendingAlerts.length > 3) {
      const discard = pendingAlerts.findIndex(item => item.kind === 'alert');
      pendingAlerts.splice(discard >= 0 ? discard : 0, 1);
    }
    if (kind === 'alert' && state === 'speaking' && activeSpeechKind === 'response') {
      resumeAnswer = { text: activeSpeechText, lang: activeSpeechLang };
      log('answer-interrupted', 'urgent warning; will resume');
      activeSpeechFinish?.('Answer paused for an obstacle warning.');
      window.speechSynthesis.cancel();
      void drainAlerts();
    } else if (kind === 'alert' && state === 'answering') {
      state = 'ready';
      void drainAlerts(false);
    } else if (state === 'listening') {
      if (animationId !== null) {
        cancelAnimationFrame(animationId);
        animationId = null;
      }
      if (recorder && recorder.state !== 'inactive') {
        recorder.onstop = null;
        recorder.stop();
        recorder = null;
        chunks = [];
      }
      state = 'ready';
      window.worldLensListening = false;
      void drainAlerts();
    } else if (state === 'idle' || state === 'ready') {
      void drainAlerts();
    }
  }

  async function drainAlerts(resumeAfter = true) {
    if (!enabled || !pendingAlerts.length ||
        ['processing', 'answering', 'speaking', 'listening'].includes(state)) return;
    const next = pendingAlerts.shift();
    await speakAnswer(next.text, next.lang, next.kind === 'alert' ? 'alert' : next.kind);
    if (enabled) {
      await drainAlerts(resumeAfter);
      if (!pendingAlerts.length && resumeAnswer && state === 'ready') {
        const again = resumeAnswer;
        resumeAnswer = null;
        log('answer-resumed', again.text.length + ' chars');
        await speakAnswer(again.text, again.lang, 'response');
      }
      if (resumeAfter && !pendingAlerts.length) await startListening();
    }
  }

  window.queueWorldLensSpeech = queueSpeech;
  window.clearWorldLensAlerts = () => {
    pendingAlerts = pendingAlerts.filter(item => item.kind !== 'alert');
  };
  window.pauseWorldLensListening = () => {
    if (!enabled) return;
    if (animationId !== null) {
      cancelAnimationFrame(animationId);
      animationId = null;
    }
    if (recorder && recorder.state !== 'inactive') {
      recorder.onstop = null;
      recorder.stop();
      recorder = null;
      chunks = [];
    }
    state = 'answering';
    window.worldLensListening = false;
  };
  window.stopWorldLensSpeech = () => {
    speechGeneration++;
    window.speechSynthesis?.cancel();
    if (enabled) {
      state = 'ready';
      show('Speech stopped. The text answer is ready.', 'Ready');
    }
  };
  window.resumeWorldLensListening = () => {
    if (!enabled) return;
    void resumeListening();
  };
  window.startWorldLensHandsFree = () => {
    if (enabled || enablePromise) return enablePromise;
    if (autoStartAttempted) return;
    autoStartAttempted = true;
    enablePromise = enable().finally(() => { enablePromise = null; });
    return enablePromise;
  };
  window.stopWorldLensHandsFree = () => { void disable(); };

  // Replace the old manual microphone action.
  button.onclick = async () => {
    if (enabled) {
      await disable();
    } else {
      autoStartAttempted = true;
      if (!enablePromise) {
        enablePromise = enable().finally(() => { enablePromise = null; });
      }
      await enablePromise;
    }
  };

  button.disabled = false;
  button.textContent = 'Start listening';
  button.setAttribute('aria-pressed', 'false');

  window.addEventListener('authlost', disable);

  window.addEventListener('pagehide', () => {
    void disable();
  });
})();
