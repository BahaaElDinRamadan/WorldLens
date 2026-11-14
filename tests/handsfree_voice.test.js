'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

async function runVoiceAnswer(speechEvent, queueAlert = false, alertDuringProcessing = false, resultOverride = {}) {
  const states = [];
  const frames = [];
  const utterances = [];
  const elements = new Map();
  let now = 1000;
  let level = 128;
  let utterance;
  let cancelCount = 0;
  let releaseQuestion;
  let signalQuestion;
  const questionStarted = new Promise(resolve => { signalQuestion = resolve; });

  function element(id) {
    if (!elements.has(id)) {
      const item = {
        value: '',
        checked: true,
        disabled: false,
        classList: { toggle() {} },
        setAttribute() {},
      };
      let text = '';
      Object.defineProperty(item, 'textContent', {
        get: () => text,
        set: value => {
          text = value;
          if (id === 'speechStatus' || id === 'askTitle') states.push([id, value]);
        },
      });
      elements.set(id, item);
    }
    return elements.get(id);
  }

  const track = { stop() {} };
  class Recorder {
    static isTypeSupported() { return true; }
    constructor() {
      this.state = 'inactive';
      this.mimeType = 'audio/webm';
    }
    start() { this.state = 'recording'; }
    stop() {
      this.state = 'inactive';
      this.ondataavailable?.({ data: new Blob(['voice']) });
      setTimeout(() => this.onstop?.(), 0);
    }
  }
  class AudioContextMock {
    constructor() { this.state = 'running'; }
    async resume() {}
    async close() {}
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createAnalyser() {
      return { fftSize: 2048, getByteTimeDomainData: data => data.fill(level) };
    }
  }

  const speechSynthesis = {
    cancel() { cancelCount++; },
    getVoices() { return []; },
    speak(value) { utterance = value; utterances.push(value); },
  };
  const window = {
    speechSynthesis,
    AudioContext: AudioContextMock,
    MediaRecorder: Recorder,
    addEventListener() {},
  };
  const context = {
    setTimeout,
    clearTimeout,
    Promise,
    Blob,
    FormData,
    Uint8Array,
    performance: { now: () => now },
    requestAnimationFrame: callback => (frames.push(callback), frames.length),
    cancelAnimationFrame() {},
    MediaRecorder: Recorder,
    AudioContext: AudioContextMock,
    SpeechSynthesisUtterance: class {
      constructor(text) { this.text = text; }
    },
    speechSynthesis,
    navigator: {
      mediaDevices: {
        async getUserMedia() {
          return { getAudioTracks: () => [track], getTracks: () => [track] };
        },
      },
    },
    document: {
      getElementById: element,
      querySelector: () => ({ classList: { toggle() {} } }),
    },
    window,
    device: 'voice-test',
    async fetch() {
      return {
        ok: true,
        async json() {
          return { supported: true, text: 'What is in this view?', language: 'en' };
        },
      };
    },
    async post() {
      signalQuestion();
      if (alertDuringProcessing) {
        await new Promise(resolve => { releaseQuestion = resolve; });
      }
      return {
        text: 'A chair is visible.',
        spoken_text: 'A chair is visible.',
        speech_lang: 'en',
        engine: 'local evidence',
        latency_ms: 20,
        frames: [],
        ...resultOverride,
      };
    },
    evidenceLinks() {},
  };

  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'client', 'handsfree.js'), 'utf8'),
    context,
  );
  await window.startWorldLensHandsFree();

  for (const [sample, timestamp] of [[200, 1100], [200, 1600], [128, 2500]]) {
    level = sample;
    now = timestamp;
    const monitor = frames.shift();
    assert.ok(monitor, 'voice monitor should continue while listening');
    monitor();
  }

  if (alertDuringProcessing) {
    await questionStarted;
    window.queueWorldLensSpeech('Stairs left.', 'en', 'alert');
    for (let attempt = 0; attempt < 100 && utterances.length < 1; attempt++) {
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    assert.equal(utterances[0]?.text, 'Stairs left.', 'alert should speak during question processing');
    utterances[0].onend();
    releaseQuestion();
    for (let attempt = 0; attempt < 100 && utterances.length < 2; attempt++) {
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    assert.equal(utterances[1]?.text, 'A chair is visible.', 'answer should follow the alert');
    utterances[1].onend();
  } else {
    for (let attempt = 0; attempt < 100 && !utterance; attempt++) {
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    assert.ok(utterance, 'answer speech should start');
  }
  if (queueAlert) {
    const responseUtterance = utterance;
    if (queueAlert === 'info') {
      // An ordinary detection ("Chair ahead.") must never cut or follow an answer in progress.
      window.queueWorldLensSpeech('Chair ahead.', 'en', 'info');
      await new Promise(resolve => setTimeout(resolve, 50));
      assert.equal(utterances.length, 1, 'ordinary object announcement must not interrupt the answer');
      responseUtterance.onend();
      await new Promise(resolve => setTimeout(resolve, 50));
      assert.equal(utterances.length, 1, 'ordinary object announcement is dropped, not queued behind the answer');
    } else {
      window.queueWorldLensSpeech('Stairs left.', 'en', 'alert');
      for (let attempt = 0; attempt < 100 && utterances.length < 2; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 10));
      }
      assert.equal(utterances.length, 2, 'obstacle alert should start immediately');
      responseUtterance.onerror({ error: 'interrupted' });
      utterances[1].onend();
      for (let attempt = 0; attempt < 100 && utterances.length < 3; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 10));
      }
      if (utterances[2]) utterances[2].onend();
    }
  } else if (!alertDuringProcessing) {
    speechEvent(utterance);
  }
  await new Promise(resolve => setTimeout(resolve, 0));
  void window.stopWorldLensHandsFree();
  return { states, utterances, cancelCount, answerDirection: element('answerText').dir };
}

test('speech end transitions from answering to ready', async () => {
  const { states } = await runVoiceAnswer(utterance => utterance.onend());
  const messages = states.filter(([id]) => id === 'speechStatus').map(([, value]) => value);
  const titles = states.filter(([id]) => id === 'askTitle').map(([, value]) => value);
  assert.ok(messages.some(message => message.startsWith('Speak naturally')));
  assert.ok(messages.some(message => message.startsWith('You asked:')));
  assert.ok(messages.some(message => message.includes('Checking the current camera view')));
  assert.ok(messages.some(message => message === 'Speaking the answer...'));
  assert.ok(messages.some(message => message.startsWith('Answer ready.')));
  assert.ok(titles.includes('Processing...'));
  assert.ok(titles.includes('Answering...'));
  assert.ok(titles.includes('Ready'));
});

test('speech interruption reports text-ready state', async () => {
  const { states } = await runVoiceAnswer(
    utterance => utterance.onerror({ error: 'interrupted' }),
  );
  const messages = states.filter(([id]) => id === 'speechStatus').map(([, value]) => value);
  assert.ok(messages.some(message => message.startsWith('Speak naturally')));
  assert.ok(messages.some(message => message.startsWith('You asked:')));
  assert.ok(messages.some(message => message.includes('Checking the current camera view')));
  assert.ok(messages.some(message => message === 'Speaking the answer...'));
  assert.ok(messages.some(message => message === 'Speech was interrupted. The text answer is ready.'));
});

test('speech playback error reports text-ready state', async () => {
  const { states } = await runVoiceAnswer(
    utterance => utterance.onerror({ error: 'audio-busy' }),
  );
  const messages = states.filter(([id]) => id === 'speechStatus').map(([, value]) => value);
  assert.ok(messages.some(message => message === 'Speech playback failed. The text answer is ready.'));
});

test('obstacle warning interrupts an ordinary spoken answer', async () => {
  const { states, utterances, cancelCount } = await runVoiceAnswer(null, true);
  assert.equal(utterances[0].text, 'A chair is visible.');
  assert.equal(utterances[1].text, 'Stairs left.');
  assert.ok(cancelCount >= 2, 'speech synthesis should cancel the ordinary answer');
  assert.ok(states.some(([, message]) => message === 'Answer paused for an obstacle warning.'));
});

test('obstacle warning speaks while Gemma question processing is pending', async () => {
  const { utterances } = await runVoiceAnswer(null, false, true);
  assert.equal(utterances[0].text, 'Stairs left.');
  assert.equal(utterances[1].text, 'A chair is visible.');
});

for (const [language, text, direction, voice] of [
  ['fr', 'Bonjour les étudiants', 'auto', 'fr-FR'],
  ['ar', 'يرجى قراءة هذا النص', 'rtl', 'ar-LB'],
]) {
  test(`OCR reads ${language} transcription using its returned speech language`, async () => {
    const { utterances, answerDirection } = await runVoiceAnswer(
      utterance => utterance.onend(), false, false, {
        text: 'It reads: ' + text,
        spoken_text: text,
        speech_lang: language,
        text_direction: direction,
        engine: 'local OCR',
      },
    );
    assert.equal(utterances[0].text, text);
    assert.equal(utterances[0].lang, voice);
    assert.equal(answerDirection, direction);
  });
}

test('ordinary object detections never interrupt or duplicate a spoken answer', async () => {
  const { utterances, cancelCount } = await runVoiceAnswer(null, 'info');
  assert.equal(utterances[0].text, 'A chair is visible.');
  assert.equal(utterances.length, 1);
  assert.equal(cancelCount, 1, 'speech synthesis is cancelled only once, before the answer');
});

test('urgent warning interrupts an answer and the answer is spoken again afterwards', async () => {
  const { utterances } = await runVoiceAnswer(null, true);
  assert.deepEqual(utterances.slice(0, 3).map(u => u.text), ['A chair is visible.', 'Stairs left.', 'A chair is visible.']);
});
