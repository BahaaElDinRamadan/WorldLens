import json
import io

import httpx
import pytest
from PIL import Image

from server.assistant import Assistant, VISION_TIMEOUT_SECONDS
from server.config import Settings


def vision_frames():
    image = io.BytesIO()
    Image.new('RGB', (80, 80), 'white').save(image, 'JPEG')
    return [{
        '_image_bytes': image.getvalue(),
        'ts': 123,
        'ocr': '',
        'objects': [{'label': 'chair', 'confidence': .8, 'position': 'center'}],
    }]


class MockResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


def patch_client(monkeypatch, response=None, error=None):
    observed = {}

    class Client:
        def __init__(self, timeout):
            observed['timeout'] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, url, headers, json):
            observed.update(url=url, payload=json)
            if error:
                raise error
            return MockResponse(response)

    monkeypatch.setattr('server.assistant.httpx.Client', Client)
    return observed


def make_assistant(tmp_path, *, detail_model=''):
    return Assistant(Settings(
        data_dir=tmp_path,
        detail_model=detail_model,
        vlm_base='http://127.0.0.1:11434/v1',
        vlm_model='qwen3-vl:2b',
    ))


def test_qwen_thinking_budget_exhaustion_returns_fast_honest_fallback(
    tmp_path, monkeypatch, caplog,
):
    observed = patch_client(monkeypatch, response={
        'message': {
            'content': '',
            'thinking': 'private reasoning must never be shown',
        },
        'eval_count': 220,
        'done_reason': 'length',
        'load_duration': 1_000_000,
        'prompt_eval_duration': 2_000_000,
        'eval_duration': 3_000_000,
        'total_duration': 7_000_000,
    })

    result = make_assistant(tmp_path).answer(
        'What is in this view?', vision_frames(), 'en',
    )

    assert observed['url'] == 'http://127.0.0.1:11434/api/chat'
    assert observed['payload']['think'] is False
    assert result['engine'] == 'local evidence'
    assert result['uncertain'] is True
    assert 'thinking channel' in result['notice']
    assert '220 tokens' in result['notice']
    assert 'private reasoning' not in result['notice']
    assert result['model_timing']['done_reason'] == 'length'
    assert result['model_timing']['thinking_output'] is True
    assert result['model_timing']['response_parse_ms'] >= 0
    assert 'output-token budget' in caplog.text


def test_qwen_read_timeout_is_bounded_and_falls_back(tmp_path, monkeypatch):
    observed = patch_client(
        monkeypatch,
        error=httpx.ReadTimeout('slow response'),
    )

    result = make_assistant(tmp_path).answer(
        'What is in this view?', vision_frames(), 'en',
    )

    assert observed['timeout'].read == VISION_TIMEOUT_SECONDS
    assert VISION_TIMEOUT_SECONDS == 60
    assert result['engine'] == 'local evidence'
    assert result['uncertain'] is True
    assert 'timed out after 60 seconds' in result['notice']
    assert result['model_timing']['request_wall_ms'] >= 0


@pytest.mark.parametrize(
    'content, expected',
    [
        ('not JSON', 'invalid JSON'),
        ('[]', 'JSON object'),
    ],
)
def test_invalid_qwen_response_is_explained_and_uses_local_evidence(
    tmp_path, monkeypatch, content, expected,
):
    patch_client(monkeypatch, response={
        'message': {'content': content},
        'eval_count': 12,
        'done_reason': 'stop',
    })

    result = make_assistant(tmp_path).answer(
        'What is in this view?', vision_frames(), 'en',
    )

    assert result['engine'] == 'local evidence'
    assert result['uncertain'] is True
    assert expected in result['notice']


def test_failed_door_vision_skips_slow_detail_model(tmp_path, monkeypatch):
    patch_client(monkeypatch, response={
        'message': {'content': ''},
        'eval_count': 220,
        'done_reason': 'length',
    })
    monkeypatch.setattr(
        'server.assistant.SceneUnderstanding.answer',
        lambda *args, **kwargs: pytest.fail('Failure fallback must stay on the fast detector lane'),
    )

    result = make_assistant(tmp_path, detail_model='existing-local-model').answer(
        'Does the door appear open or closed?', vision_frames(), 'en',
    )

    assert result['engine'] == 'detector fallback'
    assert result['door_state'] == 'unknown'
    assert result['uncertain'] is True
    assert 'whether' in result['text'] and 'open' in result['text']


@pytest.mark.parametrize(
    'lang, question, language, answer',
    [
        ('en', 'What is that in front of me?', 'English',
         'The chair is directly ahead.'),
        ('fr', 'Qu’est-ce que c’est devant moi ?', 'French',
         'La chaise est juste devant vous.'),
        ('ar', 'ما هذا أمامي؟', 'Arabic',
         'الكرسي أمامك مباشرة.'),
    ],
)
def test_vision_prompt_prioritizes_question_and_spatial_reference(
    tmp_path, monkeypatch, lang, question, language, answer,
):
    observed = patch_client(monkeypatch, response={
        'message': {'content': json.dumps({'answer': answer, 'uncertain': False})},
        'done_reason': 'stop',
    })

    result = make_assistant(tmp_path).answer(question, vision_frames(), lang)

    messages = observed['payload']['messages']
    assert language in messages[0]['content']
    assert 'Answer the user\'s actual question directly' in messages[0]['content']
    assert 'do not default to a general scene description' in messages[0]['content']
    assert 'visible spatial cues' in messages[0]['content']
    assert question in json.loads(messages[1]['content'])['question']
    assert result['text'] == answer
    assert result['uncertain'] is False


def test_ambiguous_spatial_reference_keeps_clarification_and_uncertainty(
    tmp_path, monkeypatch,
):
    question = 'What is that in front of me?'
    clarification = 'I cannot tell which object you mean. Could you describe it?'
    observed = patch_client(monkeypatch, response={
        'message': {'content': json.dumps({
            'answer': clarification,
            'uncertain': True,
        })},
        'done_reason': 'stop',
    })

    result = make_assistant(tmp_path).answer(question, vision_frames(), 'en')

    prompt = observed['payload']['messages'][0]['content']
    assert 'set uncertain=true' in prompt
    assert 'ask one concise clarification question' in prompt
    assert result['uncertain'] is True
    assert clarification in result['text']


def test_failed_gemma_has_explicit_spoken_failure_and_image_provenance(tmp_path,monkeypatch):
    patch_client(monkeypatch,error=httpx.ReadTimeout('bounded test'))
    result=make_assistant(tmp_path).answer('What color is that?',vision_frames(),'en')
    assert 'did not provide a usable answer' in result['spoken_text']
    assert result['engine']=='local evidence'
    assert result['model_timing']['images_sent']==1


def test_generated_metric_distance_cannot_bypass_measurement_path(tmp_path,monkeypatch):
    patch_client(monkeypatch,response={'message':{'content':json.dumps({'answer':'The chair is 2.4 meters away.','uncertain':False})},'done_reason':'stop'})
    result=make_assistant(tmp_path).answer('Describe the chair.',vision_frames(),'en')
    assert result['engine']=='local evidence'
    assert '2.4' not in result['text']


def test_returned_model_must_match_requested_tag(tmp_path,monkeypatch):
    patch_client(monkeypatch,response={'model':'different:model','message':{'content':'{}'}})
    result=make_assistant(tmp_path).answer('Describe this image.',vision_frames(),'en')
    assert result['engine']=='local evidence'
    assert 'different model' in result['notice']
