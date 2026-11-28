"""Admin vs paired phones: pairing, per-device isolation, revocation, heartbeat, admin messages and SOS."""
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server.analysis import Analyzer
from server.config import Settings
from server.main import create_app
from server.accounts import Accounts, normalize_code, hash_token


@pytest.fixture
def app(tmp_path, monkeypatch):
    def warmup(self):
        self.status = {'ocr': 'test stub', 'objects': 'test stub', 'search': 'keyword fallback'}
    monkeypatch.setattr(Analyzer, 'warmup', warmup)
    monkeypatch.setattr(Analyzer, 'analyze', lambda self, img, **kwargs: ('EXIT', [], 'EXIT', None))
    monkeypatch.setenv('WARM_SPEECH', 'false')
    monkeypatch.setenv('WARM_VISION', 'false')
    from server.testing import isolated_database
    settings = Settings(data_dir=tmp_path, token='admin-secret', vision=False, semantic=False,
                        vlm_base='', vlm_model='', depth_enabled=False)
    with isolated_database(settings):
        yield create_app(settings)


@pytest.fixture
def admin(app):
    with TestClient(app) as client:
        assert client.post('/api/login', json={'code': 'admin-secret'}).status_code == 200
        yield client


def pair(app, admin, device, name='Phone'):
    created = admin.post('/api/admin/pairings', json={'name': name}).json()
    phone = TestClient(app)
    r = phone.post('/api/pair', json={'code': created['code'], 'device': device, 'platform': 'android'})
    assert r.status_code == 200, r.text
    phone.headers['Authorization'] = 'Bearer ' + r.json()['token']
    return phone, r.json()


def jpeg():
    out = io.BytesIO()
    Image.new('RGB', (320, 240), (90, 120, 150)).save(out, 'JPEG')
    return out.getvalue()


def test_pairing_code_is_single_use_and_returns_a_device_token(app, admin):
    created = admin.post('/api/admin/pairings', json={'name': 'Grandma'}).json()
    assert len(normalize_code(created['code'])) == 8 and created['qr'].endswith('qr.svg')
    qr = admin.get(created['qr'])
    assert qr.status_code == 200 and qr.headers['content-type'].startswith('image/svg')
    with TestClient(app) as phone:
        first = phone.post('/api/pair', json={'code': created['code'].lower(), 'device': 'android-a'})
        assert first.status_code == 200 and first.json()['name'] == 'Grandma'
        again = phone.post('/api/pair', json={'code': created['code'], 'device': 'android-b'})
        assert again.status_code == 401
        assert phone.post('/api/pair', json={'code': 'ZZZZ-ZZZZ', 'device': 'android-c'}).status_code == 401


def test_token_survives_restart_and_is_stored_hashed(app, admin):
    phone, data = pair(app, admin, 'android-restart')
    service = app.state.service
    assert service.db.device_by_token(hash_token(data['token'])) == 'android-restart'
    # A fresh Accounts object (as after a server restart) still recognises the token from MySQL.
    assert Accounts(service.db).device_for(data['token']) == 'android-restart'
    with service.db.connect() as cursor:
        cursor.execute('SELECT token_hash FROM paired_devices')
        assert data['token'] not in json.dumps(cursor.fetchall())


def test_phone_cannot_touch_another_phone(app, admin):
    a, _ = pair(app, admin, 'android-a', 'A')
    b, _ = pair(app, admin, 'android-b', 'B')
    with a, b:
        session = a.post('/api/usb/start?device=android-a').json()['session']
        r = a.post(f'/api/usb/frame?device=android-a&session={session}&lat=33.9&lon=35.5&acc=8',
                   content=jpeg(), headers={'content-type': 'image/jpeg'})
        assert r.status_code == 200
        assert 'android-a' not in b.get('/api/status').json()['devices']
        assert [d['device'] for d in b.get('/api/devices').json()] in ([], ['android-b'])
        for method, url, body in [
            ('post', '/api/usb/start?device=android-a', None),
            ('get', '/api/frames?device=android-a', None),
            ('get', '/api/questions?device=android-a', None),
            ('get', '/api/devices/android-a/assistance', None),
            ('get', '/api/devices/android-a/preview', None),
            ('post', '/api/devices/android-a/stop', None),
            ('get', '/api/rtc/session?device=android-a&session='+'a'*32, None),
            ('post', '/api/rtc/stop?device=android-a&session='+'a'*32, {}),
            ('post', '/api/rtc/offer', {'device':'android-a', 'sdp':'unauthorized', 'type':'offer'}),
            ('delete', '/api/devices/android-a/history', None),
            ('post', '/api/devices/android-a/heartbeat', {}),
            ('post', '/api/ask', {'device': 'android-a', 'question': 'What is here?'}),
        ]:
            response = getattr(b, method)(url, json=body) if body is not None else getattr(b, method)(url)
            assert response.status_code == 403, (url, response.status_code)
        # A's camera session was not taken over.
        r = a.post(f'/api/usb/frame?device=android-a&session={session}', content=jpeg(), headers={'content-type': 'image/jpeg'})
        assert r.status_code == 200


def test_admin_routes_are_admin_only(app, admin):
    phone, _ = pair(app, admin, 'android-x')
    with phone:
        assert phone.get('/api/admin/users').status_code == 403
        assert phone.post('/api/admin/pairings', json={}).status_code == 403
        assert phone.post('/api/import', files={'file': ('a.jpg', jpeg(), 'image/jpeg')}).status_code == 403
    with TestClient(app) as anonymous:
        assert anonymous.get('/api/admin/users').status_code == 401
        assert anonymous.get('/api/ping').json()['app'] == 'worldlens'


def test_revoked_phone_is_rejected_immediately(app, admin):
    phone, _ = pair(app, admin, 'android-lost')
    with phone:
        assert phone.post('/api/devices/android-lost/heartbeat', json={'battery': 50}).status_code == 200
        assert admin.delete('/api/admin/users/android-lost').status_code == 200
        r = phone.post('/api/devices/android-lost/heartbeat', json={})
        assert r.status_code == 401 and 'Pair it again' in r.json()['detail']


def test_users_overview_heartbeat_messages_and_sos(app, admin):
    phone, _ = pair(app, admin, 'android-u', 'Sara')
    with phone:
        assert phone.post('/api/devices/android-u/heartbeat',
                          json={'battery': 42, 'charging': False, 'lat': 33.89, 'lon': 35.5, 'acc': 9}).json()['messages'] == []
        users = {u['device']: u for u in admin.get('/api/admin/users').json()}
        sara = users['android-u']
        assert sara['name'] == 'Sara' and sara['online'] and sara['battery'] == 42
        assert sara['location']['lat'] == 33.89 and sara['sos'] is None

        assert admin.patch('/api/admin/users/android-u', json={'name': 'Sara (test)'}).status_code == 200
        assert admin.post('/api/admin/users/android-u/message', json={'text': 'I am calling you', 'lang': 'en'}).status_code == 200
        delivered = phone.post('/api/devices/android-u/heartbeat', json={}).json()['messages']
        assert [m['text'] for m in delivered] == ['I am calling you']
        assert phone.post('/api/devices/android-u/heartbeat', json={}).json()['messages'] == []

        assert phone.post('/api/devices/android-u/sos', json={'lat': 33.9, 'lon': 35.51}).status_code == 200
        top = admin.get('/api/admin/users').json()[0]
        assert top['device'] == 'android-u' and top['sos']['location']['lon'] == 35.51 and top['name'] == 'Sara (test)'
        assert admin.post('/api/admin/users/android-u/sos/ack').status_code == 200
        acknowledged = phone.post('/api/devices/android-u/heartbeat', json={}).json()
        assert acknowledged['sos_active'] is False and acknowledged['messages'][0]['kind'] == 'sos_ack'


def test_admin_login_lockout_does_not_affect_paired_phones(app, admin):
    phone, _ = pair(app, admin, 'android-ok')
    with TestClient(app) as attacker, phone:
        for _ in range(11):
            attacker.post('/api/login', json={'code': 'wrong'})
        assert phone.post('/api/devices/android-ok/heartbeat', json={}).status_code == 200
