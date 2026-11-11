import asyncio
import socket
import threading
import time
from pathlib import Path

import aioice.ice
import httpx
import numpy as np
import pytest
import uvicorn
from aiortc import (
    RTCPeerConnection,
    RTCConfiguration,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import VideoFrame
from PIL import Image

from server.config import ROOT, Settings
from server.main import create_app


class MemoryDatabase:
    def __init__(self, settings):
        self.frames_by_id = {}
        self.question_history = {}

    def insert_frame(self, frame):
        self.frames_by_id[frame['id']] = dict(frame)

    def enrich_ocr(self, frame_id, ocr, text, embedding):
        frame = self.frames_by_id.get(frame_id)
        if frame:
            frame.update(ocr=ocr, text=text, embedding=embedding)

    def frames(self, device, since=0, until=None, limit=500, *, camera_only=False):
        rows = [
            frame for frame in self.frames_by_id.values()
            if frame['device'] == device and frame['ts'] >= since
            and (until is None or frame['ts'] <= until)
            and (not camera_only or frame['source'] == 'camera')
        ]
        rows.sort(key=lambda frame: (frame['ts'], frame['id']), reverse=True)
        return rows if limit is None else rows[:limit]

    def devices(self):
        return [
            {'device': device, 'frames': len(self.frames(device)), 'last_frame': max(
                (frame['ts'] for frame in self.frames(device)), default=0,
            )}
            for device in {frame['device'] for frame in self.frames_by_id.values()}
        ]

    def log_question(self, device, question, lang, mode, result):
        self.question_history.setdefault(device, []).append({
            'device': device,
            'ts': time.time(),
            'question': question,
            'lang': lang,
            'mode': mode,
            'answer': result['text'],
            'frame_ids': result['frame_ids'],
            'engine': result['engine'],
            'latency_ms': result['latency_ms'],
            'uncertain': result['uncertain'],
        })

    def questions(self, device, limit=50):
        return list(reversed(self.question_history.get(device, [])[-limit:]))

    def purge(self, minutes, max_frames):
        return 0

    def clear_device(self, device):
        for frame_id in [
            key for key, frame in self.frames_by_id.items()
            if frame['device'] == device
        ]:
            del self.frames_by_id[frame_id]
        self.question_history.pop(device, None)

    def frame(self, frame_id):
        return self.frames_by_id.get(frame_id)


class StillImageTrack(VideoStreamTrack):
    def __init__(self, path):
        super().__init__()
        with Image.open(path) as source:
            image = source.convert('RGB')
            image.thumbnail((640, 480))
            self.pixels = np.asarray(image)

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        frame = VideoFrame.from_ndarray(self.pixels, format='rgb24')
        frame.pts = pts
        frame.time_base = time_base
        return frame


def test_two_webrtc_devices_reach_yolo_obstacles_and_separate_histories(
    tmp_path, monkeypatch,
):
    samples = {
        'phone-open': ROOT / 'datasets' / 'scene-samples' / 'door-open.jpg',
        'phone-closed': ROOT / 'datasets' / 'scene-samples' / 'door-closed.jpg',
    }
    if not all(path.is_file() for path in samples.values()):
        pytest.skip('Run scripts/fetch_scene_samples.py to fetch the licensed door samples.')

    from server import main
    monkeypatch.setattr(main, 'Database', MemoryDatabase)
    app = create_app(Settings(
        data_dir=tmp_path,
        token='webrtc-test',
        vision=True,
        semantic=False,
        vlm_base='',
        vlm_model='',
    ))

    monkeypatch.setattr(aioice.ice, 'get_host_addresses', lambda **kwargs: ['127.0.0.1'])
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        app, host='127.0.0.1', port=port, log_level='error',
    ))
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    for _ in range(500):
        if server.started:
            break
        time.sleep(.01)
    assert server.started

    async def run_sessions():
        peers = {}
        async with httpx.AsyncClient(
            base_url=f'http://127.0.0.1:{port}', trust_env=False,
        ) as client:
            assert (await client.post(
                '/api/login', json={'code': 'webrtc-test'},
            )).status_code == 200
            try:
                for device, path in samples.items():
                    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                    peers[device] = peer
                    peer.addTrack(StillImageTrack(path))
                    await peer.setLocalDescription(await peer.createOffer())
                    response = await client.post('/api/rtc/offer', json={
                        'device': device,
                        'sdp': peer.localDescription.sdp,
                        'type': 'offer',
                    })
                    response.raise_for_status()
                    await peer.setRemoteDescription(
                        RTCSessionDescription(**response.json())
                    )

                deadlines = time.monotonic() + 90
                while time.monotonic() < deadlines:
                    service = app.state.service
                    if all(service.status(device)['saved'] for device in samples):
                        if all(
                            service.obstacles.get(device)
                            and service.obstacles[device].event
                            for device in samples
                        ):
                            break
                    await asyncio.sleep(.2)

                service = app.state.service
                for device in samples:
                    status = (await client.get('/api/status')).json()['devices'][device]
                    assert status['received'] > 0
                    assert status['saved'] > 0
                    assert status['detections']
                    assistance = (await client.get(
                        f'/api/devices/{device}/assistance',
                    )).json()
                    assert assistance['state'] == 'active', {'device_status': status, 'assistance': assistance}
                    assert assistance['event']['text']

                for device in samples:
                    result = (await client.post('/api/ask', json={
                        'device': device,
                        'question': 'What is in this view?',
                        'mode': 'recent',
                    })).json()
                    assert result['frame_ids']
                    other = next(name for name in samples if name != device)
                    other_ids = {
                        frame['id'] for frame in service.db.frames(other)
                    }
                    assert not other_ids.intersection(result['frame_ids'])
                    history = (await client.get(
                        '/api/questions', params={'device': device},
                    )).json()
                    assert len(history) == 1
                    assert history[0]['frame_ids'] == result['frame_ids']
            finally:
                for peer in peers.values():
                    await peer.close()

    try:
        asyncio.run(run_sessions())
    finally:
        server.should_exit = True
        server_thread.join(timeout=10)
