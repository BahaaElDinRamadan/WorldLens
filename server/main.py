"""World Lens: authenticated WebRTC ingest, retained visual memory and dashboard."""
import asyncio
import collections
from types import SimpleNamespace
import re
from contextlib import asynccontextmanager, suppress
import io
import logging
from pathlib import Path
import json
import os
import secrets
import time
import uuid
from weakref import WeakValueDictionary
from typing import Literal
from urllib.parse import urlparse

from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer
from aiortc.mediastreams import MediaStreamError
from fastapi import FastAPI, APIRouter, Depends, HTTPException, Request, Response, UploadFile, File, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.formparsers import MultiPartParser, MultiPartException
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import ROOT, Settings
from .database import Database
from .analysis import Analyzer
from .obstacles import HAZARD_PRIORITY
from concurrent.futures import ThreadPoolExecutor
from .depth import reliable_objects, CLOSEST_Q, DepthEstimator, wants_distance, select_objects, distance_reply, needs_clarification, CENTER_Q, wants_door_state, door_reply, DOOR_LABELS, DOOR_CHECK_PROMPT, combine_door, door_state_reply
from .privacy import get_privacy, FacePrivacy, PrivacyError, ProtectedImage
from .preview import LivePreview, RawImage
from .streaming import IncomingRate, frame_metadata, validate_metadata
from .clocks import wants_clock
from .assistant import Assistant, SAFETY_Q, IDENTITY_Q, UNCERTAIN, policy_reply, wants_text, _request_vision as request_vision
from . import imaging, retrieval, guidance
from .obstacles import ObstacleTracker, spatialize
from .accounts import Accounts, Principal, Advertiser, pairing_payload, qr_svg, normalize_code

log = logging.getLogger('worldlens')
DEVICE_PATTERN = r'^[A-Za-z0-9_-]{1,64}$'
MAX_ACTIVE_DEVICES = 6
LIVE_DETECTION_MAX_AGE_SECONDS = 3
DEPTH_HISTORY = 10  # covers LIVE_DETECTION_MAX_AGE_SECONDS at the GPU analysis rate
# Visual memory keeps at most one analysed frame per this interval, whatever the analysis rate.
PERSIST_INTERVAL_SECONDS = 1.0
WRITING_SCAN_SECONDS = 1.0      # text-detector scan at most this often per camera (CPU, ~30 ms)
WRITING_COOLDOWN_SECONDS = 30   # "Writing ahead" is not repeated for the same side within this
WRITING_RECHECK_SECONDS = 3     # a candidate rejected by confirmation is retried at most this often
BUILD = '2026-11-14-r3'  # reported in every answer so a stale server process is obvious
Image.MAX_IMAGE_PIXELS = 16_000_000


def service_port():
    return int(os.getenv('WORLDLENS_PORT', '8000'))

class MemoryImageParser(MultiPartParser):
    # The bounded request is smaller than the spool threshold: no raw image spills to disk.
    spool_max_size = 9 * 1024 * 1024 + 1
    max_file_size = spool_max_size  # Compatibility with the older parser attribute.


async def read_image_upload(request):
    async def bounded_stream():
        count = 0
        async for chunk in request.stream():
            count += len(chunk)
            if count > 9 * 1024 * 1024:
                raise MultiPartException('Image upload exceeds 9 MB including multipart headers.')
            yield chunk
    try:
        form = await MemoryImageParser(
            request.headers, bounded_stream(), max_files=1, max_fields=0,
            max_part_size=8*1024*1024,
        ).parse()
    except MultiPartException as exc:
        raise HTTPException(413, 'Upload one image of at most 8 MB.') from exc
    try:
        file = form.get('file')
        if not isinstance(file, StarletteUploadFile):
            raise HTTPException(422, 'An image file is required.')
        raw = await file.read(8*1024*1024+1)
        if len(raw) > 8*1024*1024:
            raise HTTPException(413, 'Maximum image size: 8 MB.')
        return raw
    finally:
        await form.close()


class Offer(BaseModel):
    device: str = Field(pattern=DEVICE_PATTERN)
    sdp: str = Field(min_length=1,max_length=100000)
    type: Literal['offer']
    session: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')
    previous: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')
    owner: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')
    sequence: int | None = Field(default=None, ge=1, le=2**63-1)

class Question(BaseModel):
    device: str = Field(pattern=DEVICE_PATTERN)
    question: str = Field(min_length=1,max_length=1000)
    lang: Literal['en','fr','ar'] = 'en'
    mode: Literal['live','recent','search'] = 'live'
    understanding: Literal['auto','fast','detailed'] = 'auto'
    since: float | None = Field(default=None,ge=0)
    until: float | None = Field(default=None,ge=0)

class Login(BaseModel):
    code: str = Field(max_length=256)

class Pair(BaseModel):
    code: str = Field(min_length=4, max_length=32)
    device: str = Field(pattern=DEVICE_PATTERN)
    name: str = Field(default='', max_length=80)
    platform: str = Field(default='android', max_length=32)

class PairingRequest(BaseModel):
    name: str = Field(default='', max_length=80)

class Rename(BaseModel):
    name: str = Field(min_length=1, max_length=80)

class AdminMessage(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    lang: Literal['en','fr','ar'] = 'en'

class Heartbeat(BaseModel):
    battery: int | None = Field(default=None, ge=0, le=100)
    charging: bool | None = None
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    acc: float | None = Field(default=None, ge=0, le=100_000)
    fix_age: float = Field(default=0, ge=0, le=600)
    network: str = Field(default='', max_length=16)

class Sos(BaseModel):
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    acc: float | None = Field(default=None, ge=0, le=100_000)
    fix_age: float = Field(default=0, ge=0, le=600)

@asynccontextmanager
async def _conditional_lock(lock, enabled):
    if enabled:
        async with lock:
            yield
    else:
        yield

class Service:
    def __init__(self, settings):
        self.settings = settings
        settings.prepare()
        self.db = Database(settings)
        self.analyzer = Analyzer(settings)
        self.assistant = Assistant(settings)
        self.depth = DepthEstimator(settings)
        self.depth_frames = {}
        self.depth_history = {}  # last few analysed frames per device, newest last
        self.latest = {}  # Raw images/bytes remain local and in memory only.
        self.shared_latest = {}  # Only successfully face-filtered JPEGs.
        self.previews = {}
        self.preview_conditions = {}
        self.privacy = get_privacy(str(settings.face_model))
        self.privacy_queue = asyncio.Queue(maxsize=MAX_ACTIVE_DEVICES)
        self.privacy_queued = set()
        self.privacy_pending = {}
        self.obstacles = {}
        self.devices = {}
        self.peers = {}
        self.usb_sessions = {}
        self.rtc_sessions = {}
        self.camera_claims = {}
        self.camera_locks = WeakValueDictionary()
        self.peer_tasks = {}
        self.incoming_rates = {}
        self.network_samples = {}
        self.receive_tasks = set()
        self.queue = asyncio.Queue(maxsize=MAX_ACTIVE_DEVICES)
        self.pending = set()
        self.queued = set()
        self.pending_samples = {}
        self.memory_queue = asyncio.Queue(maxsize=2)
        self.ocr_sampled = {}
        self.previous = {}
        self.saved_at = {}
        self.generation = {}
        self.work_lock = asyncio.Lock()
        self.ask_lock = asyncio.Lock()
        self.ready = False
        self.login_attempts = {}
        self.pair_attempts = {}
        self.sessions = {}
        self.accounts = Accounts(self.db)
        self.outbox = {}  # device -> admin messages waiting to be spoken on the phone
        # Writing alerts: one background check at a time, never blocking detection (server/writing.py).
        self.writing = {}  # device -> {'busy': bool, 'scanned': ts, 'checked': {side: ts}, 'spoken': {side: ts}}
        self.writing_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='writing-check')
        self.text_spotter = None

    def check_writing(self, device, image, ts, generation):
        """Say "Writing <side>. Ask me to read it." when legible writing comes into view."""
        state = self.writing.setdefault(device, {'busy': False, 'scanned': 0, 'checked': {}, 'spoken': {}})
        tracker = self.obstacles.get(device)
        if state['busy'] or tracker is None or ts-state['scanned'] < WRITING_SCAN_SECONDS:
            return
        if self.ask_lock.locked():
            return  # a question is being answered: do not compete with it for the image model
        state['busy'] = True
        state['scanned'] = ts

        def run():
            try:
                from .writing import TextSpotter, confirm, side_of
                if self.text_spotter is None:
                    self.text_spotter = TextSpotter()
                box = self.text_spotter.find(image)
                if box is None:
                    return
                side = side_of(box, image.width)
                now = time.time()
                if (now-state['spoken'].get(side, -1e9) < WRITING_COOLDOWN_SECONDS
                        or now-state['checked'].get(side, -1e9) < WRITING_RECHECK_SECONDS):
                    return
                state['checked'][side] = now
                if not confirm(image.crop(box), self.settings, self.analyzer.languages):
                    return
                if self.generation.get(device, 0) != generation:
                    return
                now = time.time()
                state['spoken'][side] = now
                tracker.sequence += 1
                tracker.last_alert = now
                tracker.event = dict(id=tracker.sequence, ts=now, text=f'Writing {side}. Ask me to read it.',
                                     urgent=False, kind='writing', label='writing')
                log.info('Writing alert: device=%s side=%s', device, side)
            except Exception:
                log.exception('Writing check failed')
            finally:
                state['busy'] = False
        self.writing_pool.submit(run)

    def set_location(self, device, lat, lon, acc, fix_age):
        if lat is None or lon is None:
            return
        # Kept in memory only (never written to MySQL) and expired with the retention window.
        self.status(device)['location'] = {'lat': round(lat, 6), 'lon': round(lon, 6),
                                           'accuracy': None if acc is None else round(acc, 1),
                                           'fix_ts': time.time()-fix_age}

    def status(self, device):
        return self.devices.setdefault(device, {'state':'idle','received':0,'saved':0,'dropped':0,'last_seen':0,'quality':'waiting','analysis_ms':None})

    def camera_lock(self, device):
        return self.camera_locks.setdefault(device, asyncio.Lock())

    def camera_session(self, device):
        return self.rtc_sessions.get(device) or self.usb_sessions.get(device)

    def check_previous(self, device, previous, owner=None, sequence=None):
        if (owner is None) != (sequence is None):
            raise HTTPException(422, 'Camera owner and attempt sequence must be supplied together.')
        current = self.camera_session(device)
        claim = self.camera_claims.get(device)
        if owner and claim and claim[0] == owner:
            if sequence <= claim[1]:
                raise HTTPException(409, 'Obsolete camera attempt was superseded.')
            # A timed-out POST may or may not have arrived. A newer attempt by
            # this same capture owner can safely replace either resulting lease.
            return
        if previous and ((current and previous != current) or (owner and claim and owner != claim[0])):
            raise HTTPException(409, 'Camera ownership changed. Stop and restart this camera.')

    def received_frame(self, device, now, size=0):
        st = self.status(device)
        st.update(state='live', last_seen=now, received=st['received']+1)
        self.incoming_rates.setdefault(device, IncomingRate()).add(size)

    async def stream_diagnostics(self, device):
        st = self.status(device)
        now = time.time()
        age = max(0, now-st['last_seen']) if st.get('received') and st.get('last_seen') else None
        cached = self.shared_latest.get(device)
        result = dict(self.incoming_rates.get(device, IncomingRate()).diagnostics(),
                      transport=st.get('transport', 'disconnected'),
                      connection=('reconnecting' if st['state'] in ('connecting', 'disconnected') else
                                  'disconnected' if st['state'] in ('idle', 'stopped', 'failed', 'closed') else
                                  'stale' if age is None or age > 5 else 'live'),
                      incoming_frame_age_ms=None if age is None else round(age*1000, 1),
                      protected_frame_age_ms=None if not cached else round(max(0, now-cached[1])*1000, 1),
                      bitrate_bps=None, packet_loss_percent=None, jitter_ms=None,
                      end_to_end_latency_ms=None)
        pc = self.peers.get(device)
        if pc:
            report = await pc.getStats()
            inbound = [v for v in report.values() if v.type == 'inbound-rtp' and v.kind == 'video']
            if inbound:
                received, lost = sum(v.packetsReceived for v in inbound), sum(max(0, v.packetsLost) for v in inbound)
                result.update(packets_received=received, packets_lost=lost,
                              packet_loss_percent=round(100*lost/(received+lost), 2) if received+lost else 0,
                              packet_loss_scope='session cumulative',
                              jitter_ms=round(max(v.jitter for v in inbound)/90, 2))
            transports = [v for v in report.values() if v.type == 'transport']
            if transports:
                total = sum(v.bytesReceived for v in transports)
                tick = time.monotonic()
                prior = self.network_samples.get(device)
                result['bitrate_bps'] = prior[2] if prior else None
                if prior and tick-prior[0] >= .25:
                    result['bitrate_bps'] = round(max(0, total-prior[1])*8/(tick-prior[0]))
                if not prior or tick-prior[0] >= .25:
                    self.network_samples[device] = tick, total, result['bitrate_bps']
                result['bitrate_scope'] = 'peer transport, including protocol overhead'
        elif st.get('transport') == 'HTTP fallback':
            result['bitrate_bps'] = result['http_bitrate_bps']
            result['bitrate_scope'] = 'JPEG request payload'
        return result

    def analysis_interval(self):
        """Seconds between live detector samples per camera.

        ANALYSIS_INTERVAL_SECONDS overrides. Default: 1/3 s on a GPU, where YOLO-World takes a few
        tens of milliseconds, so an obstacle is confirmed (two sightings) in under a second; 1 s on a CPU.
        """
        if self.settings.analysis_interval is not None:
            return self.settings.analysis_interval
        return 1/3 if getattr(self.analyzer, 'device', None) == 'cuda' else 1.0

    def current_detection_snapshot(self, device, now=None):
        now = time.time() if now is None else now
        st = self.devices.get(device, {})
        snapshot = st.get('detector_snapshot')
        detector_status = self.analyzer.status.get('objects', '')
        if (
            detector_status.startswith(('unavailable', 'disabled', 'detection error'))
            or st.get('state') not in ('live', 'connected')
            or now - st.get('last_seen', 0) > 5
            or st.get('quality') in ('blur', 'exposure', 'analysis error')
            or not snapshot
            or snapshot.get('quality') != 'accepted'
            or snapshot.get('generation') != self.generation.get(device, 0)
            or not 0 <= now - snapshot['ts'] <= LIVE_DETECTION_MAX_AGE_SECONDS
        ):
            return None
        return snapshot

    def process(self, device, image, ts, source, force=False, pose=None, generation=None):
        st = self.status(device)
        quality, brightness, sig, reason = imaging.inspect(image)
        st['quality'] = reason
        if reason != 'accepted' and not force:
            st['rejected_frames'] = st.get('rejected_frames', 0) + 1
            st['rejected_reason'] = reason
            return None
        # Camera frames are always detected (live alerts need every sample); for them the duplicate
        # rule is enforced by the PERSIST_INTERVAL_SECONDS storage gate below instead.
        if source != 'camera' and not force and not imaging.changed(sig,self.previous.get(device)) and ts-self.saved_at.get(device,0)<1:
            st['quality'] = 'unchanged'
            st['duplicate_frames'] = st.get('duplicate_frames', 0) + 1
            return None
        st.pop('rejected_reason', None)
        processed, enhanced = imaging.enhance(image,brightness)
        ocr, objects, text, embedding = self.analyzer.analyze(processed, fast=True) if source == 'camera' else self.analyzer.analyze(processed)
        detector_status = self.analyzer.status.get('objects', '')
        if detector_status.startswith(('unavailable', 'disabled', 'detection error')):
            st['quality'] = 'analysis error'
        spatialize(objects, processed.size)
        if source == 'camera':
            st['detections'] = objects[:8]
            st['last_detection_at'] = ts
            for obj in objects:
                if pose:
                    obj['view_heading'], obj['pose_session'] = pose
            self.obstacles.setdefault(device, ObstacleTracker()).update(objects, ts)
            self.check_writing(device, processed, ts,
                               self.generation.get(device, 0) if generation is None else generation)
            guide = st.get('object_guide')
            if guide and pose:
                matches = [o for o in objects if o['label']==guide['target']]
                if matches:
                    found = max(matches, key=lambda o:o['area_ratio'])
                    guide.update(heading=pose[0], side=found['position'])
                    if found['position']=='center' and ts < guide['expires']:
                        tracker = self.obstacles[device]
                        tracker.sequence += 1
                        tracker.event = dict(id=tracker.sequence, ts=ts, text=f"{guide['target'].capitalize()} ahead.", urgent=False, kind='guidance')
                        st.pop('object_guide', None)
            st['detector_snapshot'] = {
                'ts': ts,
                'objects': [dict(obj) for obj in objects[:8]],
                'quality': st['quality'],
                'generation': (
                    self.generation.get(device, 0)
                    if generation is None else generation
                ),
            }
            self.depth_frames[device] = {
                'ts': ts, 'generation': self.generation.get(device, 0) if generation is None else generation,
                'image': processed.copy(), 'objects': [dict(obj) for obj in objects],
            }
            # YOLO-World confidence flickers: a chair seen in the previous frame is often missing from
            # the newest one. Keep a few recent frames so a question can use the freshest frame that
            # actually contains the object (each frame keeps its own image and boxes together).
            self.depth_history.setdefault(device, collections.deque(maxlen=DEPTH_HISTORY)).append(self.depth_frames[device])
            st['analyzed_at'] = ts
            # Live alerts may analyse several frames a second; visual memory still keeps at most
            # one frame per PERSIST_INTERVAL_SECONDS so storage and OCR load do not grow with it.
            if not force and ts-self.saved_at.get(device, 0) < PERSIST_INTERVAL_SECONDS:
                return None
        frame_id = uuid.uuid4().hex
        path = self.settings.data_dir/'frames'/f'{frame_id}.jpg'
        f = {'id':frame_id,'device':device,'ts':ts,'path':str(path),'ocr':ocr,'objects':objects,
             'quality':round(quality,2),'brightness':round(brightness,2),'enhanced':enhanced,
             'text':text,'embedding':embedding,'source':source,'_image':processed}
        if image.info.get('worldlens_frame'):
            f['capture'] = dict(image.info['worldlens_frame'])
        self.previous[device] = sig
        self.saved_at[device] = ts
        return f

    def depth_candidate(self, data, generation, now):
        """Freshest analysed frame from this camera session that contains the asked-about object."""
        frames = list(self.depth_history.get(data.device, ()))
        current = self.depth_frames.get(data.device)
        if current is not None and all(f['ts'] != current['ts'] for f in frames):
            frames.append(current)
        fresh = [f for f in frames
                 if f['generation'] == generation
                 and 0 <= now - f['ts'] <= LIVE_DETECTION_MAX_AGE_SECONDS
                 and (data.since is None or f['ts'] >= data.since)
                 and (data.until is None or f['ts'] <= data.until)]
        matching = [f for f in fresh if select_objects(data.question, f['objects'])]
        return max(matching, key=lambda f: f['ts']) if matching else None, len(frames), len(fresh)

    def measurement_current(self, device, generation, captured_at, max_age=None):
        now = time.time()
        st = self.devices.get(device, {})
        return (self.generation.get(device, 0) == generation
                and st.get('state') in ('live', 'connected')
                and 0 <= now-st.get('last_seen', 0) <= 5
                and st.get('quality') not in ('blur', 'exposure', 'analysis error')
                and 0 <= now-captured_at <= (max_age or self.settings.depth_answer_max_age))

    def detailed_frame(self, data, generation):
        # No frame/box borrowing: raw RGB is captured once, then protected by the
        # evidence worker before localization, cropping or sending to any model.
        pair = self.latest.get(data.device)
        if not pair or not self.measurement_current(data.device, generation, pair[1], 3):
            return None
        raw, ts = pair
        if (data.since is not None and ts < data.since) or (data.until is not None and ts > data.until):
            return None
        aligned = next((f for f in list(self.depth_history.get(data.device, ()))
                        if f['generation'] == generation and f['ts'] == ts), {})
        frame = dict(id=f'{data.device}:{generation}:{ts:.9f}', device=data.device,
                     generation=generation, ts=ts, objects=aligned.get('objects', []), ocr='')
        if isinstance(raw, RawImage):
            frame['_image_rgb'] = raw.image
        else:
            frame['_image_bytes'] = raw
        return frame

    async def answer_distance(self, data):
        generation = self.generation.get(data.device, 0)
        started = time.time()
        snapshot = self.current_detection_snapshot(data.device)
        frame, held, fresh = (None, 0, 0)
        if data.mode == 'live' and snapshot:
            frame, held, fresh = self.depth_candidate(data, generation, started)
        # Never attach an old depth map to boxes from another frame or camera session.
        if data.mode != 'live' or not snapshot or not frame:
            reason = ('not a live question' if data.mode != 'live' else 'no current detection snapshot (stale, blurred, disconnected or new session)' if not snapshot
                      else f'the asked-about object is not in any of the {fresh} fresh frames ({held} held)')
            log.info('Distance unavailable: device=%s question=%r reason=%s', data.device, data.question[:80], reason)
            measurement = {'error': 'no current aligned camera detection'}
        else:
            objects = reliable_objects(select_objects(data.question, frame['objects']))
            if needs_clarification(data.question, objects):
                measurement = {'error': 'ambiguous object reference'}
            else:
                measurement = await asyncio.to_thread(
                    self.depth.estimate, data.device, generation, frame['image'], objects, frame['ts'])
                if (not self.measurement_current(data.device, generation, frame['ts'])
                        or measurement.get('captured_at', frame['ts']) != frame['ts']):
                    measurement = {'error': 'camera changed or measurement expired'}
                elif not measurement.get('error'):
                    measurement.update(device=data.device, generation=generation, captured_at=frame['ts'])
                    if data.understanding == 'detailed' and hasattr(self.assistant, 'confirm_distance'):
                        # An optional visual confirmation never supplies spoken numeric values.
                        evidence = dict(_image_rgb=frame['image'], ts=frame['ts'], objects=objects)
                        measurement['gemma_confirmed'] = await asyncio.to_thread(
                            self.assistant.confirm_distance, data.question, evidence, measurement)
                        if not self.measurement_current(data.device, generation, frame['ts']):
                            measurement = {'error': 'camera changed or measurement expired'}
        return distance_reply(data.question, measurement, data.lang), generation

    async def safety_distances(self, device, generation, snapshot):
        """Metric distances for hazards in the exact frame the safety answer describes, or []."""
        if not (self.settings.depth_enabled and self.depth.status.startswith('ready')):
            log.info('Safety distance unavailable: depth model not ready (%s)', self.depth.status)
            return []
        frame = next((f for f in reversed(self.depth_history.get(device, ()))
                      if f['ts'] == snapshot['ts'] and f['generation'] == generation), None)
        if frame is None:
            log.info('Safety distance unavailable: detection frame no longer held')
            return []
        wanted = [o for o in frame['objects'] if o['label'] in HAZARD_PRIORITY][:6]
        if not wanted:
            return []
        try:
            measurement = await asyncio.wait_for(asyncio.to_thread(
                self.depth.estimate, device, generation, frame['image'], wanted, frame['ts']), 3.0)
        except asyncio.TimeoutError:
            log.info('Safety distance rejected: depth did not finish within 3 s; answering without it')
            return []
        current = self.devices.get(device, {})
        if measurement.get('error') or not self.measurement_current(device, generation, frame['ts']):
            log.info('Safety distance rejected: %s', measurement.get('error') or 'camera session changed')
            return []
        log.info('Safety distance available: %s', [(o['label'], o.get('distance_m')) for o in measurement.get('objects', [])])
        return measurement.get('objects', [])

    async def answer_door(self, data):
        """Door open/closed from depth geometry: fast, local, and never queued behind Gemma."""
        generation = self.generation.get(data.device, 0)
        now = time.time()
        snapshot = self.current_detection_snapshot(data.device, now)
        if not snapshot:
            log.info('Door state unavailable: device=%s no current detection snapshot', data.device)
            return door_reply(data.question, {'error': 'no current detection'}, data.lang, found=True), generation
        frames = list(self.depth_history.get(data.device, ()))
        current = self.depth_frames.get(data.device)
        if current is not None and all(f['ts'] != current['ts'] for f in frames):
            frames.append(current)
        fresh = [f for f in frames if f['generation'] == generation and 0 <= now-f['ts'] <= LIVE_DETECTION_MAX_AGE_SECONDS]
        with_door = [f for f in fresh if any(o['label'] in DOOR_LABELS for o in f['objects'])]
        if not with_door:
            log.info('Door state: no door in %d fresh frames', len(fresh))
            return door_reply(data.question, None, data.lang, found=False), generation
        frame = max(with_door, key=lambda f: f['ts'])
        doors = [o for o in frame['objects'] if o['label'] in DOOR_LABELS]
        measurement = await asyncio.to_thread(self.depth.estimate, data.device, generation, frame['image'], doors, frame['ts'], 'door')
        current_state = self.devices.get(data.device, {})
        if generation != self.generation.get(data.device, 0) or current_state.get('state') not in ('live', 'connected'):
            measurement = {'error': 'camera session changed'}
        reply = door_reply(data.question, measurement, data.lang)
        # Depth alone is decisive only for a real opening (space far behind the door). Wardrobe and cupboard
        # doors, a leaf ajar, or a flat leaf beside an opening need the image itself: ask the vision model.
        if reply['door_state'] not in ('open', 'partially open') and self.settings.vlm_base and self.settings.vlm_model:
            def jpeg(image):
                out = io.BytesIO()
                image.save(out, 'JPEG', quality=85)
                return out.getvalue()
            observed = None
            try:
                evidence = {'ts': frame['ts'], 'objects': frame['objects'], '_image_bytes': await asyncio.to_thread(jpeg, frame['image'])}
                observed = await asyncio.to_thread(request_vision, self.settings, data.question, [evidence], DOOR_CHECK_PROMPT, 200)
            except Exception:
                log.warning('Door image check failed', exc_info=True)
            depth_state = {'unknown': 'uncertain'}.get(reply['door_state'], reply['door_state'])
            state, why = combine_door(depth_state, observed if isinstance(observed, dict) else None)
            if state != 'uncertain' or observed:
                reply = door_state_reply(state, f"{why}; depth: {reply['door_evidence']}", reply['door_metrics'], data.lang,
                                         'YOLO-World + Gemma image check + depth geometry',
                                         'Judged from the camera image and depth. Doors can be glass, locked or partly open.')
        log.info('Door state: device=%s state=%s evidence=%s metrics=%s', data.device, reply['door_state'], reply['door_evidence'], reply['door_metrics'])
        return reply, generation

    def queue_privacy(self, frame, generation):
        device = frame['device']
        if device not in self.privacy_queued and self.privacy_queue.full():
            self.status(device)['privacy_dropped'] = self.status(device).get('privacy_dropped', 0) + 1
            return
        self.privacy_pending[device] = (frame, generation)
        if device not in self.privacy_queued:
            self.privacy_queued.add(device)
            self.privacy_queue.put_nowait(device)

    def store_protected(self, frame, protected, generation):
        if not isinstance(protected, ProtectedImage):
            raise PrivacyError('Unverified image cannot be stored')
        device = frame['device']
        if generation != self.generation.get(device, 0):
            return None
        record = {key: value for key, value in frame.items() if not key.startswith('_')}
        path = Path(record['path'])
        path.write_bytes(protected.jpeg)
        try:
            self.db.insert_frame(record)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        st = self.status(device)
        st.update(storage_privacy='ready')
        st.pop('storage_error', None)
        if frame['source'] != 'camera' and device not in self.previews:
            # Dataset imports retain their existing protected-image behavior.
            # Camera persistence must never publish over the live preview.
            self.shared_latest[device] = (protected.jpeg, frame['ts'])
            st.update(privacy='ready', privacy_ms=protected.elapsed_ms, faces_blurred=len(protected.boxes))
            st.pop('privacy_error', None)
        st['saved'] += 1
        return record

    async def privacy_worker(self):
        try:
            await asyncio.to_thread(self.privacy.warmup)
        except PrivacyError:
            log.warning('Face privacy unavailable; image storage and sharing are blocked.')
        while True:
            device = await self.privacy_queue.get()
            self.privacy_queued.discard(device)
            job = self.privacy_pending.pop(device, None)
            try:
                if job is None:
                    continue
                frame, generation = job
                if generation != self.generation.get(device, 0):
                    continue
                # Face inference never holds work_lock or the YOLO detector lock.
                protected = await asyncio.to_thread(self.privacy.protect, frame['_image'])
                async with self.work_lock:
                    stored = await asyncio.to_thread(self.store_protected, frame, protected, generation)
                if (stored and (self.analyzer.languages or self.analyzer.encoder)
                        and frame['ts']-self.ocr_sampled.get(device, 0) >= 8
                        and not self.memory_queue.full()):
                    self.memory_queue.put_nowait((stored, frame['_image'], generation))
                    self.ocr_sampled[device] = frame['ts']
            except Exception:
                self.status(device).update(storage_privacy='blocked', storage_error='Image filtering/storage failed.')
                log.warning('Image persistence blocked for device %s.', device)
            finally:
                self.privacy_queue.task_done()

    async def worker(self):
        await asyncio.to_thread(self.analyzer.warmup)
        self.ready = True
        while True:
            device = await self.queue.get()
            self.queued.discard(device)
            try:
                sample = self.pending_samples.pop(device, None)
                if sample is not None:
                    image, ts, generation, pose = sample
                    if generation == self.generation.get(device,0):
                        async with self.work_lock:
                            start = time.perf_counter()
                            frame = await asyncio.to_thread(
                                self.process,device,image,ts,'camera',False,pose,generation,
                            )
                            if frame:
                                self.queue_privacy(frame, generation)
                            self.status(device)['analysis_ms'] = round((time.perf_counter()-start)*1000)
            except Exception:
                log.exception('Frame analysis failed')
                self.status(device)['quality'] = 'analysis error'
            finally:
                if device in self.pending_samples:
                    if not self.queue.full():
                        self.queued.add(device)
                        self.queue.put_nowait(device)
                    else:
                        self.pending_samples.pop(device, None)
                        self.status(device)['dropped'] += 1
                        self.status(device)['queue_dropped'] = self.status(device).get('queue_dropped',0)+1
                        self.pending.discard(device)
                else:
                    self.pending.discard(device)
                self.queue.task_done()

    async def memory_worker(self):
        # OCR is a separate bounded, best-effort lane; it never holds the detector lock.
        from .ocr import read_label
        while True:
            frame,image,generation = await self.memory_queue.get()
            try:
                ocr = await asyncio.to_thread(read_label,image,self.analyzer.languages)
                self.analyzer.status['ocr'] = ocr['status']
                labels = ' '.join(o['label'] for o in frame['objects'])
                text = ' '.join(part for part in (ocr['text'],labels) if part)
                if not text:
                    continue
                embedding = await asyncio.to_thread(self.analyzer.encode,text)
                async with self.work_lock:
                    if generation == self.generation.get(frame['device'],0):
                        await asyncio.to_thread(self.db.enrich_ocr,frame['id'],ocr['text'],text,embedding)
            except Exception:
                log.exception('Background OCR failed')
            finally:
                self.memory_queue.task_done()

    async def retain(self):
        while True:
            async with self.work_lock:
                await asyncio.to_thread(self.db.purge,self.settings.keep_minutes,self.settings.max_frames)
            now = time.time()
            for device, value in list(self.latest.items()):
                if now-value[1]>15:
                    self.latest.pop(device,None)
            for device, frame in list(self.depth_frames.items()):
                if now-frame['ts']>15:
                    self.depth_frames.pop(device, None)
                    self.depth_history.pop(device, None)
            for device, value in list(self.shared_latest.items()):
                if now-value[1]>15:
                    self.shared_latest.pop(device, None)
            for st in self.devices.values():
                fix = st.get('location')
                if fix and now-fix['fix_ts'] > self.settings.keep_minutes*60:
                    st.pop('location', None)
            for key, expires in list(self.sessions.items()):
                if expires<now:
                    self.sessions.pop(key,None)
            for device, st in list(self.devices.items()):
                activity = max(st.get('last_seen', 0), st.get('session_started_at', 0))
                if device in self.usb_sessions and now-activity > 15:
                    await self.stop_peer(device)
                if device not in self.peers and device not in self.usb_sessions and now-max(activity, st.get('heartbeat', 0))>self.settings.keep_minutes*60:
                    self.devices.pop(device,None)
                    self.camera_claims.pop(device, None)
                    self.preview_conditions.pop(device, None)
                    self.previous.pop(device,None)
                    self.saved_at.pop(device,None)
            await asyncio.sleep(30)

    def preview_condition(self, device):
        condition = self.preview_conditions.get(device)
        if condition is None:
            condition = self.preview_conditions[device] = asyncio.Condition()
        return condition

    def preview_diagnostics(self, device):
        preview = self.previews.get(device)
        return preview.diagnostics() if preview else {}

    def live_preview(self, device):
        generation = self.generation.get(device, 0)
        preview = self.previews.get(device)
        if preview is not None:
            return preview

        def current():
            return (not preview.closed and self.previews.get(device) is preview
                    and self.generation.get(device, 0) == generation)

        def on_image(image, received_at):
            if not current():
                return
            # The same read-only RGB image fans out to preview and the existing
            # analysis sampler. Raw evidence JPEG encoding is deferred until asked.
            self.latest[device] = (RawImage(image), received_at)
            if received_at - preview.sampled_at >= self.analysis_interval() and self.ready:
                preview.sampled_at = received_at
                try:
                    capture = image.info.get('worldlens_frame', {})
                    pose = (capture['heading'], capture['session']) if capture.get('heading') is not None else None
                    self.sample(device, image, received_at, pose)
                except Exception:
                    log.exception('Analysis sample enqueue failed for device %s.', device)

        async def on_protected(protected, received_at):
            if not current():
                return
            async with self.preview_condition(device):
                if not current():
                    return
                self.shared_latest[device] = (protected.jpeg, received_at)
                st = self.status(device)
                st.update(privacy='ready', privacy_ms=protected.elapsed_ms,
                          faces_blurred=len(protected.boxes), preview_at=received_at)
                st.pop('privacy_error', None)
                self.preview_condition(device).notify_all()

        async def on_error():
            if not current():
                return
            async with self.preview_condition(device):
                self.shared_latest.pop(device, None)
                st = self.status(device)
                if st.get('privacy') != 'blocked':
                    log.warning('Live preview face filtering failed for device %s.', device)
                st.update(privacy='blocked', privacy_error='Live image filtering failed; preview withheld.')
                self.preview_condition(device).notify_all()

        # A separate engine/lock per camera prevents evidence filtering or another
        # camera's slow filter from holding up this live preview.
        preview = LivePreview(
            device, generation, FacePrivacy(self.privacy.model_path),
            self.settings.preview_max_fps, on_image, on_protected, on_error,
        )
        self.previews[device] = preview
        return preview

    def sample(self, device, image, now, pose=None):
        if not self.ready:
            return
        generation = self.generation.get(device, 0)
        if device in self.pending:
            self.pending_samples[device] = (image, now, generation, pose)
            self.status(device)['dropped'] += 1
            self.status(device)['coalesced_frames'] = self.status(device).get('coalesced_frames',0)+1
            return
        if self.queue.full():
            self.status(device)['dropped'] += 1
            self.status(device)['queue_dropped'] = self.status(device).get('queue_dropped',0)+1
            return
        self.pending.add(device)
        self.queued.add(device)
        self.pending_samples[device] = (image, now, generation, pose)
        self.queue.put_nowait(device)

    async def receive(self, device, track, pc):
        # A delayed track task from a replaced peer must not acquire or close
        # the current session's preview workers.
        if self.peers.get(device) is not pc:
            return
        st = self.status(device)
        preview = self.live_preview(device)
        try:
            while True:
                # Drain decoded frames continuously. Never await image conversion,
                # face filtering, inference, disk I/O, or a network viewer here.
                frame = await track.recv()
                if self.peers.get(device) is not pc:
                    break
                now = time.time()
                self.received_frame(device, now)
                st.pop('stream_error', None)
                metadata = frame_metadata(frame, self.rtc_sessions.get(device))
                if metadata:
                    st['capture'] = metadata
                    st['metadata_received'] = st.get('metadata_received', 0)+1
                    st['heading'] = metadata.get('heading')
                    self.set_location(device, metadata.get('lat'), metadata.get('lon'), metadata.get('acc'), metadata.get('fix_age', 0))
                elif self.rtc_sessions.get(device):
                    st.pop('capture', None)
                    st.pop('heading', None)
                    st['metadata_missing'] = st.get('metadata_missing', 0)+1
                preview.submit_frame(frame, now, metadata)
        except MediaStreamError:
            if self.peers.get(device) is pc:
                st['stream_error'] = 'Video track ended.'
        except asyncio.CancelledError:
            pass
        except Exception:
            st['stream_error'] = 'Video frame reception failed.'
            log.exception('Video receive error')
        finally:
            await preview.close()
            if self.previews.get(device) is preview:
                self.previews.pop(device, None)
            if self.peers.get(device) is pc:
                st['state'] = 'stopped'
                self.latest.pop(device, None)
                self.shared_latest.pop(device, None)

    async def stop_peer(self, device, expected=None):
        if expected is not None and expected is not self.peers.get(device) and expected != self.camera_session(device):
            return
        self.rtc_sessions.pop(device, None)
        self.incoming_rates.pop(device, None)
        self.network_samples.pop(device, None)
        self.shared_latest.pop(device, None)
        self.depth_frames.pop(device, None)
        self.depth_history.pop(device, None)
        self.privacy_pending.pop(device, None)
        self.status(device).pop('object_guide', None)
        self.status(device).pop('heading', None)
        self.status(device).pop('detector_snapshot', None)
        self.usb_sessions.pop(device, None)
        self.obstacles.pop(device, None)
        self.ocr_sampled.pop(device, None)
        self.pending_samples.pop(device, None)
        self.generation[device] = self.generation.get(device, 0)+1
        self.previous.pop(device, None)
        self.saved_at.pop(device, None)
        pc = self.peers.pop(device,None)
        preview = self.previews.pop(device, None)
        if device in self.devices:
            self.devices[device].update(state='stopped', transport='disconnected', preview_at=None)
            self.devices[device].pop('capture', None)
        self.latest.pop(device,None)
        tasks = self.peer_tasks.pop(pc, set()) if pc else set()
        tasks = [task for task in tasks if task is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if preview:
            await preview.close()
        if pc:
            await pc.close()


def public_frame(f):
    return {k:v for k,v in f.items() if k not in ('path','embedding','text') and not k.startswith('_')} | {'image_url':f"/api/frames/{f['id']}/image"}


def warm_vision(assistant):
    import os
    if os.getenv('WARM_VISION', 'true').lower() == 'false':
        return
    try:
        assistant.probe_vision()
    except Exception:
        log.warning('Image model probe crashed', exc_info=True)


def warm_speech():
    import os
    if os.getenv('WARM_SPEECH', 'true').lower() == 'false':
        return
    try:
        from .speech import warmup
        warmup()
    except Exception:
        log.warning('Speech model warm-up failed; the first spoken question will load it instead.', exc_info=True)


def create_app(settings=None):
    service = Service(settings or Settings())

    @asynccontextmanager
    async def lifespan(app):
        # Per-session cookies use fresh random values, never the access code itself.
        print('WORLD LENS: access code configured in .env or data/.access-code.', flush=True)
        worker = asyncio.create_task(service.worker())
        retention = asyncio.create_task(service.retain())
        memory = asyncio.create_task(service.memory_worker())
        privacy = asyncio.create_task(service.privacy_worker())
        depth_warmup = asyncio.create_task(asyncio.to_thread(service.depth.warmup))
        speech_warmup = asyncio.create_task(asyncio.to_thread(warm_speech))
        vision_warmup = asyncio.create_task(asyncio.to_thread(warm_vision, service.assistant))
        advertiser = Advertiser(service_port(), os.getenv('WORLDLENS_CERT', ''))
        if os.getenv('WORLDLENS_MDNS') == '1':
            await advertiser.start()
        yield
        await advertiser.stop()
        await asyncio.gather(*(service.stop_peer(d) for d in list(service.peers)))
        for task in list(service.receive_tasks):
            task.cancel()
        await asyncio.gather(*service.receive_tasks,return_exceptions=True)
        await asyncio.gather(*(preview.close() for preview in list(service.previews.values())))
        service.previews.clear()
        worker.cancel()
        retention.cancel()
        memory.cancel()
        privacy.cancel()
        await asyncio.gather(worker,retention,memory,privacy,depth_warmup,speech_warmup,vision_warmup,return_exceptions=True)
        await asyncio.to_thread(service.depth.close)

    app = FastAPI(title='World Lens',version='2.0.0',lifespan=lifespan)
    app.state.service = service

    @app.middleware('http')
    async def headers(request, call_next):
        # Require same-origin mutations; browsers send Origin for fetch POSTs.
        origin = request.headers.get('origin')
        if request.method not in ('GET','HEAD','OPTIONS') and origin:
            if urlparse(origin).netloc != request.headers.get('host'):
                return Response('Cross-origin request refused',status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Cache-Control'] = 'no-store'
        response.headers['Permissions-Policy'] = 'camera=(self), microphone=(self)'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        return response

    def admin_session(request: Request):
        return service.sessions.get(request.cookies.get('worldlens',''),0) >= time.time()

    def bearer(request: Request):
        header = request.headers.get('authorization', '')
        if header[:7].lower() == 'bearer ':
            return header[7:].strip()
        return request.cookies.get('worldlens_device', '')

    async def auth(request: Request) -> Principal:
        """Admin (dashboard session cookie) or one paired device (bearer token)."""
        if admin_session(request):
            return Principal('admin')
        token = bearer(request)
        if token and len(token) <= 128:
            device = await asyncio.to_thread(service.accounts.device_for, token)
            if device:
                return Principal('device', device)
            raise HTTPException(401, 'This phone was removed or its pairing expired. Pair it again from the dashboard.')
        raise HTTPException(401,'Enter the access code shown in the server terminal.')

    def require_admin(who: Principal = Depends(auth)):
        if not who.admin:
            raise HTTPException(403, 'Only the administrator can do this.')
        return who

    def own(who: Principal, device: str):
        if not who.admin and who.device != device:
            raise HTTPException(403, 'A phone can only access its own camera, questions and history.')

    def limited(store, request, limit=10):
        host = request.client.host if request.client else 'unknown'
        attempts = [t for t in store.get(host,[]) if t>time.time()-60]
        if len(attempts)>=limit:
            raise HTTPException(429,'Too many attempts. Wait one minute.')
        return host, attempts

    @app.get('/api/ping')
    async def ping():
        # Unauthenticated, reveals nothing: lets a phone confirm it reached a WorldLens server.
        return {'app': 'worldlens', 'build': BUILD}

    @app.post('/api/pair')
    async def pair(data: Pair, request: Request):
        host, attempts = limited(service.pair_attempts, request)
        try:
            result = await asyncio.to_thread(service.accounts.redeem, data.code, data.device, data.name, data.platform)
        except Exception as exc:
            log.exception('Pairing failed')
            raise HTTPException(503, 'Pairing could not be saved. Check the database.') from exc
        if not result:
            service.pair_attempts[host] = attempts+[time.time()]
            raise HTTPException(401, 'This pairing code is wrong or expired. Create a new one on the dashboard.')
        token, name = result
        return {'token': token, 'device': data.device, 'name': name}

    @app.post('/api/login')
    async def login(data: Login, request: Request, response: Response):
        host, attempts = limited(service.login_attempts, request)
        if not secrets.compare_digest(data.code,service.settings.token):
            service.login_attempts[host] = attempts+[time.time()]
            raise HTTPException(401,'Incorrect access code.')
        service.login_attempts.pop(host,None)
        session = secrets.token_urlsafe(32)
        service.sessions[session] = time.time()+12*3600
        response.set_cookie('worldlens',session,httponly=True,samesite='strict',secure=request.url.scheme=='https',max_age=12*3600)
        return {'ok':True}

    api = APIRouter(prefix='/api',dependencies=[Depends(auth)])

    # Automatic speech transcription:
    # English, French and Arabic.
    speech_lock = asyncio.Lock()

    @api.post('/transcribe')
    async def transcribe(file: UploadFile = File(...), lang: str | None = Query(default=None, pattern='^(en|fr|ar)$'),
                         auto: bool = False):
        # lang alone: the user chose that language, so Whisper is told it (no guessing). With auto=1,
        # lang is only the current language, preferred unless Whisper clearly hears another one.
        from .speech import (
            transcribe_audio,
            MAX_AUDIO_BYTES
        )

        allowed_types = {
            'audio/webm': '.webm',
            'audio/mp4': '.mp4',
            'audio/ogg': '.ogg',
            'audio/wav': '.wav',
            'audio/x-wav': '.wav'
        }

        content_type = (
            file.content_type or ''
        ).split(';')[0].lower().strip()

        suffix = allowed_types.get(content_type)

        if not suffix:
            raise HTTPException(
                415,
                'Unsupported microphone audio format.'
            )

        raw = await file.read(MAX_AUDIO_BYTES + 1)

        if not raw:
            raise HTTPException(
                400,
                'No microphone audio received.'
            )

        if len(raw) > MAX_AUDIO_BYTES:
            raise HTTPException(
                413,
                'Microphone recording is too large.'
            )

        try:
            async with speech_lock:
                result = await asyncio.to_thread(
                    transcribe_audio,
                    raw,
                    suffix,
                    lang,
                    bool(lang) and not auto
                )
        except ValueError as exc:
            raise HTTPException(
                400,
                str(exc)
            ) from exc
        except Exception:
            log.exception('Speech transcription failed')
            raise HTTPException(
                503,
                'Speech recognition is unavailable.'
            )

        log.info('Voice request: bytes=%d type=%s hint=%s -> language=%s chars=%d',
                 len(raw), content_type, lang, result.get('language'), len(result.get('text', '')))
        return result


    @api.post('/logout')
    async def logout(request: Request,response: Response):
        service.sessions.pop(request.cookies.get('worldlens',''),None)
        response.delete_cookie('worldlens')
        return {'ok':True}

    @api.get('/status')
    async def status(who: Principal = Depends(auth)):
        now = time.time()
        active_devices = sum(
            st.get('state') in ('live', 'connected')
            and now-st.get('last_seen', 0) <= 5
            for st in service.devices.values()
        )
        stream_keys = [k for k in service.devices if who.admin or k == who.device]
        stream_stats = dict(zip(stream_keys, await asyncio.gather(*(service.stream_diagnostics(k) for k in stream_keys))))
        return {'server_time': now, 'ready':service.ready,'depth':service.depth.status,'analysis':dict(service.analyzer.status, privacy=service.privacy.status),'depth_diagnostics':dict(service.depth.diagnostics),'answer_mode':service.assistant.configuration(), 'detailed_vision':bool(service.settings.detail_model),
                'retention_minutes':service.settings.keep_minutes,
                'queue_size':service.queue.qsize(),
                'processing': {
                    'queue_size': service.queue.qsize(),
                    'queue_capacity': MAX_ACTIVE_DEVICES,
                    'pending_devices': len(service.pending),
                    'active_devices': active_devices,
                    'device_limit': MAX_ACTIVE_DEVICES,
                },
                'devices':{k:dict(v, preview=service.preview_diagnostics(k), stream=stream_stats.get(k, {})) for k,v in service.devices.items() if who.admin or k == who.device}}

    @api.get('/devices/{device}/assistance')
    async def assistance(device: str, lang: Literal['en','fr','ar']='en', who: Principal = Depends(auth)):
        own(who, device)
        st = service.devices.get(device, {})
        now = time.time()
        if st.get('state') not in ('live', 'connected') or now-st.get('last_seen', 0) > 5:
            return {'state':'disconnected', 'text':guidance.assistance_text('disconnected',lang)}
        if service.analyzer.status.get('objects', '').startswith(('unavailable', 'disabled', 'detection error')):
            return {'state':'unavailable', 'text':guidance.assistance_text('unavailable',lang)}
        if st.get('quality') in ('blur', 'exposure', 'analysis error'):
            return {'state':'unusable', 'text':guidance.assistance_text('unusable',lang,st['quality'])}
        if service.current_detection_snapshot(device, now) is None:
            return {'state':'waiting', 'text':guidance.assistance_text('waiting',lang)}
        tracker = service.obstacles.get(device)
        event = tracker.event if tracker else None
        if event and now-event['ts'] < 5:
            return {'state':'active', 'event':dict(event, text=guidance.cue_text(event['text'],lang))}
        guide = st.get('object_guide')
        if guide and tracker and now < guide['expires'] and st.get('heading') is not None:
            cue = guidance.camera_turn(guide['heading'], guide['side'], st['heading'])
            if cue != guide['last'] and not guide.get('scanning') and now-guide['changed'] >= 2:
                guide.update(last=cue, changed=now)
                tracker.sequence += 1
                guide['cue_event'] = dict(id=tracker.sequence, ts=now, text=cue, urgent=False, kind='guidance')
                if cue.startswith('Scan slightly'):
                    guide['scanning'] = True
            cue_event = guide.get('cue_event')
            if cue_event and cue_event['text'] == cue and now-cue_event['ts'] < 3:
                return {'state':'active', 'event':dict(cue_event, text=guidance.cue_text(cue_event['text'],lang))}
        visible = tracker.visible_info(now) if tracker else None
        if visible:
            visible = dict(visible, text=guidance.cue_text(visible['text'],lang))
        return {'state':'active', 'event':None, 'visible':visible}

    @api.get('/devices/{device}/depth-probe')
    async def depth_probe(device: str, label: str = Query(default='chair', max_length=40), who: Principal = Depends(auth)):
        """Measure `label` in the newest fresh frame and return every number needed to judge the result.

        For calibration with a tape measure (scripts/probe_distance.py). Stores nothing, returns no image.
        """
        own(who, device)
        data = SimpleNamespace(device=device, question=f'how far is the {label}', since=None, until=None, mode='live')
        generation = service.generation.get(device, 0)
        now = time.time()
        if not service.current_detection_snapshot(device, now):
            return {'ok': False, 'reason': 'No current usable camera session.'}
        frame, held, fresh = service.depth_candidate(data, generation, now)
        if frame is None:
            return {'ok': False, 'reason': f'no fresh frame contains "{label}" ({fresh} fresh of {held} held)'}
        wanted = reliable_objects(select_objects(data.question, frame['objects']))
        if len(wanted) != 1:
            return {'ok': False, 'reason': 'Center one unambiguous, confident calibration object.'}
        if wanted[0].get('position') != 'center':
            return {'ok': False, 'reason': 'Center the calibration object.'}
        started = time.perf_counter()
        measurement = await asyncio.to_thread(service.depth.estimate, device, generation, frame['image'], wanted, frame['ts'])
        if (not service.measurement_current(device, generation, frame['ts'])
                or measurement.get('captured_at', frame['ts']) != frame['ts']):
            return {'ok': False, 'reason': 'Camera session changed or measurement expired.'}
        objects = reliable_objects(select_objects(data.question, measurement.get('objects', [])))
        return {'ok': not measurement.get('error') and len(objects) == 1,
                'error': measurement.get('error'), 'label': label, 'device': device,
                'generation': generation, 'captured_at': frame['ts'],
                'frame_age_at_question_s': round(now-frame['ts'], 2),
                'frame_age_at_answer_s': round(time.time()-frame['ts'], 2),
                'inference_ms': measurement.get('inference_ms'), 'depth_scale': measurement.get('depth_scale', service.depth.scale()),
                'build': BUILD, 'wall_ms': round((time.perf_counter()-started)*1000),
                'objects': [{k:o.get(k) for k in ('label', 'confidence', 'box', 'position', 'area_ratio',
                    'distance_m', 'distance_m_raw', 'p10_m', 'p25_m', 'median_all_m', 'depth_spread_m',
                    'depth_samples', 'foreground_fraction', 'image_size')} for o in objects]}


    @api.get('/diagnostics')
    async def diagnostics(who: Principal = Depends(auth)):
        from . import speech
        return {'build': BUILD, 'depth': service.depth.status, 'depth_scale': service.depth.scale(),
                'speech_model_loaded': speech.get_speech_model.cache_info().currsize > 0,
                'image_model_slow': service.assistant._vision_slow(), 'detector': service.analyzer.status.get('objects'),
                'devices': {k: {f: v.get(f) for f in ('state', 'quality', 'analysis_ms', 'received', 'dropped')} for k, v in service.devices.items() if who.admin or k == who.device}}

    @api.get('/config')
    async def config():
        return {'iceServers':service.settings.ice_servers,'retention_minutes':service.settings.keep_minutes}

    @api.get('/devices')
    async def devices(who: Principal = Depends(auth)):
        records = {d['device']:d for d in await asyncio.to_thread(service.db.devices)}
        for device,st in service.devices.items():
            records.setdefault(device,{'device':device,'frames':0,'last_frame':0}).update(st)
        return [r for r in records.values() if who.admin or r['device'] == who.device]

    @api.post('/usb/start')
    async def usb_start(device: str = Query(pattern=DEVICE_PATTERN),
                        session: str | None = Query(default=None, pattern=r'^[a-f0-9]{32}$'),
                        previous: str | None = Query(default=None, pattern=r'^[a-f0-9]{32}$'),
                        owner: str | None = Query(default=None, pattern=r'^[a-f0-9]{32}$'),
                        sequence: int | None = Query(default=None, ge=1, le=2**63-1),
                        who: Principal = Depends(auth)):
        own(who, device)
        async with service.camera_lock(device):
            service.check_previous(device, previous, owner, sequence)
            if len(service.peers) + len(service.usb_sessions) >= MAX_ACTIVE_DEVICES and not service.camera_session(device):
                raise HTTPException(429, f'Demo limit: {MAX_ACTIVE_DEVICES} devices.')
            await service.stop_peer(device)
            session = session or uuid.uuid4().hex
            service.usb_sessions[device] = session
            service.camera_claims[device] = (owner or session, sequence or 0)
            service.incoming_rates[device] = IncomingRate()
            service.status(device).update(state='connecting', transport='HTTP fallback', last_seen=0, sampled_at=0, session_started_at=time.time())
            return {'session': session}

    @api.post('/usb/stop')
    async def usb_stop(device: str = Query(pattern=DEVICE_PATTERN), session: str = Query(pattern=r'^[a-f0-9]{32}$'), who: Principal = Depends(auth)):
        own(who, device)
        if service.usb_sessions.get(device) == session:
            await service.stop_peer(device, expected=session)
        return {'ok': True}

    @api.post('/usb/frame')
    async def usb_frame(request: Request, device: str = Query(pattern=DEVICE_PATTERN),
                        session: str = Query(pattern=r'^[a-f0-9]{32}$'), rotation: int = 0, heading: float | None = Query(default=None, ge=-180, le=180),
                        lat: float | None = Query(default=None, ge=-90, le=90), lon: float | None = Query(default=None, ge=-180, le=180),
                        acc: float | None = Query(default=None, ge=0, le=100_000), fix_age: float = Query(default=0, ge=0, le=600),
                        battery: int | None = Query(default=None, ge=0, le=100),
                        frame_id: int | None = Query(default=None, ge=0, le=2**63-1), capture_ms: int | None = Query(default=None, ge=0, le=2**63-1),
                        capture_mono_ns: int | None = Query(default=None, ge=0, le=2**63-1), who: Principal = Depends(auth)):
        own(who, device)
        if service.usb_sessions.get(device) != session:
            raise HTTPException(409, 'Camera session ended. Reconnect the camera.')
        if rotation not in (0, 90, 180, 270):
            raise HTTPException(400, 'Invalid rotation.')
        raw = bytearray()
        async for block in request.stream():
            if len(raw) + len(block) > 512 * 1024:
                raise HTTPException(413, 'Camera frame exceeds 512 KiB.')
            raw.extend(block)

        def decode():
            with Image.open(io.BytesIO(raw)) as original:
                if original.format != 'JPEG' or original.width*original.height > 960*720:
                    raise ValueError('Invalid camera frame.')
                image = ImageOps.exif_transpose(original).convert('RGB')
            if rotation:
                image = image.rotate(-rotation, expand=True)
                preview = io.BytesIO()
                image.save(preview, 'JPEG', quality=75)
                return image, preview.getvalue()
            return image, bytes(raw)

        try:
            image, jpeg = await asyncio.to_thread(decode)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, 'Invalid camera JPEG.') from exc
        if service.usb_sessions.get(device) != session:
            raise HTTPException(409, 'Camera session ended.')
        now = time.time()
        st = service.status(device)
        service.received_frame(device, now, len(raw))
        st['heading'] = heading
        service.set_location(device, lat, lon, acc, fix_age)
        if battery is not None:
            st['battery'] = battery
        if frame_id is not None and capture_ms is not None and capture_mono_ns is not None:
            metadata = dict(session=session, frame_id=frame_id, capture_ms=capture_ms,
                            capture_mono_ns=capture_mono_ns, rotation=rotation, pixels_upright=True)
            metadata.update({k:v for k,v in dict(heading=heading, lat=lat, lon=lon, acc=acc, fix_age=fix_age).items() if v is not None})
            image.info['worldlens_frame'] = validate_metadata(metadata, session)
            st['capture'] = image.info['worldlens_frame']
        service.latest[device] = jpeg, now
        service.live_preview(device).submit_image(image, now)
        if now-st['sampled_at'] >= service.analysis_interval():
            st['sampled_at'] = now
            service.sample(device, image, now, (heading, session) if heading is not None else None)
        return {'received': st['received'], 'saved': st['saved']}

    @api.post('/rtc/offer')
    async def offer(data: Offer, who: Principal = Depends(auth)):
        own(who, data.device)
        async with service.camera_lock(data.device):
            service.check_previous(data.device, data.previous, data.owner, data.sequence)
            if len(service.peers)+len(service.usb_sessions)>=MAX_ACTIVE_DEVICES and data.device not in service.peers and data.device not in service.usb_sessions:
                raise HTTPException(429, f'Demo limit: {MAX_ACTIVE_DEVICES} devices.')
            await service.stop_peer(data.device)
            ice = [RTCIceServer(**x) for x in service.settings.ice_servers]
            pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))
            service.peers[data.device] = pc
            service.rtc_sessions[data.device] = data.session or uuid.uuid4().hex
            service.camera_claims[data.device] = (data.owner or service.rtc_sessions[data.device], data.sequence or 0)
            service.incoming_rates[data.device] = IncomingRate()
            service.status(data.device).update(state='connecting', transport='WebRTC', last_seen=0, session_started_at=time.time(), metadata_received=0, metadata_missing=0)
            service.peer_tasks[pc] = set()
            video_started = False

            @pc.on('track')
            def on_track(track):
                nonlocal video_started
                if track.kind == 'video' and not video_started:
                    video_started = True
                    task = asyncio.create_task(service.receive(data.device, track, pc))
                    service.receive_tasks.add(task)
                    service.peer_tasks[pc].add(task)
                    task.add_done_callback(service.receive_tasks.discard)
                else:
                    track.stop()

            @pc.on('connectionstatechange')
            async def on_state():
                if service.peers.get(data.device) is pc:
                    service.status(data.device)['state'] = pc.connectionState
                    if pc.connectionState in ('failed', 'closed'):
                        await service.stop_peer(data.device, expected=pc)

            try:
                await asyncio.wait_for(pc.setRemoteDescription(RTCSessionDescription(sdp=data.sdp, type=data.type)), 10)
                await asyncio.wait_for(pc.setLocalDescription(await pc.createAnswer()), 15)
                if not video_started:
                    raise ValueError('A video track is required')
                if service.peers.get(data.device) is not pc:
                    raise HTTPException(409, 'Camera offer was superseded.')
            except BaseException as e:
                await service.stop_peer(data.device, expected=pc)
                if isinstance(e, (asyncio.CancelledError, HTTPException)):
                    raise
                raise HTTPException(400, 'Invalid or unsupported WebRTC offer.') from e

            connected_since = time.time()
            async def expire_unconnected():
                # Also expire a connected peer whose sender/track silently stops.
                while service.peers.get(data.device) is pc:
                    await asyncio.sleep(5)
                    st = service.status(data.device)
                    if time.time()-(st.get('last_seen') or connected_since) > 20:
                        await service.stop_peer(data.device, expected=pc)
                        return
            task = asyncio.create_task(expire_unconnected())
            service.receive_tasks.add(task)
            service.peer_tasks[pc].add(task)
            task.add_done_callback(service.receive_tasks.discard)
            result = {'sdp': pc.localDescription.sdp, 'type': pc.localDescription.type}
            # Keep the existing browser/aiortc answer schema intact.
            if data.session:
                result['session'] = data.session
            return result

    @api.get('/rtc/session')
    async def rtc_session(device: str = Query(pattern=DEVICE_PATTERN),
                          session: str = Query(pattern=r'^[a-f0-9]{32}$'), who: Principal = Depends(auth)):
        own(who, device)
        if service.rtc_sessions.get(device) != session:
            raise HTTPException(409, 'Camera session ended or was replaced.')
        return dict(received=service.status(device)['received'], saved=service.status(device)['saved'],
                    metadata_received=service.status(device).get('metadata_received', 0),
                    stream=await service.stream_diagnostics(device))

    @api.post('/rtc/stop')
    async def rtc_stop(device: str = Query(pattern=DEVICE_PATTERN),
                       session: str = Query(pattern=r'^[a-f0-9]{32}$'), who: Principal = Depends(auth)):
        own(who, device)
        if service.rtc_sessions.get(device) == session:
            await service.stop_peer(device, expected=session)
        return {'ok': True}

    @api.post('/devices/{device}/stop')
    async def stop(device: str, who: Principal = Depends(auth)):
        own(who, device)
        await service.stop_peer(device)
        return {'ok':True}

    def current_preview(device):
        pair = service.shared_latest.get(device)
        if not pair or time.time() - pair[1] > 5:
            raise HTTPException(503, 'No current face-filtered image is available.')
        return pair

    @api.get('/devices/{device}/snapshot')
    async def snapshot(device: str, who: Principal = Depends(auth)):
        own(who, device)
        jpeg, received_at = current_preview(device)
        # Finite response from the same already protected in-memory cache.
        # No per-viewer filtering, JPEG encoding, database access, or frame wait.
        return Response(jpeg, media_type='image/jpeg',
                        headers={'X-Frame-Received-At': f'{received_at:.6f}', 'X-Frame-Age-Ms': f'{max(0, time.time()-received_at)*1000:.2f}'})

    @api.get('/devices/{device}/preview')
    async def preview(device: str, request: Request, who: Principal = Depends(auth)):
        own(who, device)
        current_preview(device)

        async def stream():
            last = object()
            checked, fresh_at = 0, time.time()
            condition = service.preview_condition(device)
            while not await request.is_disconnected():
                now = time.time()
                # Preserve the existing authorization checks during long streams.
                if now - checked >= 2:
                    checked = now
                    if who.admin and not admin_session(request):
                        return
                    if not who.admin and await asyncio.to_thread(service.accounts.device_for, bearer(request)) != device:
                        return
                async with condition:
                    if service.shared_latest.get(device) is last:
                        try:
                            await asyncio.wait_for(condition.wait_for(
                                lambda: service.shared_latest.get(device) is not last), timeout=1)
                        except asyncio.TimeoutError:
                            pass  # Recheck disconnect, authorization, and freshness.
                    pair = service.shared_latest.get(device)
                now = time.time()
                if not pair or now - pair[1] > 5:
                    if now - fresh_at > 60:
                        return
                    last = pair
                    continue
                fresh_at = now
                if pair is not last:
                    last = pair
                    # One immutable cached JPEG, shared by all viewers. A slow
                    # socket resumes with the newest cache entry, never a queue.
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n'
                           + f'Content-Length: {len(pair[0])}\r\nX-Frame-Received-At: {pair[1]:.6f}\r\nX-Frame-Age-Ms: {max(0, now-pair[1])*1000:.2f}\r\n\r\n'.encode()
                           + pair[0] + b'\r\n')
        return StreamingResponse(stream(), media_type='multipart/x-mixed-replace; boundary=frame')

    @api.get('/frames')
    async def frames(device: str = Query(pattern=DEVICE_PATTERN), since: float | None=None, until: float | None=None, q: str=Query(default='',max_length=1000), limit: int=Query(default=40,ge=1,le=100), who: Principal = Depends(auth)):
        own(who, device)
        cutoff = time.time()-service.settings.keep_minutes*60
        if q:
            rows = await asyncio.to_thread(retrieval.retrieve,service.db,service.analyzer,device,q,'search',service.settings.keep_minutes,since,until,limit)
        else:
            rows = await asyncio.to_thread(service.db.frames,device,max(cutoff,since or 0),until,limit)
        return [public_frame(f) for f in rows]

    @api.get('/frames/{frame_id}/image')
    async def frame_image(frame_id: str, who: Principal = Depends(auth)):
        f = await asyncio.to_thread(service.db.frame,frame_id)
        if not f or f['ts']<time.time()-service.settings.keep_minutes*60:
            raise HTTPException(404,'Frame expired or deleted.')
        own(who, f.get('device', ''))
        try:
            raw = await asyncio.to_thread(Path(f['path']).read_bytes)
            protected = await asyncio.to_thread(service.privacy.protect_bytes, raw)
        except (PrivacyError, OSError) as exc:
            raise HTTPException(503, 'Face privacy unavailable; image sharing is blocked.') from exc
        return Response(protected.jpeg, media_type='image/jpeg')

    @api.get('/questions')
    async def questions(device: str = Query(pattern=DEVICE_PATTERN), who: Principal = Depends(auth)):
        own(who, device)
        return [q for q in await asyncio.to_thread(service.db.questions,device) if q['ts']>=time.time()-service.settings.keep_minutes*60]

    @api.post('/ask')
    async def ask(data: Question, who: Principal = Depends(auth)):
        own(who, data.device)
        if not data.question.strip():
            raise HTTPException(422,'Write or speak a question.')
        if data.since is not None and data.until is not None and data.since>data.until:
            raise HTTPException(422,'Start time must precede end time.')
        # Camera-relative distance references do not ask for permission to walk.
        distance_question = bool(
            wants_distance(data.question) and not wants_text(data.question)
            and not IDENTITY_Q.search(data.question)
            and not SAFETY_Q.search(CENTER_Q.sub('', data.question))
        )
        live_safety_question = data.mode == 'live' and bool(SAFETY_Q.search(data.question)) and not wants_text(data.question) and not distance_question
        door_state_question = bool(data.mode == 'live' and wants_door_state(data.question) and not wants_text(data.question)
                                   and not distance_question and not live_safety_question)
        clock_question = wants_clock(data.question) and not distance_question and not live_safety_question and not policy_reply(data.question, data.lang)
        target = None
        urgent_question = live_safety_question or distance_question or door_state_question
        route = 'distance' if distance_question else 'door-depth' if door_state_question else 'safety-walk' if live_safety_question else None
        if live_safety_question:
            log.info(
                'Question routing: device=%s question=%r route=safety reason=live safety intent bypasses Gemma',
                data.device,
                data.question[:160].replace('\n', ' '),
            )
        if not urgent_question and service.ask_lock.locked():
            raise HTTPException(429,'Another question is processing. Please wait.')
        async with _conditional_lock(service.ask_lock, not urgent_question):
            start = time.perf_counter()
            stage_timing = {}
            if distance_question:
                result, answer_generation = await service.answer_distance(data)
                hits = []
                stage_timing['distance_ms'] = round((time.perf_counter()-start)*1000)
            elif door_state_question:
                result, answer_generation = await service.answer_door(data)
                hits = []
                stage_timing['door_ms'] = round((time.perf_counter()-start)*1000)
            elif live_safety_question:
                st = service.devices.get(data.device, {})
                now = time.time()
                snapshot = service.current_detection_snapshot(data.device, now)
                current = snapshot is not None
                snapshot_age = now - snapshot['ts'] if current else None
                model_frames = [{
                    'ts': snapshot['ts'],
                    'objects': snapshot['objects'],
                    'ocr': '',
                    '_current_live_detection': True,
                }] if current else []
                answer_generation = service.generation.get(data.device, 0)
                hits = []
                if current:
                    # Measured distances (never guessed) make the walking answer concrete; the answer
                    # still states that safety cannot be established from a camera.
                    model_frames[0]['_distances'] = await service.safety_distances(data.device, answer_generation, snapshot)
                answer_started = time.perf_counter()
                result = await asyncio.to_thread(
                    service.assistant.answer,
                    data.question,
                    model_frames,
                    data.lang,
                    data.understanding,
                )
                stage_timing['answer_ms'] = round((time.perf_counter()-answer_started)*1000)
                stage_timing['live_detection_age_ms'] = (
                    round(snapshot_age*1000) if current else None
                )
                stage_timing['live_detection_available'] = current
            elif clock_question and data.mode == 'live':
                route = 'clock'
                hits = []
                answer_generation = service.generation.get(data.device, 0)
                frame = service.detailed_frame(data, answer_generation)
                model_frames = [frame] if frame else []
                result = await asyncio.to_thread(service.assistant.answer, data.question, model_frames, data.lang, data.understanding)
                if frame and not service.measurement_current(data.device, answer_generation, frame['ts'],
                                                             service.settings.detail_frame_max_age):
                    from .clocks import unreadable
                    result = unreadable(data.lang, 'Camera session changed or captured image expired.')
            elif not distance_question:
                target = guidance.target_for(data.question) if not policy_reply(data.question, data.lang) else None
                if target and (wants_text(data.question) or clock_question):
                    target = None
                route = 'locate-yolo' if target else 'assistant'
                log.info(
                    'Question routing: device=%s question=%r route=%s reason=%s',
                    data.device,
                    data.question[:160].replace('\n', ' '),
                    'YOLO' if target else 'assistant',
                    f'location intent matched {target}' if target else 'no immediate detector-only target',
                )
            if not urgent_question and target:
                lock_wait_started = time.perf_counter()
                async with service.work_lock:
                    stage_timing['work_lock_wait_ms'] = round((time.perf_counter()-lock_wait_started)*1000)
                    answer_generation = service.generation.get(data.device, 0)
                    answer_started = time.perf_counter()
                    try:
                        result, hits = await asyncio.to_thread(guidance.locate, service, data, target)
                    except Exception:
                        log.exception(
                            'Question stage failed: stage=guided_answer device=%s elapsed_ms=%s',
                            data.device,
                            round((time.perf_counter()-answer_started)*1000),
                        )
                        raise
                    stage_timing['answer_ms'] = round((time.perf_counter()-answer_started)*1000)
                    if target == 'chair' and data.mode == 'live':
                        tracker = service.obstacles.setdefault(data.device, ObstacleTracker())
                        tracker.find_chair_until = time.time() + 60
            elif not urgent_question and not (clock_question and data.mode == 'live'):
                # Shared lock ensures retention cannot delete evidence during an answer.
                lock_wait_started = time.perf_counter()
                async with service.work_lock:
                    stage_timing['work_lock_wait_ms'] = round((time.perf_counter()-lock_wait_started)*1000)
                    retrieval_started = time.perf_counter()
                    try:
                        hits = await asyncio.to_thread(retrieval.retrieve,service.db,service.analyzer,data.device,data.question,data.mode,service.settings.keep_minutes,data.since,data.until)
                    except Exception:
                        log.exception(
                            'Question stage failed: stage=retrieval device=%s elapsed_ms=%s',
                            data.device,
                            round((time.perf_counter()-retrieval_started)*1000),
                        )
                        raise
                    stage_timing['retrieval_ms'] = round((time.perf_counter()-retrieval_started)*1000)
                    if data.mode=='live':
                        st = service.devices.get(data.device,{})
                        if st.get('state') not in ('live','connected') or time.time()-st.get('last_seen',0)>5 or st.get('quality') in ('blur','exposure','analysis error'):
                            hits = []
                        else:
                            hits = [f for f in hits if time.time()-f['ts']<12 and f['source']=='camera']
                    # Snapshot at most three images under the retention lock; model calls
                    # can then run without pausing camera analysis or file cleanup.
                    answer_generation = service.generation.get(data.device, 0)
                    snapshot_started = time.perf_counter()
                    try:
                        model_frames = await asyncio.to_thread(
                            lambda: [{**f, '_image_bytes':Path(f['path']).read_bytes()} for f in hits],
                        )
                        # Preserve a fresh image for reasoning when quality/dedup gates skipped storage.
                        if data.mode == 'live' and (not hits or wants_text(data.question)):
                            preview = service.latest.get(data.device)
                            if preview and time.time()-preview[1] < 2 and (not hits or preview[1] > hits[0]['ts'] + .5) and (data.since is None or preview[1] >= data.since) and (data.until is None or preview[1] <= data.until):
                                raw = preview[0]
                                if isinstance(raw, RawImage):
                                    raw = await asyncio.to_thread(raw.jpeg)
                                model_frames = [dict(_image_bytes=raw, ts=preview[1], objects=[], ocr='')]
                                hits = []
                    except Exception:
                        log.exception(
                            'Question stage failed: stage=image_snapshot device=%s elapsed_ms=%s',
                            data.device,
                            round((time.perf_counter()-snapshot_started)*1000),
                        )
                        raise
                    for frame in model_frames:
                        frame['_metric_depth'] = service.depth.context_for(data.device, answer_generation, frame['ts'])
                    stage_timing['snapshot_ms'] = round((time.perf_counter()-snapshot_started)*1000)

                answer_started = time.perf_counter()
                try:
                    result = await asyncio.to_thread(service.assistant.answer,data.question,model_frames,data.lang,data.understanding)
                except Exception:
                    log.exception(
                        'Question stage failed: stage=assistant_answer device=%s elapsed_ms=%s',
                        data.device,
                        round((time.perf_counter()-answer_started)*1000),
                    )
                    raise
                stage_timing['answer_ms'] = round((time.perf_counter()-answer_started)*1000)
            async with service.work_lock:
                if answer_generation != service.generation.get(data.device, 0):
                    raise HTTPException(409,'Camera or history changed while answering. Ask again.')
                result.update(frame_ids=[f['id'] for f in hits],frames=[public_frame(f) for f in hits],latency_ms=round((time.perf_counter()-start)*1000))
                persistence_started = time.perf_counter()
                try:
                    await asyncio.to_thread(service.db.log_question,data.device,data.question,data.lang,data.mode,result)
                except Exception:
                    log.exception(
                        'Question stage failed: stage=persistence device=%s elapsed_ms=%s',
                        data.device,
                        round((time.perf_counter()-persistence_started)*1000),
                    )
                    raise
                # Persistence may be slow. Revalidate immediately before returning
                # specialized live evidence, including camera changes during the write.
                if answer_generation != service.generation.get(data.device, 0):
                    raise HTTPException(409, 'Camera changed before the answer was sent. Ask again.')
                measured_at = (result.get('distance_measurement') or {}).get('captured_at')
                if distance_question and measured_at is not None and not service.measurement_current(
                        data.device, answer_generation, measured_at):
                    raise HTTPException(409, 'Distance frame expired before the answer was sent. Ask again.')
                if (clock_question and data.mode == 'live' and result.get('visible_time') is not None
                        and not service.measurement_current(data.device, answer_generation, frame['ts'],
                                                            service.settings.detail_frame_max_age)):
                    raise HTTPException(409, 'Clock frame expired before the answer was sent. Ask again.')
                stage_timing['persistence_ms'] = round((time.perf_counter()-persistence_started)*1000)
                stage_timing['total_ms'] = round((time.perf_counter()-start)*1000)
                result['processing_timing'] = stage_timing
                result['route'] = route
                result['server_build'] = BUILD
            log.info(
                'Question processed: device=%s mode=%s route=%s engine=%s processing_timing=%s model_timing=%s',
                data.device,
                data.mode,
                route,
                result.get('engine'),
                stage_timing,
                result.get('model_timing'),
            )
            return result

    @api.post('/import')
    async def import_image(request: Request, device: str=Query(default='dataset',pattern=DEVICE_PATTERN), who: Principal = Depends(require_admin)):
        if not service.ready:
            raise HTTPException(503,'Models are still loading.')
        raw = await read_image_upload(request)
        try:
            with Image.open(io.BytesIO(raw)) as original:
                if original.width*original.height>16_000_000 or min(original.size)<8:
                    raise ValueError('Image dimensions invalid')
                image = ImageOps.exif_transpose(original).convert('RGB')
                image.thumbnail((960,720))
        except (UnidentifiedImageError,ValueError,OSError,Image.DecompressionBombError) as e:
            raise HTTPException(400,'Upload a valid JPEG, PNG or WebP image up to 16 megapixels.') from e
        async with service.work_lock:
            generation = service.generation.get(device, 0)
        frame = await asyncio.to_thread(service.process,device,image,time.time(),'dataset',True)
        try:
            protected = await asyncio.to_thread(service.privacy.protect, frame['_image'])
        except PrivacyError as exc:
            raise HTTPException(503, 'Face privacy unavailable; image was not saved.') from exc
        async with service.work_lock:
            result = await asyncio.to_thread(service.store_protected, frame, protected, generation)
        if result is None:
            raise HTTPException(409, 'History changed while importing. Try again.')
        return public_frame(result)

    @api.delete('/devices/{device}/history')
    async def clear_history(device: str, who: Principal = Depends(auth)):
        own(who, device)
        await service.stop_peer(device)
        async with service.work_lock:
            service.generation[device] = service.generation.get(device,0)+1
            await asyncio.to_thread(service.db.clear_device,device)
            service.previous.pop(device,None)
            service.saved_at.pop(device,None)
        return {'ok':True}

    # Phone -> server: presence, battery, location; server -> phone: admin messages to speak.
    @api.post('/devices/{device}/heartbeat')
    async def heartbeat(device: str, data: Heartbeat, who: Principal = Depends(auth)):
        own(who, device)
        now = time.time()
        st = service.status(device)
        st['heartbeat'] = now
        if data.battery is not None:
            st['battery'] = data.battery
        if data.charging is not None:
            st['charging'] = data.charging
        if data.network:
            st['network'] = data.network
        service.set_location(device, data.lat, data.lon, data.acc, data.fix_age)
        if not who.admin:
            await asyncio.to_thread(service.accounts.touch, device)
        messages = service.outbox.pop(device, [])
        return {'messages': messages, 'sos_active': 'sos' in st}

    @api.post('/devices/{device}/sos')
    async def sos(device: str, data: Sos, who: Principal = Depends(auth)):
        own(who, device)
        service.set_location(device, data.lat, data.lon, data.acc, data.fix_age)
        st = service.status(device)
        st['sos'] = {'ts': time.time(), 'location': st.get('location')}
        log.warning('SOS from device %s', device)
        return {'ok': True}

    @api.delete('/devices/{device}/sos')
    async def cancel_sos(device: str, who: Principal = Depends(auth)):
        own(who, device)
        service.status(device).pop('sos', None)
        return {'ok': True}

    # Admin only -------------------------------------------------------------------------------------
    admin = APIRouter(prefix='/admin', dependencies=[Depends(require_admin)])

    @admin.post('/pairings')
    async def create_pairing(data: PairingRequest):
        code, expires = service.accounts.new_pairing(data.name)
        cert = os.getenv('WORLDLENS_CERT', '')
        payload = json.loads(pairing_payload(code, service_port(), cert))
        return {'code': f'{code[:4]}-{code[4:]}', 'expires': expires, 'urls': payload['urls'],
                'pinned': bool(payload['fp']), 'qr': f'/api/admin/pairings/{code}/qr.svg'}

    @admin.get('/pairings/{code}/qr.svg')
    async def pairing_qr(code: str):
        code = normalize_code(code)
        pairing = service.accounts.pairings.get(code)
        if not pairing or pairing['expires'] < time.time():
            raise HTTPException(404, 'Pairing code expired.')
        svg = await asyncio.to_thread(qr_svg, pairing_payload(code, service_port(), os.getenv('WORLDLENS_CERT', '')))
        return Response(svg, media_type='image/svg+xml')

    @admin.get('/users')
    async def users():
        now = time.time()
        paired = {d['device']: d for d in await asyncio.to_thread(service.db.paired_devices)}
        counts = {d['device']: d for d in await asyncio.to_thread(service.db.devices)}
        ids = (set(paired) | {d for d in service.devices if d != 'dataset'}) - {'dataset'}
        result = []
        for device in ids:
            st = service.devices.get(device, {})
            record = paired.get(device, {})
            camera_live = st.get('state') == 'live' and now - st.get('last_seen', 0) < 5
            online = camera_live or now - st.get('heartbeat', 0) < 15
            last = await asyncio.to_thread(service.db.last_question, device)
            if last and last['ts'] < now - service.settings.keep_minutes*60:
                last = None
            result.append({
                'device': device, 'name': record.get('name') or device, 'paired': device in paired,
                'platform': record.get('platform', 'browser' if device not in paired else ''),
                'paired_at': record.get('created'), 'last_seen': max(record.get('last_seen') or 0, st.get('last_seen', 0), st.get('heartbeat', 0)) or None,
                'transport': st.get('transport', 'disconnected'),
                'stream_state': 'live' if camera_live else 'stale' if st.get('state') in ('live', 'connected') else 'reconnecting' if st.get('state') in ('connecting', 'disconnected') else 'disconnected',
                'online': online, 'camera_live': camera_live, 'battery': st.get('battery'), 'charging': st.get('charging'),
                'network': st.get('network'), 'location': st.get('location'), 'sos': st.get('sos'),
                'frames': counts.get(device, {}).get('frames', 0), 'received': st.get('received', 0),
                'quality': st.get('quality'), 'privacy': st.get('privacy'),
                'detections': st.get('detections', []) if camera_live else [],
                'last_question': last, 'pending_messages': len(service.outbox.get(device, [])),
            })
        result.sort(key=lambda u: (not u['sos'], not u['online'], u['name'].lower()))
        return result

    @admin.patch('/users/{device}')
    async def rename_user(device: str, data: Rename):
        if not await asyncio.to_thread(service.db.rename_device, device, data.name.strip()):
            raise HTTPException(404, 'This phone is not paired.')
        return {'ok': True}

    @admin.delete('/users/{device}')
    async def remove_user(device: str):
        removed = await asyncio.to_thread(service.accounts.revoke, device)
        await service.stop_peer(device)
        service.outbox.pop(device, None)
        service.status(device).pop('sos', None)
        if not removed:
            raise HTTPException(404, 'This phone is not paired.')
        return {'ok': True}

    @admin.post('/users/{device}/message')
    async def message_user(device: str, data: AdminMessage):
        queue = service.outbox.setdefault(device, [])
        if len(queue) >= 5:
            raise HTTPException(429, 'The phone has not collected the previous messages yet.')
        queue.append({'id': uuid.uuid4().hex[:12], 'text': data.text.strip(), 'lang': data.lang, 'ts': time.time()})
        return {'ok': True, 'queued': len(queue)}

    @admin.post('/users/{device}/sos/ack')
    async def acknowledge_sos(device: str):
        service.status(device).pop('sos', None)
        service.outbox.setdefault(device, []).append({'id': uuid.uuid4().hex[:12], 'ts': time.time(), 'lang': 'auto',
                                                      'kind': 'sos_ack', 'text': ''})
        return {'ok': True}

    api.include_router(admin)
    app.include_router(api)
    app.mount('/assets',StaticFiles(directory=ROOT/'client'),name='assets')

    @app.get('/')
    async def index():
        return FileResponse(ROOT/'client/index.html')

    @app.get('/dashboard')
    async def dashboard():
        return FileResponse(ROOT/'client/dashboard.html')

    return app
