"""World Lens: authenticated WebRTC ingest, retained visual memory and dashboard."""
import asyncio
import collections
from types import SimpleNamespace
import re
from contextlib import asynccontextmanager, suppress
import io
import logging
from pathlib import Path
import secrets
import time
import uuid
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
from .depth import DepthEstimator, wants_distance, select_objects, distance_reply, CENTER_Q, wants_door_state, door_reply, DOOR_LABELS
from .privacy import get_privacy, PrivacyError, ProtectedImage
from .assistant import Assistant, SAFETY_Q, IDENTITY_Q, UNCERTAIN, policy_reply, wants_text
from . import imaging, retrieval, guidance
from .obstacles import ObstacleTracker, spatialize

log = logging.getLogger('worldlens')
DEVICE_PATTERN = r'^[A-Za-z0-9_-]{1,64}$'
MAX_ACTIVE_DEVICES = 6
LIVE_DETECTION_MAX_AGE_SECONDS = 3
DEPTH_HISTORY = 6
BUILD = '2026-11-14-r3'  # reported in every answer so a stale server process is obvious
Image.MAX_IMAGE_PIXELS = 16_000_000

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
        self.latest = {}  # Raw camera bytes remain local and in memory only.
        self.shared_latest = {}
        self.privacy = get_privacy(str(settings.face_model))
        self.privacy_queue = asyncio.Queue(maxsize=MAX_ACTIVE_DEVICES)
        self.privacy_queued = set()
        self.privacy_pending = {}
        self.obstacles = {}
        self.devices = {}
        self.peers = {}
        self.usb_sessions = {}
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
        self.sessions = {}

    def status(self, device):
        return self.devices.setdefault(device, {'state':'idle','received':0,'saved':0,'dropped':0,'last_seen':0,'quality':'waiting','analysis_ms':None})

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
        if not force and not imaging.changed(sig,self.previous.get(device)) and ts-self.saved_at.get(device,0)<1:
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
        frame_id = uuid.uuid4().hex
        path = self.settings.data_dir/'frames'/f'{frame_id}.jpg'
        f = {'id':frame_id,'device':device,'ts':ts,'path':str(path),'ocr':ocr,'objects':objects,
             'quality':round(quality,2),'brightness':round(brightness,2),'enhanced':enhanced,
             'text':text,'embedding':embedding,'source':source,'_image':processed}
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
            objects = frame['objects']
            measurement = await asyncio.to_thread(
                self.depth.estimate, data.device, generation, frame['image'], objects, frame['ts'],
            )
            # Recheck stream state after inference, including disconnects and camera-session changes.
            current = self.devices.get(data.device, {})
            if (generation != self.generation.get(data.device, 0)
                    or current.get('state') not in ('live', 'connected')
                    or current.get('quality') in ('blur', 'exposure', 'analysis error')):
                log.info('Distance rejected after inference: camera session changed or disconnected')
                measurement = {'error': 'camera changed or measurement expired'}
            elif measurement.get('error'):
                log.info('Distance unavailable: device=%s reason=%s', data.device, measurement['error'])
            else:
                log.info('Distance available: device=%s labels=%s', data.device,
                         [(o['label'], o.get('distance_m')) for o in select_objects(data.question, measurement.get('objects', []))])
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
        if (measurement.get('error') or generation != self.generation.get(device, 0)
                or current.get('state') not in ('live', 'connected')):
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
        self.shared_latest[device] = (protected.jpeg, frame['ts'])
        st = self.status(device)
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
                self.shared_latest.pop(device, None)
                self.status(device).update(privacy='blocked', privacy_error='Image filtering/storage failed.')
                log.warning('Privacy image release blocked for device %s.', device)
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
            for key, expires in list(self.sessions.items()):
                if expires<now:
                    self.sessions.pop(key,None)
            for device, st in list(self.devices.items()):
                if device in self.usb_sessions and now-st['last_seen'] > 15:
                    await self.stop_peer(device)
                if device not in self.peers and now-st['last_seen']>self.settings.keep_minutes*60:
                    self.devices.pop(device,None)
                    self.previous.pop(device,None)
                    self.saved_at.pop(device,None)
            await asyncio.sleep(30)

    @staticmethod
    def to_preview(frame):
        image = frame.to_image()
        image.thumbnail((960,720))
        b = io.BytesIO()
        image.save(b,'JPEG',quality=75)
        return image,b.getvalue()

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
        preview_at = sample_at = 0
        st = self.status(device)
        try:
            while True:
                frame = await track.recv()
                now = time.time()
                st.update(state='live',last_seen=now)
                st.pop('stream_error', None)
                st['received'] += 1
                if now-preview_at<0.2:
                    continue
                image,jpeg = await asyncio.to_thread(self.to_preview,frame)
                preview_at = now
                self.latest[device] = (jpeg,now)
                if now-sample_at>=1 and self.ready:
                    sample_at = now
                    self.sample(device, image, now)
        except MediaStreamError:
            if self.peers.get(device) is pc:
                st['stream_error'] = 'Video track ended.'
        except asyncio.CancelledError:
            pass
        except Exception:
            st['stream_error'] = 'Video frame reception failed.'
            log.exception('Video receive error')
        finally:
            if self.peers.get(device) is pc:
                st['state'] = 'stopped'
                self.latest.pop(device,None)

    async def stop_peer(self, device):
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
        if pc:
            await pc.close()
        if device in self.devices:
            self.devices[device]['state'] = 'stopped'
        self.latest.pop(device,None)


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
        yield
        await asyncio.gather(*(service.stop_peer(d) for d in list(service.peers)))
        for task in list(service.receive_tasks):
            task.cancel()
        await asyncio.gather(*service.receive_tasks,return_exceptions=True)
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

    def auth(request: Request):
        cookie = request.cookies.get('worldlens','')
        if service.sessions.get(cookie,0)<time.time():
            raise HTTPException(401,'Enter the access code shown in the server terminal.')

    @app.post('/api/login')
    async def login(data: Login, request: Request, response: Response):
        host = request.client.host if request.client else 'unknown'
        attempts = [t for t in service.login_attempts.get(host,[]) if t>time.time()-60]
        if len(attempts)>=10:
            raise HTTPException(429,'Too many attempts. Wait one minute.')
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
    async def transcribe(file: UploadFile = File(...), lang: str | None = Query(default=None, pattern='^(en|fr|ar)$')):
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
                    lang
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
    async def status():
        now = time.time()
        active_devices = sum(
            st.get('state') in ('live', 'connected')
            and now-st.get('last_seen', 0) <= 5
            for st in service.devices.values()
        )
        return {'ready':service.ready,'depth':service.depth.status,'analysis':dict(service.analyzer.status, privacy=service.privacy.status),'answer_mode':service.assistant.configuration(), 'detailed_vision':bool(service.settings.detail_model),
                'retention_minutes':service.settings.keep_minutes,
                'queue_size':service.queue.qsize(),
                'processing': {
                    'queue_size': service.queue.qsize(),
                    'queue_capacity': MAX_ACTIVE_DEVICES,
                    'pending_devices': len(service.pending),
                    'active_devices': active_devices,
                    'device_limit': MAX_ACTIVE_DEVICES,
                },
                'devices':{k:dict(v) for k,v in service.devices.items()}}

    @api.get('/devices/{device}/assistance')
    async def assistance(device: str, lang: Literal['en','fr','ar']='en'):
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
    async def depth_probe(device: str, label: str = Query(default='chair', max_length=40)):
        """Measure `label` in the newest fresh frame and return every number needed to judge the result.

        For calibration with a tape measure (scripts/probe_distance.py). Stores nothing, returns no image.
        """
        data = SimpleNamespace(device=device, question=f'how far is the {label}', since=None, until=None, mode='live')
        generation = service.generation.get(device, 0)
        now = time.time()
        frame, held, fresh = service.depth_candidate(data, generation, now)
        if frame is None:
            return {'ok': False, 'reason': f'no fresh frame contains "{label}" ({fresh} fresh of {held} held)'}
        wanted = [o for o in frame['objects'] if select_objects(data.question, [o])]
        started = time.perf_counter()
        measurement = await asyncio.to_thread(service.depth.estimate, device, generation, frame['image'], wanted, frame['ts'])
        return {'ok': 'error' not in measurement, 'error': measurement.get('error'), 'label': label,
                'frame_age_at_question_s': round(now - frame['ts'], 2), 'inference_ms': measurement.get('inference_ms'),
                'depth_scale': service.settings.depth_scale, 'build': BUILD, 'wall_ms': round((time.perf_counter()-started)*1000),
                'objects': [{k: o.get(k) for k in ('label', 'confidence', 'box', 'position', 'area_ratio', 'distance_m', 'distance_m_raw',
                                                    'p10_m', 'p25_m', 'median_all_m', 'depth_spread_m', 'depth_samples', 'image_size')}
                            for o in measurement.get('objects', [])]}

    @api.get('/diagnostics')
    async def diagnostics():
        from . import speech
        return {'build': BUILD, 'depth': service.depth.status, 'depth_scale': service.settings.depth_scale,
                'speech_model_loaded': speech.get_speech_model.cache_info().currsize > 0,
                'image_model_slow': service.assistant._vision_slow(), 'detector': service.analyzer.status.get('objects'),
                'devices': {k: {f: v.get(f) for f in ('state', 'quality', 'analysis_ms', 'received', 'dropped')} for k, v in service.devices.items()}}

    @api.get('/config')
    async def config():
        return {'iceServers':service.settings.ice_servers,'retention_minutes':service.settings.keep_minutes}

    @api.get('/devices')
    async def devices():
        records = {d['device']:d for d in await asyncio.to_thread(service.db.devices)}
        for device,st in service.devices.items():
            records.setdefault(device,{'device':device,'frames':0,'last_frame':0}).update(st)
        return list(records.values())

    @api.post('/usb/start')
    async def usb_start(device: str = Query(pattern=DEVICE_PATTERN)):
        if len(service.peers) + len(service.usb_sessions) >= MAX_ACTIVE_DEVICES and device not in service.peers and device not in service.usb_sessions:
            raise HTTPException(429, f'Demo limit: {MAX_ACTIVE_DEVICES} devices.')
        await service.stop_peer(device)
        session = uuid.uuid4().hex
        service.usb_sessions[device] = session
        service.status(device).update(state='connecting', last_seen=time.time(), sampled_at=0)
        return {'session': session}

    @api.post('/usb/stop')
    async def usb_stop(device: str = Query(pattern=DEVICE_PATTERN), session: str = Query(pattern=r'^[a-f0-9]{32}$')):
        if service.usb_sessions.get(device) == session:
            await service.stop_peer(device)
        return {'ok': True}

    @api.post('/usb/frame')
    async def usb_frame(request: Request, device: str = Query(pattern=DEVICE_PATTERN),
                        session: str = Query(pattern=r'^[a-f0-9]{32}$'), rotation: int = 0, heading: float | None = Query(default=None, ge=-180, le=180)):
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
        st.update(state='live', last_seen=now, received=st['received']+1)
        st['heading'] = heading
        service.latest[device] = jpeg, now
        if now-st['sampled_at'] >= 1:
            st['sampled_at'] = now
            service.sample(device, image, now, (heading, session) if heading is not None else None)
        return {'received': st['received'], 'saved': st['saved']}

    @api.post('/rtc/offer')
    async def offer(data: Offer):
        if len(service.peers)+len(service.usb_sessions)>=MAX_ACTIVE_DEVICES and data.device not in service.peers and data.device not in service.usb_sessions:
            raise HTTPException(429,f'Demo limit: {MAX_ACTIVE_DEVICES} devices.')
        await service.stop_peer(data.device)
        ice = [RTCIceServer(**x) for x in service.settings.ice_servers]
        pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))
        service.peers[data.device] = pc
        service.status(data.device)['state'] = 'connecting'

        @pc.on('track')
        def on_track(track):
            if track.kind=='video':
                task = asyncio.create_task(service.receive(data.device,track,pc))
                service.receive_tasks.add(task)
                task.add_done_callback(service.receive_tasks.discard)

        @pc.on('connectionstatechange')
        async def on_state():
            if service.peers.get(data.device) is pc:
                service.status(data.device)['state'] = pc.connectionState
                if pc.connectionState in ('failed','closed'):
                    await service.stop_peer(data.device)

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=data.sdp,type=data.type))
            await pc.setLocalDescription(await pc.createAnswer())
        except Exception as e:
            await service.stop_peer(data.device)
            raise HTTPException(400,'Invalid or unsupported WebRTC offer.') from e

        async def expire_unconnected():
            await asyncio.sleep(25)
            if service.peers.get(data.device) is pc and pc.connectionState!='connected':
                await service.stop_peer(data.device)
        task = asyncio.create_task(expire_unconnected())
        service.receive_tasks.add(task)
        task.add_done_callback(service.receive_tasks.discard)
        return {'sdp':pc.localDescription.sdp,'type':pc.localDescription.type}

    @api.post('/devices/{device}/stop')
    async def stop(device: str):
        await service.stop_peer(device)
        return {'ok':True}

    @api.get('/devices/{device}/preview')
    async def preview(device: str, request: Request):
        pair = service.shared_latest.get(device)
        if not pair or time.time()-pair[1] > 5:
            raise HTTPException(503, 'No current face-filtered image is available.')
        async def stream():
            last = 0
            while not await request.is_disconnected():
                # Stop when auth expires or the stream disappears.
                if service.sessions.get(request.cookies.get('worldlens',''),0)<time.time():
                    return
                pair = service.shared_latest.get(device)
                if not pair or time.time()-pair[1]>5:
                    return
                if pair[1]!=last:
                    last = pair[1]
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+pair[0]+b'\r\n'
                await asyncio.sleep(.2)
        return StreamingResponse(stream(),media_type='multipart/x-mixed-replace; boundary=frame')

    @api.get('/frames')
    async def frames(device: str = Query(pattern=DEVICE_PATTERN), since: float | None=None, until: float | None=None, q: str=Query(default='',max_length=1000), limit: int=Query(default=40,ge=1,le=100)):
        cutoff = time.time()-service.settings.keep_minutes*60
        if q:
            rows = await asyncio.to_thread(retrieval.retrieve,service.db,service.analyzer,device,q,'search',service.settings.keep_minutes,since,until,limit)
        else:
            rows = await asyncio.to_thread(service.db.frames,device,max(cutoff,since or 0),until,limit)
        return [public_frame(f) for f in rows]

    @api.get('/frames/{frame_id}/image')
    async def frame_image(frame_id: str):
        f = await asyncio.to_thread(service.db.frame,frame_id)
        if not f or f['ts']<time.time()-service.settings.keep_minutes*60:
            raise HTTPException(404,'Frame expired or deleted.')
        try:
            protected = await asyncio.to_thread(service.privacy.protect_bytes, Path(f['path']).read_bytes())
        except (PrivacyError, OSError) as exc:
            raise HTTPException(503, 'Face privacy unavailable; image sharing is blocked.') from exc
        return Response(protected.jpeg, media_type='image/jpeg')

    @api.get('/questions')
    async def questions(device: str = Query(pattern=DEVICE_PATTERN)):
        return [q for q in await asyncio.to_thread(service.db.questions,device) if q['ts']>=time.time()-service.settings.keep_minutes*60]

    @api.post('/ask')
    async def ask(data: Question):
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
            elif not distance_question:
                target = guidance.target_for(data.question) if not policy_reply(data.question, data.lang) else None
                if target and wants_text(data.question):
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
            elif not urgent_question:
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
                        model_frames = [{**f, '_image_bytes':Path(f['path']).read_bytes()} for f in hits]
                        # Preserve a fresh image for reasoning when quality/dedup gates skipped storage.
                        if data.mode == 'live' and (not hits or wants_text(data.question)):
                            preview = service.latest.get(data.device)
                            if preview and time.time()-preview[1] < 2 and (not hits or preview[1] > hits[0]['ts'] + .5) and (data.since is None or preview[1] >= data.since) and (data.until is None or preview[1] <= data.until):
                                model_frames = [dict(_image_bytes=preview[0], ts=preview[1], objects=[], ocr='')]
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
    async def import_image(request: Request, device: str=Query(default='dataset',pattern=DEVICE_PATTERN)):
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
    async def clear_history(device: str):
        await service.stop_peer(device)
        async with service.work_lock:
            service.generation[device] = service.generation.get(device,0)+1
            await asyncio.to_thread(service.db.clear_device,device)
            service.previous.pop(device,None)
            service.saved_at.pop(device,None)
        return {'ok':True}

    app.include_router(api)
    app.mount('/assets',StaticFiles(directory=ROOT/'client'),name='assets')

    @app.get('/')
    async def index():
        return FileResponse(ROOT/'client/index.html')

    @app.get('/dashboard')
    async def dashboard():
        return FileResponse(ROOT/'client/dashboard.html')

    return app
