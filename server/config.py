from dataclasses import dataclass, field
from pathlib import Path
import json
import os
import secrets
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
YOLO_WORLD_WEIGHTS = ROOT / 'models/yolov8s-worldv2.pt'
DEFAULT_FACE_MODEL = ROOT / 'models/privacy/face_detection_yunet_2026may.onnx'
load_dotenv(ROOT / '.env')

@dataclass
class Settings:
    mysql_host: str = field(default_factory=lambda: os.getenv('MYSQL_HOST', '127.0.0.1'))
    mysql_port: int = field(default_factory=lambda: int(os.getenv('MYSQL_PORT', '3306')))
    mysql_user: str = field(default_factory=lambda: os.getenv('MYSQL_USER', 'worldlens'))
    mysql_password: str = field(default_factory=lambda: os.getenv('MYSQL_PASSWORD', ''), repr=False)
    mysql_database: str = field(default_factory=lambda: os.getenv('MYSQL_DATABASE', 'worldlens'))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv('DATA_DIR', str(ROOT / 'data'))))
    token: str = field(default_factory=lambda: os.getenv('APP_TOKEN', ''), repr=False)
    keep_minutes: int = field(default_factory=lambda: max(1, int(os.getenv('KEEP_MINUTES', '10'))))
    max_frames: int = field(default_factory=lambda: max(10, int(os.getenv('MAX_FRAMES', '1500'))))
    vision: bool = field(default_factory=lambda: os.getenv('ENABLE_VISION', 'true').lower() == 'true')
    semantic: bool = field(default_factory=lambda: os.getenv('ENABLE_SEMANTIC', 'true').lower() == 'true')
    face_model: Path = field(default_factory=lambda: Path(os.getenv('FACE_DETECTOR_MODEL') or DEFAULT_FACE_MODEL))
    ice_servers: list = field(default_factory=lambda: json.loads(os.getenv('ICE_SERVERS', '[]')))
    # Zero follows incoming frames; positive values cap protected preview only.
    preview_max_fps: float = field(default_factory=lambda: max(0, min(120, float(os.getenv('PREVIEW_MAX_FPS', '0')))))
    vlm_base: str = field(default_factory=lambda: os.getenv('VLM_BASE_URL', '').rstrip('/'))
    vlm_model: str = field(default_factory=lambda: os.getenv('VLM_MODEL', ''))
    vlm_key: str = field(default_factory=lambda: os.getenv('VLM_API_KEY', os.getenv('HF_TOKEN', '')), repr=False)
    detail_model: str = field(default_factory=lambda: os.getenv('LOCAL_DETAIL_MODEL', ''))
    allow_remote: bool = field(default_factory=lambda: os.getenv('ALLOW_REMOTE_AI', 'false').lower() == 'true')

    depth_enabled: bool = field(default_factory=lambda: os.getenv('ENABLE_DEPTH', 'false').lower() == 'true')
    # Large is more accurate after correction (7.9% vs 11.1% mean error on held-out NYU images) and is
    # used when downloaded (scripts/setup_depth.py --large); without a GPU the worker falls back to Small.
    depth_model_dir: Path = field(default_factory=lambda: Path(os.getenv('DEPTH_MODEL_DIR') or str(
        ROOT/'models/depth-anything-v2-metric-indoor-large'
        if (ROOT/'models/depth-anything-v2-metric-indoor-large/config.json').is_file()
        else ROOT/'models/depth-anything-v2-metric-indoor-small')))
    depth_device: str = field(default_factory=lambda: os.getenv('DEPTH_DEVICE', 'auto').strip().lower())  # auto | cuda | cpu
    depth_threads: int = field(default_factory=lambda: max(1, min(4, int(os.getenv('DEPTH_CPU_THREADS', '2')))))
    depth_timeout: float = field(default_factory=lambda: min(15, max(1, float(os.getenv('DEPTH_TIMEOUT_SECONDS', '8')))))
    depth_max_age: float = field(default_factory=lambda: min(5, max(1, float(os.getenv('DEPTH_MAX_AGE_SECONDS', '3')))))
    # Only set after measuring real distances (scripts/calibrate_depth.py). 1.0 = the model's own meters.
    # Seconds between live detector samples; None = 1/3 s on a GPU, 1 s on a CPU (server/main.py).
    analysis_interval: float | None = field(default_factory=lambda: (
        min(5.0, max(.1, float(os.environ['ANALYSIS_INTERVAL_SECONDS'])))
        if os.getenv('ANALYSIS_INTERVAL_SECONDS', '').strip() else None))
    # None = use the loaded depth model's measured correction (server/depth.py DEFAULT_SCALE).
    # Set DEPTH_SCALE only from a tape-measure calibration of your own phone (scripts/calibrate_depth.py).
    depth_scale: float | None = field(default_factory=lambda: (
        min(2.0, max(.5, float(os.environ['DEPTH_SCALE']))) if os.getenv('DEPTH_SCALE', '').strip() else None))
    depth_min_interval: float = field(default_factory=lambda: max(1, float(os.getenv('DEPTH_MIN_INTERVAL_SECONDS', '2'))))

    depth_init_timeout: float = field(default_factory=lambda: max(5, min(600, float(os.getenv('DEPTH_INIT_TIMEOUT_SECONDS', '45')))))
    depth_init_max_attempts: int = field(default_factory=lambda: max(1, min(5, int(os.getenv('DEPTH_INIT_MAX_ATTEMPTS', '3')))))
    depth_retry_cooldown: float = field(default_factory=lambda: max(10, float(os.getenv('DEPTH_RETRY_COOLDOWN_SECONDS', '60'))))
    depth_answer_max_age: float = field(default_factory=lambda: max(1, min(30, float(os.getenv('DEPTH_ANSWER_MAX_AGE_SECONDS', '5')))))
    detail_frame_max_age: float = field(default_factory=lambda: max(3, min(60, float(os.getenv('DETAIL_FRAME_MAX_AGE_SECONDS', '15')))))
    detail_image_max_edge: int = field(default_factory=lambda: max(256, min(4096, int(os.getenv('DETAIL_IMAGE_MAX_EDGE', '1600')))))

    def prepare(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / 'frames').mkdir(exist_ok=True)
        if not self.token:
            path = self.data_dir / '.access-code'
            if path.exists():
                self.token = path.read_text().strip()
            else:
                self.token = secrets.token_urlsafe(18)
                path.write_text(self.token)
                try:
                    path.chmod(0o600)
                except OSError:
                    pass
