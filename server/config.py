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
    token: str = field(default_factory=lambda: os.getenv('APP_TOKEN', ''))
    keep_minutes: int = field(default_factory=lambda: max(1, int(os.getenv('KEEP_MINUTES', '10'))))
    max_frames: int = field(default_factory=lambda: max(10, int(os.getenv('MAX_FRAMES', '1500'))))
    vision: bool = field(default_factory=lambda: os.getenv('ENABLE_VISION', 'true').lower() == 'true')
    semantic: bool = field(default_factory=lambda: os.getenv('ENABLE_SEMANTIC', 'true').lower() == 'true')
    face_model: Path = field(default_factory=lambda: Path(os.getenv('FACE_DETECTOR_MODEL') or DEFAULT_FACE_MODEL))
    ice_servers: list = field(default_factory=lambda: json.loads(os.getenv('ICE_SERVERS', '[]')))
    vlm_base: str = field(default_factory=lambda: os.getenv('VLM_BASE_URL', '').rstrip('/'))
    vlm_model: str = field(default_factory=lambda: os.getenv('VLM_MODEL', ''))
    vlm_key: str = field(default_factory=lambda: os.getenv('VLM_API_KEY', os.getenv('HF_TOKEN', '')))
    detail_model: str = field(default_factory=lambda: os.getenv('LOCAL_DETAIL_MODEL', ''))
    allow_remote: bool = field(default_factory=lambda: os.getenv('ALLOW_REMOTE_AI', 'false').lower() == 'true')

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
