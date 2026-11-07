"""Explicit one-time public model download; never runs on server startup."""
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    print('Downloading Apache-2.0 SmolVLM-500M for optional CPU questions (~1 GB); no camera data is uploaded.')
    snapshot_download('HuggingFaceTB/SmolVLM-500M-Instruct',revision='a7da5b986cb59b408707209984f360a5f4ad7e47',local_dir=ROOT/'models/smolvlm-500m',allow_patterns=['*.json','*.txt','*.model','*.safetensors','README.md','LICENSE'])
    print('Downloaded. Run scripts/benchmark_scene.py --vision before enabling LOCAL_DETAIL_MODEL.')
