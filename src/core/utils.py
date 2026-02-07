import os
import json
import hashlib
from typing import Any

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()

def load_json(path: str, default: Any):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default

def save_json(path: str, data: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
