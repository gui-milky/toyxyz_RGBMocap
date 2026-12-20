"""Configuration and cloud-safe status readers for Google Colab Pro offloading.

This module MUST NOT open, read, or hash files inside `<drive_root>/models/`
so that Google Drive for Desktop in "Stream files" mode never downloads
multi-GB AI checkpoints to the user's local machine.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .paths import HOME
from .storage import atomic_json

SETTINGS_FILE = HOME / 'colab_settings.json'
HEARTBEAT_MAX_AGE_SECONDS = 120.0

COLAB_UNSUPPORTED_TOOLS = frozenset({'mamma', 'prompthmr', 'gemx', 'vidihand2'})

COLAB_SUPPORTED_STAGES = frozenset({
    'diagnose',
    'download',
    'refresh_models',
    'track',
    'pva',
    'features',
    'gvhmr',
    'refine',
    'footmr',
    'handflow',
    'correct',
    'export',
    'people',
    'sam31_people',
    'person',
    'flow_camera',
    'flow_features',
    'flowhmr',
    'flow_export',
    'exmr_preprocess',
    'exmr_features',
    'exmr',
    'flow_batch',
    'exmr_batch',
    'gvhmr_batch',
    'face_track',
    'mesh',
    'rig',
})

LOCAL_THIN_STAGES = frozenset({
    'prepare',
    'save_fbx',
    'copy_bvh',
    'save_blend',
    'save_blend_scene',
    'stream_reference',
    'save_project',
    'object_fbx',
})


def is_thin_build() -> bool:
    return os.environ.get('RGB_MOCAP_THIN_BUILD') == '1'


def detect_default_drive_root() -> str:
    """Best-effort detection of Google Drive for Desktop folder on Windows/POSIX."""
    candidates: list[Path] = []
    if os.name == 'nt':
        for letter in ('G', 'H', 'I', 'J', 'K', 'F', 'E', 'D'):
            candidates.append(Path(f'{letter}:\\My Drive'))
    else:
        candidates.append(Path.home() / 'Google Drive' / 'My Drive')
    for base in candidates:
        try:
            if base.is_dir():
                return str(base / 'RGBMoCap')
        except OSError:
            continue
    return str(Path('G:/My Drive/RGBMoCap') if os.name == 'nt' else Path.home() / 'Google Drive/My Drive/RGBMoCap')


def default_settings() -> dict:
    return {
        'version': 1,
        'backend': 'colab' if is_thin_build() else 'local',
        'drive_root': detect_default_drive_root(),
        'poll_interval_ms': 1500,
        'auto_cleanup_jobs': True,
    }


def _settings_path() -> Path:
    return Path(os.environ.get('RGB_MOCAP_DATA', HOME)).resolve() / 'colab_settings.json'


def load_settings() -> dict:
    defaults = default_settings()
    path = _settings_path()
    try:
        if path.is_file() and path.stat().st_size <= 65536:
            loaded = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                merged = dict(defaults)
                for key in ('backend', 'drive_root', 'poll_interval_ms', 'auto_cleanup_jobs'):
                    if key in loaded:
                        merged[key] = loaded[key]
                if merged['backend'] not in ('local', 'colab'):
                    merged['backend'] = defaults['backend']
                try:
                    merged['poll_interval_ms'] = max(500, min(10000, int(merged['poll_interval_ms'])))
                except (TypeError, ValueError):
                    merged['poll_interval_ms'] = 1500
                merged['auto_cleanup_jobs'] = bool(merged['auto_cleanup_jobs'])
                merged['drive_root'] = str(merged['drive_root'] or defaults['drive_root'])
                return merged
    except (OSError, ValueError):
        pass
    return defaults


def save_settings(settings: dict) -> dict:
    merged = load_settings()
    for key in ('backend', 'drive_root', 'poll_interval_ms', 'auto_cleanup_jobs'):
        if key in settings:
            merged[key] = settings[key]
    if merged['backend'] not in ('local', 'colab'):
        raise ValueError(f"Unsupported backend: {merged['backend']}")
    merged['poll_interval_ms'] = max(500, min(10000, int(merged['poll_interval_ms'])))
    merged['auto_cleanup_jobs'] = bool(merged['auto_cleanup_jobs'])
    merged['drive_root'] = str(merged['drive_root']).strip()
    atomic_json(_settings_path(), merged)
    return merged


def is_colab_mode() -> bool:
    override = os.environ.get('RGB_MOCAP_BACKEND')
    if override in ('local', 'colab'):
        return override == 'colab'
    return load_settings().get('backend') == 'colab'


def drive_root_path(settings: dict | None = None) -> Path | None:
    cfg = settings if settings is not None else load_settings()
    raw = str(cfg.get('drive_root') or '').strip()
    if not raw:
        return None
    return Path(raw)


def _read_small_json(path: Path, max_bytes: int = 1024 * 1024) -> dict | None:
    try:
        if not path.is_file():
            return None
        if path.stat().st_size > max_bytes:
            return None
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def worker_heartbeat(drive_root: Path | None = None, *, max_age: float = HEARTBEAT_MAX_AGE_SECONDS) -> dict | None:
    """Read `<drive_root>/status/worker_heartbeat.json` and evaluate freshness."""
    root = drive_root if drive_root is not None else drive_root_path()
    if root is None:
        return None
    data = _read_small_json(root / 'status' / 'worker_heartbeat.json', max_bytes=65536)
    if not data:
        return None
    ts = data.get('timestamp')
    now = time.time()
    age = (now - float(ts)) if isinstance(ts, (int, float)) else float('inf')
    online = 0 <= age <= max_age or (-30 <= age < 0)
    return {**data, 'age_seconds': round(age, 1), 'online': online}


def format_heartbeat_label(heartbeat: dict | None, drive_root: Path | None = None) -> tuple[str, bool]:
    """Return `(human_text, is_online)` for the sidebar status badge."""
    if drive_root is None or not str(drive_root).strip():
        return 'Select Google Drive folder (e.g. G:\\My Drive\\RGBMoCap)', False
    if not drive_root.exists():
        return f'Drive folder not found yet: {drive_root}', False
    if heartbeat is None:
        return 'Colab Offline · Start RGBMoCap_Colab_Worker.ipynb', False
    if not heartbeat.get('online'):
        age = heartbeat.get('age_seconds', '?')
        return f'Colab Offline (last seen {age}s ago)', False
    gpu = heartbeat.get('gpu') or 'GPU'
    vram = heartbeat.get('vram_gib')
    vram_text = f' {vram:.0f} GB' if isinstance(vram, (int, float)) and vram > 0 else ''
    job = heartbeat.get('active_job')
    busy_text = ' · Busy' if job else ' · Ready'
    return f'Colab Online · {gpu}{vram_text}{busy_text}', True


_MODELS_CACHE: dict[str, tuple[float, dict | None]] = {}


def remote_models_status(drive_root: Path | None = None, *, cache_ttl: float = 2.0) -> dict[str, dict] | None:
    """Read `<drive_root>/status/models_status.json` ONLY.

    Never inspects `<drive_root>/models/`, preserving Google Drive Stream-only
    behavior with zero local model downloads.
    """
    root = drive_root if drive_root is not None else drive_root_path()
    if root is None:
        return None
    key = str(root)
    now = time.monotonic()
    cached = _MODELS_CACHE.get(key)
    if cached and (now - cached[0]) < cache_ttl:
        return cached[1]
    data = _read_small_json(root / 'status' / 'models_status.json', max_bytes=2 * 1024 * 1024)
    models = data.get('models') if isinstance(data, dict) else None
    result = models if isinstance(models, dict) else None
    _MODELS_CACHE[key] = (now, result)
    return result


def invalidate_models_status_cache() -> None:
    _MODELS_CACHE.clear()


def remote_model_ready(model_key: str, drive_root: Path | None = None) -> bool:
    status = remote_models_status(drive_root)
    if not status:
        return False
    entry = status.get(model_key)
    return bool(isinstance(entry, dict) and entry.get('ready'))


def should_run_on_colab(stage: str, args: list[str] | tuple[str, ...] = ()) -> bool:
    if not is_colab_mode():
        return False
    if stage == 'prepare':
        return '--rife-interpolation' in args
    return stage in COLAB_SUPPORTED_STAGES


def is_local_thin_stage(stage: str, args: list[str] | tuple[str, ...] = ()) -> bool:
    if stage == 'prepare':
        return '--rife-interpolation' not in args
    return stage in LOCAL_THIN_STAGES


def colab_notebook_path() -> Path:
    from .paths import ROOT
    return ROOT / 'colab' / 'RGBMoCap_Colab_Worker.ipynb'
