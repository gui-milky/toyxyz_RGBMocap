"""Verify Colab mode NEVER accesses `<drive_root>/models/` (Stream-files safe)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from mocap import colab_config, model_manager, models


def test_colab_models_never_touch_drive_models_dir(tmp_path: Path, monkeypatch):
    drive_root = tmp_path / 'drive'
    status_dir = drive_root / 'status'
    models_dir = drive_root / 'models'
    status_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    status_payload = {
        'version': 1,
        'updated_at': 1234567890.0,
        'models': {
            'exmr': {'ready': True, 'size': 235766520, 'relative': 'exmr/exmr.safetensors'},
            'smplx': {'ready': False, 'size': 0, 'relative': 'body_models/smplx/SMPLX_NEUTRAL.npz'},
        },
    }
    (status_dir / 'models_status.json').write_text(json.dumps(status_payload), encoding='utf-8')

    monkeypatch.setenv('RGB_MOCAP_DATA', str(tmp_path / 'appdata'))
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'colab')
    colab_config.save_settings({'backend': 'colab', 'drive_root': str(drive_root)})
    colab_config.invalidate_models_status_cache()

    # Guard os.stat / os.lstat so any touch inside `<drive_root>/models` fails the test.
    forbidden_prefix = os.path.normcase(os.path.abspath(str(models_dir)))
    real_stat = os.stat
    real_lstat = os.lstat

    def _is_forbidden(path) -> bool:
        try:
            raw = os.path.normcase(os.path.abspath(os.fspath(path)))
        except TypeError:
            return False
        return raw == forbidden_prefix or raw.startswith(forbidden_prefix + os.sep)

    def guarded_stat(path, *args, **kwargs):
        if _is_forbidden(path):
            raise AssertionError(f'Forbidden access to Drive models directory: {path}')
        return real_stat(path, *args, **kwargs)

    def guarded_lstat(path, *args, **kwargs):
        if _is_forbidden(path):
            raise AssertionError(f'Forbidden lstat on Drive models directory: {path}')
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', guarded_stat)
    monkeypatch.setattr(os, 'lstat', guarded_lstat)

    assert models.ready(models.BY_KEY['exmr']) is True
    assert models.ready(models.BY_KEY['smplx']) is False

    installed = model_manager.installed_models()
    assert [m.key for m in installed] == ['exmr']
    assert model_manager.installed_files(models.BY_KEY['exmr']) == ()
