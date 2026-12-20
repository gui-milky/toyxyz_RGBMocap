"""Tests for selective sync, zip-slip protection, and NTFS mtime tolerance."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from mocap.colab_sync import pack_outputs, unpack_job_outputs
from mocap.result_artifacts import artifacts_current, stat_matches


def test_stat_matches_ntfs_tolerance():
    assert stat_matches([100, 1_700_000_000_123_456_789], [100, 1_700_000_000_123_456_700])
    assert not stat_matches([101, 1_700_000_000_123_456_700], [100, 1_700_000_000_123_456_700])
    assert not stat_matches([100, 1_700_000_000_123_456_789], [100, 1_700_000_000_123_450_000])


def test_selective_pack_and_artifacts_current_without_local_smplx(tmp_path: Path, monkeypatch):
    remote_proj = tmp_path / 'remote'
    remote_proj.mkdir()
    (remote_proj / 'project.json').write_text(json.dumps({'fps': 30, 'pipeline': {'model': 'gvhmr'}}), encoding='utf-8')
    (remote_proj / 'hmr4d_results.pt').write_bytes(b'PT_SOURCE')
    (remote_proj / 'features.pt').write_bytes(b'HUGE_INTERMEDIATE_CACHE')
    (remote_proj / 'gvhmr_keypoints.pt').write_bytes(b'KEYPOINTS_CACHE')
    (remote_proj / 'input.mp4').write_bytes(b'VIDEO_DATA')
    (remote_proj / 'initial_joints.npz').write_bytes(b'JOINTS')
    (remote_proj / 'initial_motion.bvh').write_text('HIERARCHY\n', encoding='ascii')
    (remote_proj / 'initial_mesh_frames.npy').write_bytes(b'FRAMES')

    src_st = (remote_proj / 'hmr4d_results.pt').stat()
    (remote_proj / 'initial_mesh.json').write_text(
        json.dumps({
            'version': 1,
            'frames_file': 'initial_mesh_frames.npy',
            'source_size': src_st.st_size,
            'source_mtime_ns': src_st.st_mtime_ns,
            'model_size': 999999,
            'model_mtime_ns': 123456789,
        }),
        encoding='utf-8',
    )
    outputs = {
        name: [(remote_proj / name).stat().st_size, (remote_proj / name).stat().st_mtime_ns]
        for name in ('initial_joints.npz', 'initial_motion.bvh', 'initial_mesh.json', 'initial_mesh_frames.npy')
    }
    (remote_proj / 'initial_artifacts.json').write_text(
        json.dumps({
            'version': 1,
            'source_stat': [src_st.st_size, src_st.st_mtime_ns],
            'fps': 30,
            'model_stat': [999999, 123456789],
            'outputs': outputs,
        }),
        encoding='utf-8',
    )

    job_dir = tmp_path / 'job'
    meta = pack_outputs(remote_proj, job_dir / 'outputs.zip')
    assert 'features.pt' not in meta['file_stats']
    assert 'gvhmr_keypoints.pt' not in meta['file_stats']
    assert 'input.mp4' not in meta['file_stats']
    assert 'initial_joints.npz' in meta['file_stats']
    assert 'initial_mesh_frames.npy' in meta['file_stats']
    assert 'initial_artifacts.json' in meta['file_stats']

    local_proj = tmp_path / 'local'
    unpack_job_outputs({'job_id': 'j1', **meta}, job_dir, local_proj)
    assert not (local_proj / 'features.pt').exists()
    assert (local_proj / 'colab_remote_receipt.json').is_file()

    # Point MODELS at an empty directory so SMPLX_NEUTRAL.npz does not exist locally.
    monkeypatch.setenv('RGB_MOCAP_DATA', str(tmp_path / 'empty_data'))
    assert artifacts_current(local_proj, 'initial') is True


def test_unpack_blocks_zip_slip(tmp_path: Path):
    job_dir = tmp_path / 'job'
    job_dir.mkdir()
    bad_zip = job_dir / 'outputs.zip'
    with zipfile.ZipFile(bad_zip, 'w') as zf:
        zf.writestr('../evil.txt', 'boom')
    with pytest.raises(ValueError):
        unpack_job_outputs({'outputs_zip': 'outputs.zip'}, job_dir, tmp_path / 'local')
    assert not (tmp_path / 'evil.txt').exists()
