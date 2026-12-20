"""End-to-end tests for ColabJobProcess <-> colab_worker.py (--mock-executor)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

from mocap.colab_bridge import ColabJobProcess
from mocap.colab_config import format_heartbeat_label, worker_heartbeat

ROOT = Path(__file__).resolve().parents[1]


def _ensure_qt_app() -> QCoreApplication:
    app = QCoreApplication.instance()
    if app is None:
        app = QCoreApplication(sys.argv[:1])
    return app


def _wait_until(predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    app = _ensure_qt_app()
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _start_mock_worker(drive_root: Path, work_root: Path, data_root: Path, max_jobs: int = 1) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            str(ROOT / 'colab' / 'colab_worker.py'),
            '--drive-root', str(drive_root),
            '--repo-root', str(ROOT),
            '--work-root', str(work_root),
            '--data-root', str(data_root),
            '--poll-interval', '0.1',
            '--mock-executor',
            '--max-jobs', str(max_jobs),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_coalesced_multistage_job_and_heartbeat(tmp_path: Path):
    app = _ensure_qt_app()
    drive_root = tmp_path / 'drive'
    work_root = tmp_path / 'work'
    data_root = tmp_path / 'data'
    project = tmp_path / 'local_proj'
    project.mkdir()
    (project / 'project.json').write_text(json.dumps({'fps': 30, 'pipeline': {'model': 'gvhmr'}}), encoding='utf-8')
    (project / 'input.mp4').write_bytes(b'FAKE_MP4_BYTES')

    worker = _start_mock_worker(drive_root, work_root, data_root, max_jobs=1)
    try:
        assert _wait_until(lambda: (worker_heartbeat(drive_root) or {}).get('online') is True, timeout_s=10.0)
        hb = worker_heartbeat(drive_root)
        label, online = format_heartbeat_label(hb, drive_root)
        assert online is True
        assert 'Mock L4' in label

        job = ColabJobProcess(
            [
                ('track', ['--project', str(project)]),
                ('gvhmr', ['--project', str(project)]),
                ('export', ['--project', str(project), '--result', 'initial']),
            ],
            local_project=project,
            drive_root=drive_root,
            poll_interval_ms=100,
            auto_cleanup=True,
        )
        stdout_lines: list[str] = []
        result_holder: dict = {}
        loop = QEventLoop()

        def on_stdout():
            data = bytes(job.readAllStandardOutput()).decode('utf-8', errors='replace')
            stdout_lines.extend(line for line in data.splitlines() if line.strip())

        def on_finished(code, status):
            on_stdout()
            result_holder['code'] = code
            result_holder['status'] = status
            loop.quit()

        job.readyReadStandardOutput.connect(on_stdout)
        job.finished.connect(on_finished)
        QTimer.singleShot(15000, loop.quit)
        job.start_remote()
        loop.exec()

        assert result_holder.get('code') == 0, f'Expected exit 0, got {result_holder}; stdout={stdout_lines}'
        stages_seen = []
        for line in stdout_lines:
            if line.startswith('@@MOCAP@@'):
                ev = json.loads(line[len('@@MOCAP@@'):])
                if ev.get('type') == 'colab_stage':
                    stages_seen.append(ev['stage'])
        assert stages_seen == ['track', 'gvhmr', 'export']

        # Selective sync: outputs arrived, features.pt did NOT sync back.
        assert (project / 'initial_joints.npz').is_file()
        assert (project / 'initial_motion.bvh').is_file()
        assert (project / 'initial_mesh_frames.npy').is_file()
        assert (project / 'initial_artifacts.json').is_file()
        assert (project / 'colab_remote_receipt.json').is_file()
        assert not (project / 'features.pt').exists()

        # Deduplicated input video cache exists on Drive.
        cached_videos = list((drive_root / 'project_cache').rglob('input.mp4'))
        assert len(cached_videos) == 1
    finally:
        worker.terminate()
        worker.wait(timeout=5)


def test_cancel_flag_stops_job(tmp_path: Path):
    app = _ensure_qt_app()
    drive_root = tmp_path / 'drive'
    work_root = tmp_path / 'work'
    data_root = tmp_path / 'data'
    project = tmp_path / 'local_proj'
    project.mkdir()
    (project / 'project.json').write_text(json.dumps({'fps': 30}), encoding='utf-8')

    worker = _start_mock_worker(drive_root, work_root, data_root, max_jobs=1)
    try:
        assert _wait_until(lambda: (worker_heartbeat(drive_root) or {}).get('online') is True, timeout_s=10.0)
        job = ColabJobProcess(
            [('track', ['--project', str(project)]), ('gvhmr', ['--project', str(project)])],
            local_project=project,
            drive_root=drive_root,
            poll_interval_ms=80,
            auto_cleanup=False,
        )
        result_holder: dict = {}
        loop = QEventLoop()
        job.finished.connect(lambda code, status: (result_holder.update(code=code, status=status), loop.quit()))
        job.start_remote()
        QTimer.singleShot(120, job.kill)
        QTimer.singleShot(10000, loop.quit)
        loop.exec()

        assert result_holder.get('code') == 130
        assert job.job_dir is not None and (job.job_dir / 'cancel.flag').is_file()
    finally:
        worker.terminate()
        worker.wait(timeout=5)
