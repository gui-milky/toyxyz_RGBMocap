"""Drop-in QProcess replacement that dispatches jobs to Google Colab Pro via Drive."""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

from PySide6.QtCore import QByteArray, QObject, QProcess, QTimer, Signal

from .colab_config import (
    drive_root_path,
    invalidate_models_status_cache,
    load_settings,
    worker_heartbeat,
)
from .colab_sync import pack_job_inputs, unpack_job_outputs
from .storage import atomic_json

PREFIX = '@@MOCAP@@'


class ColabJobProcess(QObject):
    """Qt object mirroring the QProcess interface used by `MainWindow`."""

    started = Signal()
    readyReadStandardOutput = Signal()
    readyReadStandardError = Signal()
    finished = Signal(int, QProcess.ExitStatus)
    errorOccurred = Signal(QProcess.ProcessError)

    def __init__(
        self,
        stages: list[tuple[str, list[str]]],
        *,
        local_project: Path | None = None,
        env_vars: dict[str, str] | None = None,
        drive_root: Path | None = None,
        poll_interval_ms: int | None = None,
        auto_cleanup: bool | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        cfg = load_settings()
        self.stages = [(str(s), list(map(str, a or []))) for s, a in stages]
        self.local_project = Path(local_project) if local_project is not None else None
        self.env_vars = dict(env_vars or {})
        self.drive_root = Path(drive_root) if drive_root is not None else drive_root_path(cfg)
        self.poll_interval_ms = int(poll_interval_ms if poll_interval_ms is not None else cfg.get('poll_interval_ms', 1500))
        self.auto_cleanup = bool(auto_cleanup if auto_cleanup is not None else cfg.get('auto_cleanup_jobs', True))

        self.job_id = f'job-{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:8]}'
        self.job_dir: Path | None = None
        self._stdout_buf = bytearray()
        self._stderr_buf = bytearray()
        self._seen_events: set[str] = set()
        self._state = QProcess.NotRunning
        self._cancelling = False
        self._cancel_deadline = 0.0
        self._waiting_notice_sent = False
        self._last_heartbeat_check = 0.0

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(max(200, self.poll_interval_ms))
        self._poll_timer.timeout.connect(self._poll)

    # ---- QProcess-compatible API ----

    def state(self) -> QProcess.ProcessState:
        return self._state

    def processId(self) -> int:
        return 0

    def readAllStandardOutput(self) -> QByteArray:
        data = bytes(self._stdout_buf)
        self._stdout_buf.clear()
        return QByteArray(data)

    def readAllStandardError(self) -> QByteArray:
        data = bytes(self._stderr_buf)
        self._stderr_buf.clear()
        return QByteArray(data)

    def _emit_stdout_line(self, line: str) -> None:
        self._stdout_buf.extend((line.rstrip('\r\n') + '\n').encode('utf-8', errors='replace'))

    def _emit_event(self, kind: str, **payload) -> None:
        line = PREFIX + json.dumps({'type': kind, **payload}, ensure_ascii=False)
        self._emit_stdout_line(line)

    def _emit_stderr_line(self, line: str) -> None:
        self._stderr_buf.extend((line.rstrip('\r\n') + '\n').encode('utf-8', errors='replace'))

    def _flush_signals(self, had_out: bool, had_err: bool) -> None:
        if had_out or self._stdout_buf:
            self.readyReadStandardOutput.emit()
        if had_err or self._stderr_buf:
            self.readyReadStandardError.emit()

    # ---- Submission & lifecycle ----

    def start_remote(self) -> None:
        if self._state != QProcess.NotRunning:
            return
        if self.drive_root is None:
            self._emit_event('failed', message='Google Drive folder is not configured.')
            self._flush_signals(True, False)
            self.errorOccurred.emit(QProcess.FailedToStart)
            return
        try:
            self.drive_root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self._emit_event('failed', message=f'Cannot access Google Drive folder {self.drive_root}: {error}')
            self._flush_signals(True, False)
            self.errorOccurred.emit(QProcess.FailedToStart)
            return

        self._state = QProcess.Running
        self.started.emit()

        try:
            jobs_root = self.drive_root / 'jobs'
            jobs_root.mkdir(parents=True, exist_ok=True)
            self.job_dir = jobs_root / self.job_id
            (self.job_dir / 'events').mkdir(parents=True, exist_ok=True)

            stage_names = ', '.join(s for s, _ in self.stages)
            self._emit_event('progress', current=0, total=0, message=f'Uploading inputs to Google Drive ({stage_names})...')
            self._flush_signals(True, False)

            bundle_meta = pack_job_inputs(
                self.local_project,
                self.stages,
                self.job_dir,
                self.drive_root,
            )

            request_payload = {
                'version': 1,
                'job_id': self.job_id,
                'created_at': time.time(),
                'project_id': bundle_meta['project_id'],
                'stages': bundle_meta['stages'],
                'media_refs': bundle_meta['media_refs'],
                'bundle_zip': bundle_meta['bundle_zip'],
                'env': self.env_vars,
                'local_project_name': self.local_project.name if self.local_project is not None else None,
            }
            # Atomic publish: Colab worker only claims jobs once request.json exists.
            atomic_json(self.job_dir / 'request.json', request_payload)

            hb = worker_heartbeat(self.drive_root)
            if hb and hb.get('online'):
                gpu = hb.get('gpu') or 'Colab GPU'
                self._emit_event('progress', current=0, total=0, message=f'Submitted to Colab ({gpu}). Waiting for worker...')
            else:
                self._waiting_notice_sent = True
                self._emit_event(
                    'progress',
                    current=0,
                    total=0,
                    message='Waiting for Google Colab worker. Open RGBMoCap_Colab_Worker.ipynb and click Run All.',
                )
            self._flush_signals(True, False)
            self._poll_timer.start()
        except Exception as error:
            self._state = QProcess.NotRunning
            self._emit_stderr_line(str(error))
            self._emit_event('failed', message=f'Failed to submit Colab job: {error}')
            self._flush_signals(True, True)
            self.finished.emit(1, QProcess.NormalExit)

    def kill(self) -> None:
        if self._state == QProcess.NotRunning:
            return
        self._cancelling = True
        self._cancel_deadline = time.monotonic() + 5.0
        if self.job_dir is not None:
            try:
                atomic_json(self.job_dir / 'cancel.flag', {'cancelled_at': time.time(), 'job_id': self.job_id})
            except OSError:
                pass
        if not self._poll_timer.isActive():
            self._finish(130, QProcess.CrashExit)

    def _finish(self, code: int, status: QProcess.ExitStatus) -> None:
        self._poll_timer.stop()
        if self._state == QProcess.NotRunning:
            return
        self._state = QProcess.NotRunning
        self.finished.emit(code, status)

    def _drain_events(self) -> tuple[bool, bool]:
        had_out = False
        had_err = False
        if self.job_dir is None:
            return False, False
        events_dir = self.job_dir / 'events'
        if not events_dir.is_dir():
            return False, False
        try:
            entries = sorted(p for p in events_dir.iterdir() if p.suffix == '.json' and p.name not in self._seen_events)
        except OSError:
            return False, False
        for path in entries:
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                # File may still be syncing via Google Drive for Desktop; retry next tick.
                break
            self._seen_events.add(path.name)
            for line in payload.get('stdout') or ():
                rewritten = self._rewrite_remote_paths(str(line))
                self._emit_stdout_line(rewritten)
                had_out = True
            for line in payload.get('stderr') or ():
                self._emit_stderr_line(str(line))
                had_err = True
        return had_out, had_err

    def _rewrite_remote_paths(self, line: str) -> str:
        """Map `$PROJECT` placeholders in @@MOCAP@@ events back to local project path."""
        if not line.startswith(PREFIX) or self.local_project is None:
            return line
        try:
            event = json.loads(line[len(PREFIX):])
        except ValueError:
            return line
        if not isinstance(event, dict):
            return line
        changed = False
        for key in ('project', 'output', 'root'):
            val = event.get(key)
            if isinstance(val, str) and (val == '$PROJECT' or val.startswith('$PROJECT/')):
                suffix = val[len('$PROJECT'):].lstrip('/')
                event[key] = str((self.local_project / suffix) if suffix else self.local_project)
                changed = True
        if not changed:
            return line
        return PREFIX + json.dumps(event, ensure_ascii=False)

    def _cleanup_remote_job(self) -> None:
        if not self.auto_cleanup or self.job_dir is None:
            return
        try:
            shutil.rmtree(self.job_dir, ignore_errors=True)
        except OSError:
            pass

    def _poll(self) -> None:
        if self._state == QProcess.NotRunning or self.job_dir is None:
            return
        had_out, had_err = self._drain_events()

        complete_path = self.job_dir / 'complete.json'
        if complete_path.is_file():
            try:
                receipt = json.loads(complete_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                # Still syncing; try next tick.
                if had_out or had_err:
                    self._flush_signals(had_out, had_err)
                return

            # Drain any final chunk written right before complete.json.
            more_out, more_err = self._drain_events()
            had_out = had_out or more_out
            had_err = had_err or more_err

            status = receipt.get('status')
            if any(s in ('download', 'refresh_models') for s, _ in self.stages):
                invalidate_models_status_cache()

            if status == 'ok':
                try:
                    if receipt.get('outputs_zip') and self.local_project is not None:
                        self._emit_event('progress', current=0, total=0, message='Syncing outputs from Google Drive...')
                        had_out = True
                        unpack_job_outputs(receipt, self.job_dir, self.local_project)
                except Exception as error:
                    self._emit_stderr_line(str(error))
                    self._emit_event('failed', message=f'Failed to unpack Colab outputs: {error}')
                    self._flush_signals(True, True)
                    self._finish(1, QProcess.NormalExit)
                    return
                if had_out or had_err:
                    self._flush_signals(had_out, had_err)
                self._cleanup_remote_job()
                self._finish(0, QProcess.NormalExit)
                return

            if status == 'cancelled':
                if had_out or had_err:
                    self._flush_signals(had_out, had_err)
                self._cleanup_remote_job()
                self._finish(130, QProcess.CrashExit)
                return

            # Error path
            message = receipt.get('error') or 'Colab job failed.'
            if not any(s in ('download', 'refresh_models') for s, _ in self.stages) and self.local_project is not None and receipt.get('outputs_zip'):
                try:
                    unpack_job_outputs(receipt, self.job_dir, self.local_project)
                except Exception:
                    pass
            self._emit_event('failed', message=message)
            self._flush_signals(True, had_err)
            self._finish(int(receipt.get('exit_code') or 1), QProcess.NormalExit)
            return

        if self._cancelling and time.monotonic() >= self._cancel_deadline:
            self._emit_event('progress', current=0, total=0, message='Cancelled locally. Colab worker will stop when it sees cancel.flag.')
            self._flush_signals(True, had_err)
            self._finish(130, QProcess.CrashExit)
            return

        now = time.monotonic()
        if not self._waiting_notice_sent and not (self.job_dir / 'claimed.json').is_file() and (now - self._last_heartbeat_check) >= 5.0:
            self._last_heartbeat_check = now
            hb = worker_heartbeat(self.drive_root)
            if not hb or not hb.get('online'):
                self._waiting_notice_sent = True
                self._emit_event(
                    'progress',
                    current=0,
                    total=0,
                    message='Colab worker appears offline. Open RGBMoCap_Colab_Worker.ipynb and click Run All.',
                )
                had_out = True

        if had_out or had_err:
            self._flush_signals(had_out, had_err)
