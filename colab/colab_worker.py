"""Google Colab Pro Drive-backed worker loop for RGB MoCap.

Polls `<drive_root>/jobs/*/request.json`, runs requested stages using the
existing Linux workers (`worker_boot.py`, `sam31_worker_boot.py`,
`face_worker_boot.py`), streams write-once batched `events/NNNNNN.json` logs,
supports `cancel.flag`, and packs selective outputs into `outputs.zip`.

Also provides `--mock-executor` for automated local integration testing.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mocap.colab_sync import pack_outputs
from mocap.storage import atomic_json

PREFIX = '@@MOCAP@@'


class EventBatchWriter:
    """Write-once numbered JSON event chunks (safe for Google Drive sync)."""

    def __init__(self, events_dir: Path, flush_interval: float = 1.2):
        self.events_dir = Path(events_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.flush_interval = flush_interval
        self._seq = 0
        self._stdout: list[str] = []
        self._stderr: list[str] = []
        self._last_flush = time.monotonic()
        self._lock = threading.Lock()

    def add_stdout(self, line: str) -> None:
        urgent = line.startswith(PREFIX) and any(
            tok in line for tok in ('"complete"', '"failed"', '"blocked"', '"prepared"', '"colab_stage"', '"downloaded"')
        )
        with self._lock:
            self._stdout.append(line.rstrip('\r\n'))
            if urgent or (time.monotonic() - self._last_flush) >= self.flush_interval or len(self._stdout) >= 40:
                self._flush_locked()

    def add_stderr(self, line: str) -> None:
        with self._lock:
            self._stderr.append(line.rstrip('\r\n'))
            if (time.monotonic() - self._last_flush) >= self.flush_interval or len(self._stderr) >= 40:
                self._flush_locked()

    def emit_event(self, kind: str, **payload) -> None:
        self.add_stdout(PREFIX + json.dumps({'type': kind, **payload}, ensure_ascii=False))

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._stdout and not self._stderr:
            return
        self._seq += 1
        chunk = {'seq': self._seq, 'stdout': self._stdout, 'stderr': self._stderr}
        self._stdout = []
        self._stderr = []
        self._last_flush = time.monotonic()
        atomic_json(self.events_dir / f'{self._seq:06d}.json', chunk)


def _gpu_info(mock: bool = False) -> dict:
    if mock:
        return {'gpu': 'Mock L4', 'vram_gib': 24.0, 'driver': '570.124', 'cuda_tag': 'cu128'}
    from colab.colab_setup import detect_gpu
    return detect_gpu()


def _heartbeat_loop(
    drive_root: Path,
    gpu: dict,
    state: dict,
    stop_event: threading.Event,
    interval: float = 10.0,
) -> None:
    status_file = drive_root / 'status' / 'worker_heartbeat.json'
    status_file.parent.mkdir(parents=True, exist_ok=True)
    while not stop_event.is_set():
        try:
            atomic_json(
                status_file,
                {
                    'version': 1,
                    'timestamp': time.time(),
                    'gpu': gpu.get('gpu'),
                    'vram_gib': gpu.get('vram_gib'),
                    'driver': gpu.get('driver'),
                    'cuda_tag': gpu.get('cuda_tag'),
                    'active_job': state.get('active_job'),
                    'pid': os.getpid(),
                },
            )
        except OSError:
            pass
        stop_event.wait(interval)


def _expand_tokens(args: list[str], project_dir: Path, cache_dir: Path, bundle_dir: Path) -> list[str]:
    result: list[str] = []
    for raw in args:
        text = str(raw)
        text = text.replace('$PROJECT', str(project_dir))
        text = text.replace('$CACHE', str(cache_dir))
        text = text.replace('$BUNDLE', str(bundle_dir))
        result.append(text)
    return result


def _rewrite_batch_request(request_file: Path, project_dir: Path) -> None:
    data = json.loads(request_file.read_text(encoding='utf-8'))

    def expand(obj):
        if isinstance(obj, dict):
            return {k: expand(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [expand(v) for v in obj]
        if isinstance(obj, str) and ('$PROJECT' in obj):
            return obj.replace('$PROJECT', str(project_dir))
        return obj

    atomic_json(request_file, expand(data))


def _unpack_bundle(bundle_zip: Path, bundle_dir: Path, project_dir: Path) -> None:
    if not bundle_zip.is_file():
        return
    bundle_dir.mkdir(parents=True, exist_ok=True)
    project_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_zip, 'r') as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace('\\', '/')
            if rel.startswith('/') or '..' in rel.split('/'):
                continue
            if rel.startswith('project/'):
                target = project_dir / rel[len('project/'):]
            else:
                target = bundle_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, 'r') as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)


def _restore_cached_media(cache_dir: Path, project_dir: Path, media_refs: dict) -> None:
    input_ref = media_refs.get('input.mp4')
    if input_ref:
        src = cache_dir / input_ref['cache_name']
        dst = project_dir / 'input.mp4'
        if src.is_file() and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
            shutil.copy2(src, dst)


def _mock_run_stage(stage: str, args: list[str], project_dir: Path, events: EventBatchWriter, cancel_flag: Path) -> int:
    """Deterministic fake GPU stage executor for automated local integration tests."""
    events.emit_event('progress', stage=stage, current=0, total=2, message=f'Mock running {stage}...')
    for step in range(1, 3):
        if cancel_flag.is_file():
            return 130
        time.sleep(0.15)
        events.emit_event('progress', stage=stage, current=step, total=2, message=f'Mock {stage} step {step}/2')

    if stage == 'refresh_models':
        return 0
    if stage == 'download':
        model_key = args[args.index('--model') + 1] if '--model' in args else 'unknown'
        events.emit_event('downloaded', path=f'models/{model_key}', model=model_key)
        return 0

    project_dir.mkdir(parents=True, exist_ok=True)
    if stage in ('track', 'gvhmr', 'exmr', 'flowhmr'):
        (project_dir / 'hmr4d_results.pt').write_bytes(b'MOCK_PT_DATA')
        (project_dir / 'features.pt').write_bytes(b'MOCK_LARGE_CACHE_SHOULD_NOT_SYNC')
    if stage in ('export', 'flow_export'):
        kind = 'initial'
        (project_dir / 'hmr4d_results.pt').write_bytes(b'MOCK_PT_DATA')
        (project_dir / f'{kind}_joints.npz').write_bytes(b'MOCK_JOINTS')
        (project_dir / f'{kind}_motion.bvh').write_text('HIERARCHY\n', encoding='ascii')
        (project_dir / f'{kind}_mesh_frames.npy').write_bytes(b'MOCK_FRAMES')
        src_st = (project_dir / 'hmr4d_results.pt').stat()
        mesh_meta = {
            'version': 1,
            'frames_file': f'{kind}_mesh_frames.npy',
            'source_size': src_st.st_size,
            'source_mtime_ns': src_st.st_mtime_ns,
            'model_size': 123,
            'model_mtime_ns': 456,
        }
        atomic_json(project_dir / f'{kind}_mesh.json', mesh_meta)
        outputs = {
            name: [(project_dir / name).stat().st_size, (project_dir / name).stat().st_mtime_ns]
            for name in (f'{kind}_joints.npz', f'{kind}_motion.bvh', f'{kind}_mesh.json', f'{kind}_mesh_frames.npy')
        }
        atomic_json(
            project_dir / f'{kind}_artifacts.json',
            {
                'version': 1,
                'source_stat': [src_st.st_size, src_st.st_mtime_ns],
                'fps': 30,
                'model_stat': [123, 456],
                'outputs': outputs,
            },
        )
        atomic_json(project_dir / 'export.json', {'result_kind': kind, 'fps': 30})
    events.emit_event('complete', stage=stage, output='$PROJECT', cached=False, elapsed=0.3)
    return 0


def _build_worker_command(repo_root: Path, stage: str, args: list[str]) -> list[str]:
    os.environ['RGB_MOCAP_MANAGED'] = '1'
    os.environ['RGB_MOCAP_COLAB_MODE'] = '1'
    from mocap.paths import worker_command
    if stage == 'face_track':
        return [str(repo_root / 'runtime_exmr' / 'bin' / 'python3.12'), '-B', '-I', '-X', 'utf8', '-u', str(repo_root / 'face_worker_boot.py'), *args]
    if stage == 'sam31_people':
        return [str(repo_root / 'runtime_exmr' / 'bin' / 'python3.12'), '-B', '-I', '-X', 'utf8', '-u', str(repo_root / 'sam31_worker_boot.py'), *args]
    return worker_command(stage, *args)


def _run_subprocess_stage(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    events: EventBatchWriter,
    cancel_flag: Path,
) -> int:
    kwargs: dict = {}
    if os.name != 'nt':
        kwargs['start_new_session'] = True
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace',
        bufsize=1,
        **kwargs,
    )

    def pump(stream, writer):
        try:
            for line in iter(stream.readline, ''):
                writer(line)
        finally:
            stream.close()

    t_out = threading.Thread(target=pump, args=(proc.stdout, events.add_stdout), daemon=True)
    t_err = threading.Thread(target=pump, args=(proc.stderr, events.add_stderr), daemon=True)
    t_out.start()
    t_err.start()

    cancelled = False
    while proc.poll() is None:
        if cancel_flag.is_file() and not cancelled:
            cancelled = True
            events.emit_event('progress', current=0, total=0, message='Cancellation requested. Stopping Colab worker...')
            try:
                if os.name != 'nt':
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                pass
            time.sleep(1.5)
            if proc.poll() is None:
                try:
                    if os.name != 'nt':
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    else:
                        proc.kill()
                except OSError:
                    pass
        time.sleep(0.25)

    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    if cancelled:
        return 130
    return int(proc.returncode or 0)


def process_job(
    job_dir: Path,
    drive_root: Path,
    repo_root: Path,
    work_root: Path,
    data_root: Path,
    gpu: dict,
    *,
    mock: bool = False,
) -> None:
    req_path = job_dir / 'request.json'
    request = json.loads(req_path.read_text(encoding='utf-8'))
    job_id = request['job_id']
    project_id = request.get('project_id') or 'global'
    stages = request.get('stages') or []
    media_refs = request.get('media_refs') or {}
    req_env = request.get('env') or {}

    atomic_json(job_dir / 'claimed.json', {'job_id': job_id, 'claimed_at': time.time(), 'gpu': gpu.get('gpu')})

    events = EventBatchWriter(job_dir / 'events')
    cancel_flag = job_dir / 'cancel.flag'
    project_dir = work_root / project_id / 'project'
    bundle_dir = work_root / project_id / f'bundle-{job_id}'
    cache_dir = drive_root / 'project_cache' / project_id

    project_dir.mkdir(parents=True, exist_ok=True)
    bundle_zip = job_dir / (request.get('bundle_zip') or 'input_bundle.zip')
    _unpack_bundle(bundle_zip, bundle_dir, project_dir)
    _restore_cached_media(cache_dir, project_dir, media_refs)
    if (bundle_dir / 'batch_request.json').is_file():
        _rewrite_batch_request(bundle_dir / 'batch_request.json', project_dir)

    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in req_env.items()})
    env.update(
        RGB_MOCAP_MANAGED='1',
        RGB_MOCAP_COLAB_MODE='1',
        RGB_MOCAP_DATA=str(data_root),
        RGB_MOCAP_BACKEND='local',  # Workers inside Colab run locally on the Colab GPU
        PYTHONIOENCODING='utf-8',
        PYTHONUNBUFFERED='1',
    )

    exit_code = 0
    error_message = None
    include_video = any(s.get('stage') == 'prepare' for s in stages)
    needs_model_scan = False

    try:
        for item in stages:
            if cancel_flag.is_file():
                exit_code = 130
                break
            stage = item['stage']
            raw_args = item.get('args') or []
            args = _expand_tokens(raw_args, project_dir, cache_dir, bundle_dir)
            events.emit_event('colab_stage', stage=stage)

            if stage in ('download', 'refresh_models'):
                needs_model_scan = True

            if mock:
                exit_code = _mock_run_stage(stage, args, project_dir, events, cancel_flag)
            elif stage == 'refresh_models':
                exit_code = 0
            else:
                cmd = _build_worker_command(repo_root, stage, args)
                exit_code = _run_subprocess_stage(cmd, cwd=repo_root, env=env, events=events, cancel_flag=cancel_flag)

            if exit_code != 0:
                if exit_code != 130:
                    error_message = f'Stage "{stage}" exited with code {exit_code}.'
                break

        if needs_model_scan and exit_code == 0 and not mock:
            from colab.colab_setup import write_models_status
            write_models_status(repo_root, drive_root)
        elif needs_model_scan and exit_code == 0 and mock:
            status_path = drive_root / 'status' / 'models_status.json'
            status_path.parent.mkdir(parents=True, exist_ok=True)
            if not status_path.is_file():
                atomic_json(status_path, {'version': 1, 'updated_at': time.time(), 'models': {}})
    except Exception as exc:
        exit_code = 1
        error_message = str(exc)
        events.add_stderr(error_message)
    finally:
        events.flush()

    receipt: dict = {
        'version': 1,
        'job_id': job_id,
        'project_id': project_id,
        'completed_at': time.time(),
        'gpu': gpu.get('gpu'),
        'exit_code': exit_code,
    }
    if exit_code == 130:
        receipt['status'] = 'cancelled'
    elif exit_code == 0:
        receipt['status'] = 'ok'
        if project_id != 'global' and not all(s.get('stage') in ('download', 'refresh_models') for s in stages):
            pack_meta = pack_outputs(project_dir, job_dir / 'outputs.zip', include_video=include_video)
            receipt.update(pack_meta)
    else:
        receipt['status'] = 'error'
        receipt['error'] = error_message or f'Worker failed (exit code {exit_code}).'
        if project_id != 'global':
            try:
                pack_meta = pack_outputs(project_dir, job_dir / 'outputs.zip', include_logs=True)
                receipt.update(pack_meta)
            except Exception:
                pass

    shutil.rmtree(bundle_dir, ignore_errors=True)
    atomic_json(job_dir / 'complete.json', receipt)


def run_worker(
    drive_root: Path,
    repo_root: Path,
    work_root: Path,
    data_root: Path,
    *,
    poll_interval: float = 1.5,
    mock: bool = False,
    max_jobs: int = 0,
) -> int:
    drive_root = Path(drive_root).resolve()
    repo_root = Path(repo_root).resolve()
    work_root = Path(work_root).resolve()
    data_root = Path(data_root).resolve()
    (drive_root / 'jobs').mkdir(parents=True, exist_ok=True)
    (drive_root / 'status').mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    gpu = _gpu_info(mock=mock)
    state: dict = {'active_job': None}
    stop_event = threading.Event()
    hb_thread = threading.Thread(target=_heartbeat_loop, args=(drive_root, gpu, state, stop_event), daemon=True)
    hb_thread.start()

    processed = 0
    print(f"[colab_worker] Ready · {gpu['gpu']} ({gpu['vram_gib']} GiB) · Watching {drive_root / 'jobs'}", flush=True)
    try:
        while True:
            jobs_dir = drive_root / 'jobs'
            pending: list[Path] = []
            try:
                for entry in sorted(jobs_dir.iterdir()):
                    if not entry.is_dir():
                        continue
                    if (entry / 'request.json').is_file() and not (entry / 'claimed.json').is_file() and not (entry / 'complete.json').is_file():
                        pending.append(entry)
            except OSError:
                pass

            for job_dir in pending:
                state['active_job'] = job_dir.name
                print(f'[colab_worker] Running job {job_dir.name} ...', flush=True)
                try:
                    process_job(job_dir, drive_root, repo_root, work_root, data_root, gpu, mock=mock)
                    print(f'[colab_worker] Finished job {job_dir.name}', flush=True)
                except Exception as exc:
                    print(f'[colab_worker] Error in job {job_dir.name}: {exc}', flush=True)
                    try:
                        atomic_json(
                            job_dir / 'complete.json',
                            {
                                'version': 1,
                                'job_id': job_dir.name,
                                'status': 'error',
                                'exit_code': 1,
                                'error': str(exc),
                                'completed_at': time.time(),
                            },
                        )
                    except OSError:
                        pass
                finally:
                    state['active_job'] = None
                processed += 1
                if max_jobs > 0 and processed >= max_jobs:
                    return 0

            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print('\n[colab_worker] Stopped by user.', flush=True)
        return 0
    finally:
        stop_event.set()
        hb_thread.join(timeout=1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='RGB MoCap Google Colab Pro worker daemon.')
    parser.add_argument('--drive-root', type=Path, required=True)
    parser.add_argument('--repo-root', type=Path, default=ROOT)
    parser.add_argument('--work-root', type=Path, default=Path('/content/work'))
    parser.add_argument('--data-root', type=Path, default=Path('/content/rgbmocap_data'))
    parser.add_argument('--poll-interval', type=float, default=1.5)
    parser.add_argument('--mock-executor', action='store_true', help='Run fake stages for local integration testing.')
    parser.add_argument('--max-jobs', type=int, default=0, help='Exit after processing N jobs (0 = infinite).')
    args = parser.parse_args(argv)

    return run_worker(
        args.drive_root,
        args.repo_root,
        args.work_root,
        args.data_root,
        poll_interval=args.poll_interval,
        mock=args.mock_executor,
        max_jobs=args.max_jobs,
    )


if __name__ == '__main__':
    raise SystemExit(main())
