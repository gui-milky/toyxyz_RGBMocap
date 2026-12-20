"""Selective project packing, deduplicated Drive caching, and output unpacking."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from .storage import atomic_json

# Patterns synced BACK from Colab to the local Windows machine.
# Large intermediate caches (features.pt, SAM crops, temp/, cache/) stay on Colab.
OUTPUT_INCLUDE_PATTERNS = (
    'project.json',
    'export.json',
    'people.json',
    '*.json',
    '*.npz',
    '*.bvh',
    '*_mesh_frames.*',
    '*.npy',
    '*.bin',
    '*.obj',
    'camera.pt',
    'hmr4d_results.pt',
    'opt_results.pt',
    'footmr_initial.pt',
    'footmr_refined.pt',
    'handflow_*.pt',
    'corrected_*.pt',
    'flow_prediction.pt',
    'exmr_results.pt',
    'people/*/project.json',
    'people/*/*.json',
    'people/*/*.npz',
    'people/*/*.bvh',
    'people/*/*_mesh_frames.*',
    'people/*/*.npy',
    'people/*/*.bin',
    'people/*/*.obj',
    'people/*/camera.pt',
    'people/*/hmr4d_results.pt',
    'people/*/opt_results.pt',
    'people/*/footmr_*.pt',
    'people/*/handflow_*.pt',
    'people/*/corrected_*.pt',
    'people/*/flow_prediction.pt',
    'people/*/exmr_results.pt',
    'face/*',
)

OUTPUT_EXCLUDE_NAMES = frozenset({
    'features.pt',
    'gvhmr_keypoints.pt',
    'pva_results.pt',
    'colab_remote_receipt.json',
})

OUTPUT_EXCLUDE_DIRS = frozenset({
    'temp',
    'cache',
    'tracking_frames',
    'sam_crops',
    '__pycache__',
})

UPLOAD_INPUT_EXTS = frozenset({'.json', '.npz'})
UPLOAD_EXCLUDE_NAMES = frozenset({'colab_remote_receipt.json'})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def compute_project_id(project: Path | None, video: Path | None = None) -> str:
    """Stable short identifier so repeated jobs reuse cached media on Colab/Drive."""
    if project is not None:
        raw_name = project.name
        state_file = project / 'project.json'
        seed = str(project.resolve())
        if state_file.is_file():
            try:
                state = json.loads(state_file.read_text(encoding='utf-8'))
                src = state.get('source_video') or state.get('video') or ''
                frames = state.get('frames', '')
                fps = state.get('fps', '')
                if src:
                    seed = f'{raw_name}|{src}|{frames}|{fps}'
            except (OSError, ValueError):
                pass
    elif video is not None:
        raw_name = video.stem
        try:
            st = video.stat()
            seed = f'{video.resolve()}|{st.st_size}|{st.st_mtime_ns}'
        except OSError:
            seed = str(video)
    else:
        return 'global'
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', raw_name).strip('_')[:32] or 'project'
    short_hash = hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]
    return f'{slug}_{short_hash}'


def _match_output(rel_posix: str, *, include_video: bool = False, include_logs: bool = False) -> bool:
    parts = rel_posix.split('/')
    if any(part in OUTPUT_EXCLUDE_DIRS for part in parts[:-1]):
        return False
    name = parts[-1]
    if name in OUTPUT_EXCLUDE_NAMES:
        return False
    if include_video and name in ('input.mp4', 'preview.mp4', 'preview.json', 'source_audio.m4a'):
        return True
    if name == 'input.mp4' or name.endswith('.partial.mp4') or name.endswith('.tmp'):
        return False
    if name.endswith('_error.log'):
        return include_logs
    if name.endswith('.log'):
        return False
    return any(fnmatch.fnmatchcase(rel_posix, pat) for pat in OUTPUT_INCLUDE_PATTERNS)


def pack_outputs(
    project_dir: Path,
    dest_zip: Path,
    *,
    include_video: bool = False,
    include_logs: bool = False,
) -> dict:
    """Pack selected artifacts from `project_dir` into `dest_zip` atomically.

    Returns receipt metadata with exact `[st_size, st_mtime_ns]` for every entry.
    """
    project_dir = Path(project_dir)
    dest_zip = Path(dest_zip)
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest_zip.with_name(dest_zip.name + '.tmp')
    file_stats: dict[str, list[int]] = {}
    total_bytes = 0
    try:
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_STORED) as zf:
            for item in sorted(project_dir.rglob('*')):
                if not item.is_file():
                    continue
                rel_posix = item.relative_to(project_dir).as_posix()
                if not _match_output(rel_posix, include_video=include_video, include_logs=include_logs):
                    continue
                st = item.stat()
                file_stats[rel_posix] = [st.st_size, st.st_mtime_ns]
                total_bytes += st.st_size
                zf.write(item, arcname=rel_posix)
        os.replace(tmp_zip, dest_zip)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
    digest = file_sha256(dest_zip)
    return {
        'outputs_zip': dest_zip.name,
        'outputs_sha256': digest,
        'outputs_bytes': total_bytes,
        'file_count': len(file_stats),
        'file_stats': file_stats,
    }


def _safe_target(root: Path, member: str) -> Path:
    member_path = Path(member)
    if member_path.is_absolute() or '..' in member_path.parts or ':' in member_path.parts[0]:
        raise ValueError(f'Unsafe archive member path: {member}')
    target = (root / member_path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'Archive path escapes project directory: {member}')
    return target


def unpack_job_outputs(complete_receipt: dict, drive_job_dir: Path, local_project: Path) -> list[str]:
    """Safely extract `outputs.zip` into `local_project` and restore mtimes."""
    zip_name = complete_receipt.get('outputs_zip') or 'outputs.zip'
    if Path(zip_name).name != zip_name:
        raise ValueError(f'Invalid outputs zip name: {zip_name}')
    zip_path = Path(drive_job_dir) / zip_name
    if not zip_path.is_file():
        return []
    expected_sha = complete_receipt.get('outputs_sha256')
    if expected_sha and file_sha256(zip_path) != expected_sha:
        raise ValueError('Downloaded Colab output archive failed integrity check.')
    local_project = Path(local_project).resolve()
    local_project.mkdir(parents=True, exist_ok=True)
    file_stats = complete_receipt.get('file_stats') or {}
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace('\\', '/')
            target = _safe_target(local_project, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix='.colab-', suffix='.tmp', dir=str(target.parent))
            tmp_path = Path(tmp_name)
            try:
                with zf.open(info, 'r') as src, os.fdopen(fd, 'wb') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                os.replace(tmp_path, target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            stamp = file_stats.get(rel)
            if isinstance(stamp, list) and len(stamp) == 2 and isinstance(stamp[1], int):
                try:
                    os.utime(target, ns=(stamp[1], stamp[1]))
                except OSError:
                    pass
            extracted.append(rel)
    atomic_json(
        local_project / 'colab_remote_receipt.json',
        {
            'version': 1,
            'source': 'colab',
            'job_id': complete_receipt.get('job_id'),
            'gpu': complete_receipt.get('gpu'),
            'files': file_stats,
        },
    )
    return extracted


def _ensure_cached_media(src: Path, cache_dir: Path, cache_name: str) -> dict | None:
    """Copy `src` into `<drive_root>/project_cache/<project_id>/<cache_name>` once."""
    if not src.is_file():
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = src.stat()
    digest = file_sha256(src)
    target = cache_dir / cache_name
    meta_file = cache_dir / f'{cache_name}.meta.json'
    try:
        if meta_file.is_file() and target.is_file():
            meta = json.loads(meta_file.read_text(encoding='utf-8'))
            if meta.get('sha256') == digest and meta.get('size') == st.st_size:
                return {'cache_name': cache_name, 'sha256': digest, 'size': st.st_size, 'reused': True}
    except (OSError, ValueError):
        pass
    tmp = target.with_name(target.name + '.tmp')
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    meta = {'cache_name': cache_name, 'sha256': digest, 'size': st.st_size, 'reused': False}
    atomic_json(meta_file, meta)
    return meta


def rewrite_stage_args(
    args: list[str],
    local_project: Path | None,
    *,
    cache_dir: Path | None = None,
    bundle_files: dict[str, Path] | None = None,
) -> tuple[list[str], dict]:
    """Translate local Windows paths in worker args into portable `$...` tokens."""
    rewritten = list(map(str, args))
    media_refs: dict[str, dict] = {}
    i = 0
    while i < len(rewritten):
        flag = rewritten[i]
        if flag == '--project' and i + 1 < len(rewritten):
            rewritten[i + 1] = '$PROJECT'
            i += 2
            continue
        if flag == '--video' and i + 1 < len(rewritten):
            video_path = Path(rewritten[i + 1])
            if video_path.is_file() and cache_dir is not None:
                cache_name = 'source_video' + video_path.suffix.lower()
                info = _ensure_cached_media(video_path, cache_dir, cache_name)
                if info is not None:
                    media_refs['video'] = info
                    rewritten[i + 1] = f'$CACHE/{cache_name}'
            i += 2
            continue
        if flag == '--request' and i + 1 < len(rewritten):
            req_path = Path(rewritten[i + 1])
            if req_path.is_file() and bundle_files is not None:
                data = json.loads(req_path.read_text(encoding='utf-8'))
                if isinstance(data, dict) and local_project is not None:
                    data = _relativize_request(data, local_project)
                rewritten_req = req_path.with_name('.colab_batch_request.json')
                bundle_files['batch_request.json'] = rewritten_req
                atomic_json(rewritten_req, data)
                rewritten[i + 1] = '$BUNDLE/batch_request.json'
            i += 2
            continue
        i += 1
    return rewritten, media_refs


def _relativize_request(obj, base_project: Path):
    if isinstance(obj, dict):
        return {k: _relativize_request(v, base_project) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_relativize_request(v, base_project) for v in obj]
    if isinstance(obj, str) and len(obj) > 2:
        try:
            p = Path(obj)
            if p.is_absolute():
                root = base_project.resolve()
                if p.resolve() == root:
                    return '$PROJECT'
                if p.resolve().is_relative_to(root):
                    return '$PROJECT/' + p.resolve().relative_to(root).as_posix()
        except OSError:
            pass
    return obj


def pack_job_inputs(
    project: Path | None,
    stages: list[tuple[str, list[str]]],
    drive_job_dir: Path,
    drive_root: Path,
) -> dict:
    """Create `input_bundle.zip` and return portable stage definitions + media refs."""
    project_id = compute_project_id(project)
    cache_dir = Path(drive_root) / 'project_cache' / project_id
    bundle_files: dict[str, Path] = {}
    temp_files: list[Path] = []
    media_refs: dict[str, dict] = {}
    portable_stages: list[dict] = []

    try:
        for stage, args in stages:
            # Handle project-relative video inside args too
            if stage == 'prepare' and '--video' in args and project is None:
                vpath = Path(args[args.index('--video') + 1])
                project_id = compute_project_id(None, vpath)
                cache_dir = Path(drive_root) / 'project_cache' / project_id
            before = set(bundle_files.keys())
            rw_args, refs = rewrite_stage_args(
                args, project, cache_dir=cache_dir, bundle_files=bundle_files
            )
            media_refs.update(refs)
            for k in set(bundle_files.keys()) - before:
                temp_files.append(bundle_files[k])
            portable_stages.append({'stage': stage, 'args': rw_args})

        if project is not None and project.is_dir():
            input_mp4 = project / 'input.mp4'
            if input_mp4.is_file():
                info = _ensure_cached_media(input_mp4, cache_dir, 'input.mp4')
                if info is not None:
                    media_refs['input.mp4'] = info
            for item in sorted(project.rglob('*')):
                if not item.is_file():
                    continue
                rel = item.relative_to(project).as_posix()
                parts = rel.split('/')
                if any(part in OUTPUT_EXCLUDE_DIRS for part in parts[:-1]):
                    continue
                name = parts[-1]
                if name in UPLOAD_EXCLUDE_NAMES or name.endswith('.tmp'):
                    continue
                if item.suffix.lower() in UPLOAD_INPUT_EXTS and item.stat().st_size <= 64 * 1024 * 1024:
                    bundle_files[f'project/{rel}'] = item

        drive_job_dir = Path(drive_job_dir)
        drive_job_dir.mkdir(parents=True, exist_ok=True)
        bundle_zip = drive_job_dir / 'input_bundle.zip'
        tmp_zip = bundle_zip.with_name(bundle_zip.name + '.tmp')
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, src in sorted(bundle_files.items()):
                if src.is_file():
                    zf.write(src, arcname=arcname)
        os.replace(tmp_zip, bundle_zip)
    finally:
        for tmp in temp_files:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    return {
        'project_id': project_id,
        'stages': portable_stages,
        'media_refs': media_refs,
        'bundle_zip': 'input_bundle.zip',
    }
