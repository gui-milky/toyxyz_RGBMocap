"""Google Colab Pro setup helper: GPU/driver detection, runtime caching, and cloud model scan.

Designed to run inside Google Colab (Ubuntu x86-64). Keeps multi-GB models on
Google Drive (`<drive_root>/models/`) and caches unpacked Python runtimes as
compressed `.tar.zst` archives under `<drive_root>/runtime_cache/` so session
warm-ups take ~1-3 minutes instead of reinstalling every time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def detect_gpu() -> dict:
    """Query `nvidia-smi` for GPU name, VRAM (GiB), and driver version."""
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        if not out:
            return {'gpu': 'CPU only', 'vram_gib': 0.0, 'driver': 'unknown', 'cuda_tag': 'cpu'}
        first = out.splitlines()[0]
        name, mem_mib, driver = [part.strip() for part in first.split(',', 2)]
        vram_gib = round(float(mem_mib) / 1024.0, 2)
        cuda_tag = select_cuda_tag(driver)
        return {'gpu': name, 'vram_gib': vram_gib, 'driver': driver, 'cuda_tag': cuda_tag}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {'gpu': 'CPU only', 'vram_gib': 0.0, 'driver': 'unknown', 'cuda_tag': 'cpu'}


def _driver_tuple(driver: str) -> tuple[int, int]:
    parts = driver.split('.')
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return major, minor
    except ValueError:
        return (0, 0)


def select_cuda_tag(driver: str) -> str:
    """Choose the newest PyTorch CUDA wheel tag supported by the Linux driver.

    PyTorch 2.7.1 / 2.8.0 publish Linux wheels for `cu126` and `cu128` (no `cu124`).
    CUDA 12.6 uses CUDA 12.x minor-version compatibility and runs on driver >= 525.60.13
    (including Colab's 550.xx drivers).
    """
    ver = _driver_tuple(driver)
    if ver >= (570, 86):
        return 'cu128'
    return 'cu126'


def write_models_status(repo_root: Path, drive_root: Path) -> Path:
    """Scan `<drive_root>/models` on Colab and write a tiny JSON status manifest.

    The local Windows thin client reads ONLY this JSON file so Google Drive for
    Desktop (Stream files mode) never downloads multi-GB weights locally.
    """
    repo_root = Path(repo_root).resolve()
    drive_root = Path(drive_root).resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    models_dir = drive_root / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    os.environ['RGB_MOCAP_DATA'] = str(drive_root)
    os.environ['RGB_MOCAP_BACKEND'] = 'local'  # scan actual files on Colab

    from mocap.models import MODELS_LIST
    from mocap.storage import atomic_json

    entries: dict[str, dict] = {}
    for model in MODELS_LIST:
        path = models_dir / model.relative
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        ready = bool(exists and size >= model.minimum_bytes)
        entries[model.key] = {
            'name': model.name,
            'relative': model.relative,
            'ready': ready,
            'exists': exists,
            'size': size,
            'minimum_bytes': model.minimum_bytes,
            'manual_only': not bool(model.drive_id or model.download_url),
        }
    status_path = drive_root / 'status' / 'models_status.json'
    status_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        status_path,
        {
            'version': 1,
            'updated_at': time.time(),
            'models': entries,
        },
    )
    return status_path


def link_drive_models(repo_root: Path, drive_root: Path, data_root: Path) -> None:
    """Symlink `<data_root>/models` -> `<drive_root>/models` so Drive weights persist."""
    data_root.mkdir(parents=True, exist_ok=True)
    drive_models = drive_root / 'models'
    drive_models.mkdir(parents=True, exist_ok=True)
    target = data_root / 'models'
    if target.is_symlink():
        if target.resolve() == drive_models.resolve():
            return
        target.unlink()
    elif target.exists():
        raise RuntimeError(f'{target} exists and is not a symlink to Google Drive models.')
    target.symlink_to(drive_models)


def _runtime_cache_path(repo_root: Path, drive_root: Path, cuda_tag: str, models: list[str]) -> Path:
    lock_file = repo_root / 'colab' / 'linux_ref' / 'runtime-lock-linux.json'
    lock_hash = hashlib.sha256(lock_file.read_bytes()).hexdigest()[:10] if lock_file.is_file() else 'nolock'
    models_key = '-'.join(sorted(set(models)))
    cache_dir = drive_root / 'runtime_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f'rgbmocap-runtimes-{cuda_tag}-{models_key}-{lock_hash}.tar.zst'


def _extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    print(f'[colab_setup] Restoring cached runtime from {archive} ...', flush=True)
    if shutil.which('zstd'):
        p1 = subprocess.Popen(['zstd', '-dc', str(archive)], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(['tar', '-xf', '-', '-C', str(dest)], stdin=p1.stdout)
        assert p1.stdout is not None
        p1.stdout.close()
        rc2 = p2.wait()
        rc1 = p1.wait()
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f'Failed to restore runtime archive (zstd={rc1}, tar={rc2}).')
    else:
        subprocess.run(['tar', '--zstd', '-xf', str(archive), '-C', str(dest)], check=True)


def _save_archive(runtime_root: Path, archive: Path, folders: list[str]) -> None:
    present = [name for name in folders if (runtime_root / name).is_dir()]
    if not present:
        return
    tmp = archive.with_name(archive.name + '.tmp')
    print(f'[colab_setup] Caching runtime ({", ".join(present)}) to {archive} ...', flush=True)
    if shutil.which('zstd'):
        p1 = subprocess.Popen(['tar', '-cf', '-', '-C', str(runtime_root), *present], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(['zstd', '-T0', '-3', '-f', '-o', str(tmp)], stdin=p1.stdout)
        assert p1.stdout is not None
        p1.stdout.close()
        rc2 = p2.wait()
        rc1 = p1.wait()
        if rc1 != 0 or rc2 != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f'Failed to cache runtime archive (tar={rc1}, zstd={rc2}).')
    else:
        subprocess.run(['tar', '--zstd', '-cf', str(tmp), '-C', str(runtime_root), *present], check=True)
    os.replace(tmp, archive)


def _ensure_zstd() -> None:
    if shutil.which('zstd'):
        return
    if shutil.which('apt-get'):
        subprocess.run(['apt-get', 'update', '-qq'], check=False)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'zstd', 'ffmpeg', 'cmake', 'build-essential'], check=False)


def _ensure_uv(uv_dir: Path) -> Path:
    uv = shutil.which('uv')
    if uv:
        return Path(uv)
    uv_bin = uv_dir / 'uv'
    if uv_bin.is_file():
        return uv_bin
    uv_dir.mkdir(parents=True, exist_ok=True)
    print('[colab_setup] Installing uv...', flush=True)
    subprocess.run(
        ['sh', '-c', f'curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="{uv_dir}" sh'],
        check=True,
    )
    return uv_bin


def _adapt_torch_args(cuda_tag: str) -> str:
    if cuda_tag == 'cu128':
        return 'https://download.pytorch.org/whl/cu128'
    return 'https://download.pytorch.org/whl/cu126'


LOCAL_WHEEL_DIRS = {
    'antlr4-python3-runtime': 'antlr4_python3_runtime-4.9.3-py3-none-any',
    'chumpy': 'chumpy-0.70-py3-none-any',
    'iopath': 'iopath-0.1.10-py3-none-any',
    'opencc-python-reimplemented': 'opencc_python_reimplemented-0.1.7-py2.py3-none-any',
}


def _install_local_wheel_dir(repo_root: Path, pkg_name: str, site_dir: Path) -> None:
    """Copy an unpacked pure-Python wheel from `installer/runtime_sources/`."""
    folder_name = LOCAL_WHEEL_DIRS.get(pkg_name.lower().replace('_', '-'))
    if not folder_name:
        raise RuntimeError(f'No bundled local wheel source registered for {pkg_name}')
    src_dir = repo_root / 'installer' / 'runtime_sources' / folder_name
    if not src_dir.is_dir():
        raise FileNotFoundError(f'Missing bundled wheel source: {src_dir}')
    site_dir.mkdir(parents=True, exist_ok=True)
    for entry in src_dir.iterdir():
        if entry.name == 'SOURCE_WHEEL.json':
            continue
        dest = site_dir / entry.name
        if dest.exists():
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        if entry.is_dir():
            shutil.copytree(entry, dest)
        else:
            shutil.copy2(entry, dest)


def build_motion_correction_linux(repo_root: Path, py310_bin: Path) -> Path | None:
    """Compile native Linux `_motion_correction*.so` via CMake into `KimodoMotionCorrection/bin/`."""
    src_root = repo_root / 'third_party' / 'KimodoMotionCorrection'
    bin_dir = src_root / 'bin'
    existing = list(bin_dir.glob('_motion_correction*.so'))
    if existing:
        return existing[0]
    if not (src_root / 'CMakeLists.txt').is_file():
        print('[colab_setup] KimodoMotionCorrection source missing; skipping native build.', flush=True)
        return None
    if not shutil.which('cmake'):
        print('[colab_setup] WARNING: cmake not found; Motion Correction native module was not built.', flush=True)
        return None
    build_dir = repo_root / '.setup' / 'motion-correction-build'
    build_dir.mkdir(parents=True, exist_ok=True)
    print('[colab_setup] Building native Linux Motion Correction (_motion_correction.so)...', flush=True)
    subprocess.run(
        [
            'cmake',
            '-S', str(src_root),
            '-B', str(build_dir),
            '-DCMAKE_BUILD_TYPE=Release',
            f'-DPython3_EXECUTABLE={py310_bin}',
        ],
        check=True,
    )
    subprocess.run(['cmake', '--build', str(build_dir), '--config', 'Release', '-j'], check=True)
    built = list(build_dir.rglob('_motion_correction*.so'))
    if not built:
        raise RuntimeError('CMake finished without producing _motion_correction*.so')
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / built[0].name
    shutil.copy2(built[0], target)
    print(f'[colab_setup] Built {target}', flush=True)
    return target


def setup_runtimes(
    repo_root: Path,
    drive_root: Path,
    data_root: Path,
    *,
    models: list[str],
    force_rebuild: bool = False,
) -> dict:
    """Restore cached runtimes from Drive or build them once using Linux pins."""
    repo_root = Path(repo_root).resolve()
    drive_root = Path(drive_root).resolve()
    data_root = Path(data_root).resolve()

    gpu = detect_gpu()
    print(f"[colab_setup] GPU: {gpu['gpu']} ({gpu['vram_gib']} GiB) | Driver: {gpu['driver']} | CUDA tag: {gpu['cuda_tag']}", flush=True)
    if gpu['cuda_tag'] == 'cpu':
        print('[colab_setup] WARNING: No NVIDIA GPU detected. Switch Colab Runtime to GPU (L4/A100/T4).', flush=True)

    _ensure_zstd()
    link_drive_models(repo_root, drive_root, data_root)

    runtime_folders = [
        '.setup/python',
        'runtime',
        'runtime_flow',
        'runtime_hand',
        'runtime_htd',
        'runtime_exmr',
        'runtime_gui',
        'third_party/KimodoMotionCorrection/bin',
    ]
    cache_archive = _runtime_cache_path(repo_root, drive_root, gpu['cuda_tag'], models)

    restored = False
    if not force_rebuild and cache_archive.is_file():
        _extract_archive(cache_archive, repo_root)
        restored = True
    else:
        print('[colab_setup] No cached runtime archive found. Building from linux_support locks...', flush=True)
        lock_src = repo_root / 'colab' / 'linux_ref' / 'runtime-lock-linux.json'
        if not lock_src.is_file():
            raise FileNotFoundError(f'Missing Linux runtime lock: {lock_src}')
        uv = _ensure_uv(repo_root / '.setup' / 'bootstrap-git')
        torch_index = _adapt_torch_args(gpu['cuda_tag'])
        lock_data = json.loads(lock_src.read_text(encoding='utf-8'))

        want_exmr = 'exmr' in models or 'sam31' in models
        want_shared = any(m in models for m in ('gvhmr', 'flowhmr'))

        py_install_dir = repo_root / '.setup' / 'python'
        env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(py_install_dir), UV_NO_CONFIG='1', PYTHONUTF8='1')

        def make_profile(py_ver: str, folder: str, specs: list[str], local_pkgs: list[str], *, base_site: Path | None = None):
            target_dir = repo_root / folder
            py_minor = '.'.join(py_ver.split('.')[:2])
            print(f'[colab_setup] Preparing {folder} (Python {py_ver}, {len(specs)} packages)...', flush=True)
            if base_site is None:
                subprocess.run([str(uv), 'python', 'install', py_ver, '--install-dir', str(py_install_dir), '--no-bin'], check=True, env=env)
                subprocess.run([str(uv), 'venv', '--clear', '--python', py_ver, str(target_dir)], check=True, env=env)
                py_bin = target_dir / 'bin' / ('python' + py_minor)
                site_dir = target_dir / 'lib' / ('python' + py_minor) / 'site-packages'
                cmd = [
                    str(uv), 'pip', 'install',
                    '--python', str(py_bin),
                    '--no-deps',
                    '--index-strategy', 'unsafe-best-match',
                    '--extra-index-url', torch_index,
                    *specs,
                ]
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                py_bin = repo_root / 'runtime' / 'bin' / 'python3.10'
                site_dir = target_dir
                cmd = [
                    str(uv), 'pip', 'install',
                    '--python', str(py_bin),
                    '--target', str(target_dir),
                    '--no-deps',
                    '--index-strategy', 'unsafe-best-match',
                    '--extra-index-url', torch_index,
                    *specs,
                ]
            if specs:
                subprocess.run(cmd, check=True, env=env)
            for local_name in local_pkgs:
                _install_local_wheel_dir(repo_root, local_name, site_dir)

        groups = {g['key']: g for g in lock_data.get('groups', []) if 'key' in g}

        def group_specs(name: str) -> tuple[list[str], list[str]]:
            group = groups.get(name, {})
            out = []
            local_pkgs = []
            for pkg in group.get('packages', []):
                pname = pkg.get('name')
                pver = pkg.get('version', '')
                if not pname:
                    continue
                if not pkg.get('url'):
                    local_pkgs.append(pname)
                    continue
                if pname.lower() in ('torch', 'torchvision', 'torchaudio') and '+cu' in pver:
                    base_ver = pver.split('+', 1)[0]
                    out.append(f'{pname}=={base_ver}+{gpu["cuda_tag"]}')
                elif pver:
                    out.append(f'{pname}=={pver}')
                else:
                    out.append(pname)
            return out, local_pkgs

        if want_shared and 'shared' in groups:
            specs, local_pkgs = group_specs('shared')
            make_profile('3.10.22', 'runtime', specs, local_pkgs)
            build_motion_correction_linux(repo_root, repo_root / 'runtime' / 'bin' / 'python3.10')
            if 'flowhmr' in models and 'flow' in groups:
                specs, local_pkgs = group_specs('flow')
                make_profile('3.10.22', 'runtime_flow', specs, local_pkgs, base_site=repo_root / 'runtime')
            if 'gvhmr' in models:
                if 'hand' in groups:
                    specs, local_pkgs = group_specs('hand')
                    make_profile('3.10.22', 'runtime_hand', specs, local_pkgs, base_site=repo_root / 'runtime')
                if 'htd' in groups:
                    specs, local_pkgs = group_specs('htd')
                    make_profile('3.10.22', 'runtime_htd', specs, local_pkgs, base_site=repo_root / 'runtime')
        if want_exmr and 'exmr' in groups:
            specs, local_pkgs = group_specs('exmr')
            make_profile('3.12.10', 'runtime_exmr', specs, local_pkgs)
            if not list((repo_root / 'third_party/KimodoMotionCorrection/bin').glob('_motion_correction*.so')):
                build_motion_correction_linux(repo_root, repo_root / 'runtime_exmr' / 'bin' / 'python3.12')

        # Cache built runtimes back to Google Drive for fast future sessions.
        try:
            _save_archive(repo_root, cache_archive, runtime_folders)
        except Exception as exc:
            print(f'[colab_setup] WARNING: Could not save runtime cache: {exc}', flush=True)

    status_path = write_models_status(repo_root, drive_root)
    print(f'[colab_setup] Model status written to {status_path}', flush=True)
    return {'gpu': gpu, 'restored_from_cache': restored, 'models_status': str(status_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Set up RGBMoCap runtimes on Google Colab Pro.')
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--drive-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('/content/rgbmocap_data'))
    parser.add_argument('--models', default='exmr,flowhmr,gvhmr', help='Comma-separated workflows to prepare')
    parser.add_argument('--force-rebuild', action='store_true')
    parser.add_argument('--scan-models-only', action='store_true')
    args = parser.parse_args(argv)

    if args.scan_models_only:
        path = write_models_status(args.repo_root, args.drive_root)
        print(f'Updated {path}')
        return 0

    models = [m.strip().lower() for m in args.models.split(',') if m.strip()]
    setup_runtimes(args.repo_root, args.drive_root, args.data_root, models=models, force_rebuild=args.force_rebuild)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
