"""Build the standalone thin Windows executable `dist/RGBMoCap/RGBMoCap.exe`."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'packaging' / 'RGBMoCap.spec'
DIST_DIR = ROOT / 'dist' / 'RGBMoCap'


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())


def copy_ffmpeg(target_bin: Path) -> list[str]:
    target_bin.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ('ffmpeg.exe', 'ffprobe.exe'):
        src = shutil.which(name)
        if not src:
            print(f'[build_exe] WARNING: {name} not found on PATH; video trimming requires it.', flush=True)
            continue
        shutil.copy2(src, target_bin / name)
        copied.append(name)
    return copied


def write_debug_launcher(dist_dir: Path) -> None:
    content = (
        '@echo off\r\n'
        'setlocal\r\n'
        'cd /d "%~dp0"\r\n'
        'RGBMoCap.exe %*\r\n'
        'echo.\r\n'
        'echo Exited with code %errorlevel%.\r\n'
        'pause\r\n'
    )
    (dist_dir / 'RGBMoCap-Debug.cmd').write_text(content, encoding='ascii')


def verify_bundle(dist_dir: Path) -> None:
    exe = dist_dir / 'RGBMoCap.exe'
    if not exe.is_file():
        raise RuntimeError(f'Build failed: {exe} was not created.')
    forbidden = []
    for item in dist_dir.rglob('*'):
        name = item.name.lower()
        if any(tok in name for tok in ('torch_cpu', 'torch_cuda', 'cudnn', 'cublas', 'cusolver', 'cufft')):
            forbidden.append(item.relative_to(dist_dir).as_posix())
    if forbidden:
        raise RuntimeError(f'Forbidden heavy CUDA/PyTorch binaries leaked into thin build: {forbidden[:10]}')
    size_mib = dir_size_bytes(dist_dir) / (1024 ** 2)
    print(f'[build_exe] Bundle ready: {exe}', flush=True)
    print(f'[build_exe] Total size: {size_mib:.1f} MiB (zero PyTorch/CUDA)', flush=True)


def stage_root_assets(dist_dir: Path) -> None:
    """Copy small `ROOT / ...`-referenced files directly next to RGBMoCap.exe.

    PyInstaller 6 places spec `datas` inside `_internal/`, whereas upstream code
    reads these assets relative to `ROOT` (`Path(sys.executable).parent`).
    """
    dir_copies = [
        (ROOT / 'assets', dist_dir / 'assets'),
        (ROOT / 'mocap' / 'flow_soma' / 'calibration', dist_dir / 'mocap' / 'flow_soma' / 'calibration'),
    ]
    for src, dst in dir_copies:
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    file_copies = [
        (ROOT / 'colab' / 'RGBMoCap_Colab_Worker.ipynb', dist_dir / 'colab' / 'RGBMoCap_Colab_Worker.ipynb'),
        (ROOT / 'colab' / 'colab_setup.py', dist_dir / 'colab' / 'colab_setup.py'),
        (ROOT / 'colab' / 'colab_worker.py', dist_dir / 'colab' / 'colab_worker.py'),
        (ROOT / 'installer' / 'gemx-models.json', dist_dir / 'installer' / 'gemx-models.json'),
        (ROOT / 'installer' / 'camera-alignment.json', dist_dir / 'installer' / 'camera-alignment.json'),
        (ROOT / 'installer' / 'face-windows.lock', dist_dir / 'installer' / 'face-windows.lock'),
    ]
    for src, dst in file_copies:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def main() -> int:
    for mod in ('torch', 'torchvision', 'torchaudio'):
        if mod in sys.modules:
            raise RuntimeError('Refusing to build thin exe from an environment with PyTorch imported.')
    cmd = [
        sys.executable,
        '-m', 'PyInstaller',
        '--noconfirm',
        '--clean',
        '--distpath', str(ROOT / 'dist'),
        '--workpath', str(ROOT / 'build' / 'pyinstaller'),
        str(SPEC),
    ]
    print('[build_exe] Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    stage_root_assets(DIST_DIR)
    print('[build_exe] Staged ROOT-relative assets, colab files, and metadata JSONs.', flush=True)
    copied = copy_ffmpeg(DIST_DIR / 'tools' / 'bin')
    print(f'[build_exe] Bundled FFmpeg tools: {copied}', flush=True)
    write_debug_launcher(DIST_DIR)
    verify_bundle(DIST_DIR)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
