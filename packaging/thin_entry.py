"""Entry point for the standalone thin RGBMoCap.exe (Google Colab Pro client)."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


def _log_crash(exc: BaseException) -> None:
    try:
        base = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path.cwd()
        (base / 'RGBMoCap-crash.log').write_text(traceback.format_exc(), encoding='utf-8')
    except OSError:
        pass


def main() -> int:
    try:
        os.environ['RGB_MOCAP_THIN_BUILD'] = '1'
        if getattr(sys, 'frozen', False):
            exe_dir = Path(sys.executable).resolve().parent
            os.environ.setdefault('RGB_MOCAP_DATA', str(exe_dir))
            ffmpeg_bin = exe_dir / 'tools' / 'bin'
            if ffmpeg_bin.is_dir():
                os.environ['PATH'] = str(ffmpeg_bin) + os.pathsep + os.environ.get('PATH', '')

        if len(sys.argv) >= 2 and sys.argv[1] == '--thin-worker':
            from mocap.thin_worker import main as thin_main
            return int(thin_main(sys.argv[2:]) or 0)

        from app import main as app_main
        return int(app_main() or 0)
    except Exception as exc:
        _log_crash(exc)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
