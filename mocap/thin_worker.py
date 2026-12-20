"""Lightweight local worker for non-GPU stages in the thin Windows executable.

Runs without PyTorch, CUDA, or the managed multi-runtime environments.
Supports: prepare (without RIFE), save_fbx, copy_bvh, save_blend,
save_blend_scene, stream_reference, save_project, object_fbx.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

from .motion_tools import MOTION_TOOLS, RESULTS, has_handflow, result_options
from .storage import atomic_json

PREFIX = '@@MOCAP@@'


def emit(kind: str, **data) -> None:
    print(PREFIX + json.dumps({'type': kind, **data}, ensure_ascii=False), flush=True)


def _run_prepare(args) -> int:
    if args.rife_interpolation:
        raise RuntimeError('RIFE frame interpolation requires Google Colab Pro or a local GPU runtime.')
    from .video import prepare
    project = prepare(
        args.video.resolve(),
        args.start,
        args.end,
        motion_tool=args.motion_tool or 'gvhmr',
        project=args.project.resolve() if args.project else None,
        rife=False,
        emit=emit,
        fps_mode=args.fps_mode,
    )
    manifest = json.loads((project / 'project.json').read_text(encoding='utf-8'))
    if args.motion_tool == 'flowhmr':
        manifest['flow_options'] = {
            **manifest.get('flow_options', {}),
            'camera_interval': int(os.environ.get('RGB_MOCAP_FLOW_INTERVAL', '0')),
            'fast_sam': os.environ.get('RGB_MOCAP_FLOW_FAST_SAM', '1') == '1',
            'sam_batch4': os.environ.get('RGB_MOCAP_FLOW_BATCH4', '1') == '1',
            'sam_gpu_crop': os.environ.get('RGB_MOCAP_FLOW_GPU_CROP', '1') == '1',
            'sam_hand_stride4': os.environ.get('RGB_MOCAP_FLOW_HAND_STRIDE4', '1') == '1',
        }
        from .vggt_camera_opt import enabled
        if 'RGB_MOCAP_FLOW_CAMERA_MODEL' in os.environ:
            manifest['flow_options']['camera_model'] = os.environ['RGB_MOCAP_FLOW_CAMERA_MODEL']
        vggt_opt = os.environ.get('RGB_MOCAP_FLOW_VGGT_OPT')
        manifest['flow_options']['vggt_opt'] = enabled(manifest['flow_options']) if vggt_opt is None else vggt_opt == '1'
        manifest['flow_options']['hamer'] = os.environ.get('RGB_MOCAP_FLOW_HAMER', '0') == '1'
        if manifest['flow_options']['hamer']:
            manifest['flow_options'].update(fast_sam=True, sam_hand_stride4=True)
    if args.motion_tool == 'exmr':
        from .exmr_options import options
        manifest['exmr_options'] = options(json.loads(os.environ.get('RGB_MOCAP_EXMR_OPTIONS', '{}')))
    if args.motion_tool:
        manifest.setdefault('pipeline', {})['model'] = args.motion_tool
    if args.result != 'auto':
        manifest['pipeline'] = {
            'model': args.motion_tool or 'gvhmr',
            'result': args.result,
            'htd_refine': result_options(args.result)[0],
            'footmr': result_options(args.result)[1],
            'handflow': has_handflow(args.result),
        }
        if args.result.startswith('corrected_'):
            manifest['correction'] = {
                'auto_floor': args.floor is None,
                'floor': float(args.floor or 0),
                'preset': args.correction_preset,
                'pelvis_offset': args.pelvis_offset,
                'mode': args.correction_mode,
                'foot_lock': bool(args.foot_lock),
                'hand_lock': bool(args.hand_lock),
                'body_contact': bool(args.body_contact),
                'hand_floor_guard': bool(args.hand_floor_guard),
                'knee_pin': bool(args.knee_pin),
                'stay_in_place': bool(args.stay_in_place),
                'finger_smoothing': bool(args.finger_smoothing),
            }
    atomic_json(project / 'project.json', manifest)
    emit('prepared', project=str(project), manifest={k: v for k, v in manifest.items() if k != 'original_times'})
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--project', type=Path)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float)
    parser.add_argument('--rife-interpolation', action='store_true')
    parser.add_argument('--fps-mode', choices=('default', 'original'), default='default')
    parser.add_argument('--motion-tool', choices=list(MOTION_TOOLS))
    parser.add_argument('--result', choices=['auto', *RESULTS], default='auto')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--floor', type=float)
    from .correction_settings import PRESETS
    parser.add_argument('--correction-preset', choices=list(PRESETS), default='normal')
    parser.add_argument('--foot-lock', type=int, choices=(0, 1), default=1)
    parser.add_argument('--hand-lock', type=int, choices=(0, 1), default=0)
    parser.add_argument('--body-contact', type=int, choices=(0, 1), default=0)
    parser.add_argument('--hand-floor-guard', type=int, choices=(0, 1), default=0)
    parser.add_argument('--knee-pin', type=int, choices=(0, 1), default=0)
    parser.add_argument('--stay-in-place', type=int, choices=(0, 1), default=0)
    parser.add_argument('--finger-smoothing', type=int, choices=(0, 1), default=0)
    parser.add_argument('--correction-mode', choices=['flat', 'multi_level'], default='flat')
    parser.add_argument('--pelvis-offset', type=float, default=0.0)
    args, extra = parser.parse_known_args(argv)
    started = time.monotonic()

    try:
        if args.stage == 'prepare':
            return _run_prepare(args)
        if args.stage == 'save_fbx':
            from .fbx_export import run
            count = run(args.output, emit)
            emit('complete', stage='save_fbx', files=count, elapsed=time.monotonic() - started)
            return 0
        if args.stage == 'copy_bvh':
            from .export_copy import run
            count = run(args.output, emit)
            emit('complete', stage='copy_bvh', files=count, elapsed=time.monotonic() - started)
            return 0
        if args.stage in ('save_blend', 'save_blend_scene'):
            from .blend_export_worker import main as blend_main
            old_argv = sys.argv
            try:
                sys.argv = ['blend_export_worker', args.stage, *(['--request', str(args.request)] if args.request else []), *(['--output', str(args.output)] if args.output else []), *extra]
                return int(blend_main(emit) or 0)
            finally:
                sys.argv = old_argv
        if args.stage == 'stream_reference':
            from .stream_reference import main as stream_ref_main
            old_argv = sys.argv
            try:
                sys.argv = ['stream_reference', args.stage, *(['--request', str(args.request)] if args.request else []), *(['--output', str(args.output)] if args.output else []), *extra]
                return int(stream_ref_main(emit) or 0)
            finally:
                sys.argv = old_argv
        if args.stage == 'save_project':
            from .project_save import main as save_project_main
            old_argv = sys.argv
            try:
                sys.argv = ['project_save', args.stage, *(['--request', str(args.request)] if args.request else []), *(['--output', str(args.output)] if args.output else []), *extra]
                return int(save_project_main(emit) or 0)
            finally:
                sys.argv = old_argv
        if args.stage == 'object_fbx':
            from .object_fbx import main as object_fbx_main
            old_argv = sys.argv
            try:
                sys.argv = ['object_fbx', args.stage, *(['--request', str(args.request)] if args.request else []), *(['--output', str(args.output)] if args.output else []), *extra]
                return int(object_fbx_main(emit) or 0)
            finally:
                sys.argv = old_argv
        raise RuntimeError(f'Stage "{args.stage}" requires Google Colab Pro or a local GPU runtime.')
    except Exception as error:
        details = traceback.format_exc()
        print(details, file=sys.stderr, flush=True)
        from .storage import path_error_message
        emit('failed', stage=args.stage, message=path_error_message(error))
        return 1


def command(stage: str, args=()) -> list[str]:
    if getattr(sys, 'frozen', False):
        return [str(sys.executable), '--thin-worker', stage, *map(str, args)]
    return [str(sys.executable), '-X', 'utf8', '-u', '-m', 'mocap.thin_worker', stage, *map(str, args)]


if __name__ == '__main__':
    raise SystemExit(main())
