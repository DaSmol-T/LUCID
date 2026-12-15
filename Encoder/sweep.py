"""Encode reproducible CRF sweeps with uniform, gaze, center, motion and static saliency."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from gazelnn.paths import (STATIC_SALIENCY_CHECKPOINT, INPUT_VIDEO_DIR, OUTPUT_FILE_DIR,
                           discover_videos, video_id, compressed_names, reserve_compressed_names,
                           reserved_output_names)
from gazelnn.reset import DEFAULT_RESET_INTERVAL
from gazelnn.timing import DT_POLICY

from Encoder.runtime import subprocess_environment
from Encoder.workflow import encode_video, prepare_qp_maps, select_encoder, validate_qp_maps, video_info
from Encoder.baseline_qp_maps import binarize_maps, fuse_maps, generate_maps

from gazelnn.preprocessing import add_preprocessing_argument


# Methods that need the continuous gaze maps (also the shared scoring ROI).
GAZE_FAMILY = {'gaze', 'gaze_binary', 'gaze_motion', 'gaze_scene_reset', 'gaze_periodic_reset'}
RESET_METHODS = {'gaze_scene_reset': 'scene', 'gaze_periodic_reset': 'periodic'}


def relative_path(path, directory):
    path = Path(path).resolve()
    try:
        return Path(os.path.relpath(path, directory)).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', help='Only this video: a path, or a file name/stem in the input folder')
    parser.add_argument('--input-dir', type=Path, default=INPUT_VIDEO_DIR)
    parser.add_argument('--out-dir', '--output-dir', type=Path, default=OUTPUT_FILE_DIR)
    parser.add_argument('--qp-dir', type=Path, help='Single-video gaze QP cache override')
    parser.add_argument('--methods', nargs='+', choices=['uniform', 'gaze', 'gaze_binary', 'gaze_motion', 'gaze_scene_reset', 'gaze_periodic_reset', 'center', 'motion', 'static_saliency'], default=['uniform', 'gaze'])
    parser.add_argument('--static-checkpoint', type=Path, default=STATIC_SALIENCY_CHECKPOINT)
    parser.add_argument('--crfs', nargs='+', type=float, default=[18, 21, 24, 27, 30, 33])
    parser.add_argument('--preset', default='medium')
    parser.add_argument('--qp-min', type=float, default=-3)
    parser.add_argument('--qp-max', type=float, default=10)
    parser.add_argument('--spatial-sigma', type=float, default=1.5)
    parser.add_argument('--temporal-alpha', type=float, default=1)
    parser.add_argument('--motion-weight', type=float, default=0.3, help='Weight of the motion map in the gaze_motion fusion (0-1).')
    parser.add_argument('--reset-interval', type=int, default=DEFAULT_RESET_INTERVAL, help='Frames between resets for gaze_periodic_reset.')
    parser.add_argument('--center-sigma', type=float, default=0.2)
    parser.add_argument('--roi-source', type=Path, help='Single scoring QP directory, or a dataset root containing <video-id>/qp_gaze.')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate the completed dataset manifest immediately.')
    parser.add_argument('--reuse-qp', action='store_true', help='Reuse gaze maps for this exact source clip.')
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--compiler')
    parser.add_argument('--checkpoint', type=Path)
    add_preprocessing_argument(parser)
    args = parser.parse_args(argv)
    if any(not math.isfinite(v) or not 0 <= v <= 51 for v in args.crfs):
        parser.error('CRFs must be finite and between 0 and 51')
    if len(set(args.methods)) != len(args.methods) or len(set(args.crfs)) != len(args.crfs):
        parser.error('Methods and CRFs must be unique')
    if len({f'crf{value:g}' for value in args.crfs}) != len(args.crfs):
        parser.error('CRFs must have distinct filename labels; increase the spacing between values')
    if not all(map(math.isfinite, [args.qp_min, args.qp_max, args.spatial_sigma, args.temporal_alpha, args.center_sigma])) or args.qp_min >= args.qp_max or args.spatial_sigma < 0 or not 0 <= args.temporal_alpha <= 1 or args.center_sigma <= 0:
        parser.error('Invalid QP range, smoothing or center sigma')
    if not GAZE_FAMILY & set(args.methods) and args.roi_source is None:
        parser.error('Specify --roi-source for a shared scoring mask when omitting gaze')
    if args.reset_interval < 1:
        parser.error('--reset-interval must be a positive number of frames')
    if not 0 <= args.motion_weight <= 1:
        parser.error('--motion-weight must be between 0 and 1')
    if 'static_saliency' in args.methods and args.temporal_alpha != 1:
        parser.error('Static saliency requires --temporal-alpha 1')
    env = subprocess_environment()
    try:
        videos = discover_videos(args.input_dir, args.video)
        if args.qp_dir and len(videos) != 1:
            raise ValueError('--qp-dir requires exactly one input video')
        output = args.out_dir.expanduser().resolve()
        names = compressed_names(videos, output)
        final_names = reserved_output_names(output) | {name.casefold() for name in names.values()}
        destinations = set()
        variant_paths = {}
        for video in videos:
            video_info(video)
            for method in args.methods:
                for crf in args.crfs:
                    destination = output / f'{Path(names[video]).stem}_{method}_crf{crf:g}.mp4'
                    # An input may itself be named e.g. clip_gaze_crf20.mp4.
                    # Keep the sweep from replacing its final compressed video.
                    while destination.name.casefold() in final_names:
                        destination = destination.with_stem(destination.stem + '_sweep')
                    key = str(destination).casefold()
                    if key in destinations or destination.resolve() in videos:
                        raise ValueError(f'Sweep output conflicts with another output or source: {destination}')
                    destinations.add(key)
                    variant_paths[video, method, crf] = destination
        encoder = select_encoder(args.encoder, args.skip_build, args.compiler, env)
        output.mkdir(parents=True, exist_ok=True)
        reserve_compressed_names(names, output)
        clips = []
        protocol = None
        for video in videos:
            gaze_maps = args.qp_dir.resolve() if args.qp_dir else output / '_work' / video_id(video) / 'qp_gaze'
            roi = args.roi_source.resolve() if args.roi_source else None
            if roi and len(videos) > 1:
                roi = roi / video_id(video) / 'qp_gaze'
            if roi:
                validate_qp_maps(video, roi)
            clip, protocol = sweep_clip(args, video, output, gaze_maps, env, encoder, variant_paths, roi)
            clips.append(clip)
        manifest = dict(roi_percentile=25, protocol=protocol, clips=clips)
        pending = output / 'manifest.json.tmp'
        pending.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
        pending.replace(output / 'manifest.json')
        if args.evaluate:
            from Encoder.evaluate_compression import main as evaluate
            evaluate(['--manifest', str(output / 'manifest.json'), '--out-dir', str(output / 'compression_evaluation')])
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Sweep failed: {exc}\n')
    print(f"Manifest: {output / 'manifest.json'}")


def sweep_clip(args, video, output, gaze_maps, env, encoder, variant_paths, roi_override):
    maps, generation_times = {}, {'uniform': 0.0}
    if GAZE_FAMILY & set(args.methods):
        maps['gaze'] = gaze_maps
        generation_times['gaze'] = prepare_qp_maps(video, gaze_maps, args.reuse_qp, env,
            args.qp_min, args.qp_max, args.spatial_sigma, args.temporal_alpha, args.checkpoint, args.preprocessing)
    if 'gaze_binary' in args.methods:
        maps['gaze_binary'] = output / '_work' / video_id(video) / 'qp_gaze_binary'
        # Pipeline time includes producing the continuous gaze maps it is derived from.
        generation_times['gaze_binary'] = generation_times['gaze'] + binarize_maps(
            gaze_maps, maps['gaze_binary'], args.qp_min, args.qp_max)
        validate_qp_maps(video, maps['gaze_binary'])
    scene_cuts = None
    for method, mode in RESET_METHODS.items():
        if method in args.methods:
            maps[method] = output / '_work' / video_id(video) / f'qp_{method}'
            generation_times[method] = prepare_qp_maps(video, maps[method], args.reuse_qp, env,
                args.qp_min, args.qp_max, args.spatial_sigma, args.temporal_alpha, args.checkpoint, args.preprocessing,
                reset_mode=mode, reset_interval=args.reset_interval)
            if mode == 'scene':
                scene_cuts = json.loads((maps[method] / 'metadata.json').read_text())['scene_cut_frames']
    for method in ('center', 'motion', 'static_saliency'):
        # gaze_motion fuses against the motion maps, so they are built even if motion is not encoded.
        if method in args.methods or (method == 'motion' and 'gaze_motion' in args.methods):
            maps[method] = output / '_work' / video_id(video) / f'qp_{method}'
            generation_times[method] = generate_maps(video, maps[method], method, args.qp_min,
                args.qp_max, args.spatial_sigma, args.temporal_alpha, args.center_sigma, args.static_checkpoint)
            validate_qp_maps(video, maps[method])
    if 'gaze_motion' in args.methods:
        maps['gaze_motion'] = output / '_work' / video_id(video) / 'qp_gaze_motion'
        # Pipeline time covers both source map sets plus the fusion itself.
        generation_times['gaze_motion'] = generation_times['gaze'] + generation_times['motion'] + fuse_maps(
            gaze_maps, maps['motion'], maps['gaze_motion'], args.motion_weight)
        validate_qp_maps(video, maps['gaze_motion'])
    variants = []
    # Fresh empty directory guarantees zero offsets without deleting user files.
    with tempfile.TemporaryDirectory(prefix='uniform_qp_', dir=output) as empty:
        maps['uniform'] = Path(empty)
        for crf in args.crfs:
            label = f'crf{crf:g}'
            for method in args.methods:
                encoded = variant_paths[video, method, crf]
                duration = encode_video(encoder, video, encoded, maps[method], crf, args.preset, env)
                generation = generation_times[method]
                variant = dict(method=method, label=label, path=relative_path(encoded, output), crf=crf,
                               encode_time_s=duration, qp_generation_time_s=generation,
                               pipeline_time_s=duration + generation if generation is not None else None)
                if method != 'uniform':
                    variant['qp_dir'] = relative_path(maps[method], output)
                variants.append(variant)
    roi_source = roi_override or gaze_maps
    manifest = dict(roi_percentile=25, protocol=dict(preset=args.preset, qp_min=args.qp_min,
        dt_policy=DT_POLICY, requested_preprocessing=args.preprocessing,
        qp_max=args.qp_max, spatial_sigma=args.spatial_sigma, temporal_alpha=args.temporal_alpha,
        center_sigma=args.center_sigma, motion_weight=args.motion_weight, reset_interval=args.reset_interval, roi='one shared scoring mask for every method'), clips=[dict(
        name=video.name, reference=relative_path(video, output), roi_source=relative_path(roi_source, output),
        variants=variants)])
    if scene_cuts is not None:
        manifest['clips'][0]['scene_cut_frames'] = scene_cuts
    if 'static_saliency' in maps:
        manifest['protocol']['static_saliency'] = json.loads((maps['static_saliency'] / 'metadata.json').read_text())['saliency_model']
    return manifest["clips"][0], manifest["protocol"]


if __name__ == '__main__':
    main()
