"""Generate center, motion, static-saliency, binary-gaze and gaze+motion QP maps on the shared grid."""

import json
import math
from pathlib import Path
import time

import numpy as np

from Baselines.maps import FrameControl, qp_offsets
from gazelnn.paths import STATIC_SALIENCY_CHECKPOINT


def generate_maps(video, output_dir, method, qp_min=-3, qp_max=10,
                  spatial_sigma=1.5, temporal_alpha=1, center_sigma=0.2,
                  static_checkpoint=STATIC_SALIENCY_CHECKPOINT):
    import cv2
    start = time.perf_counter()
    if method == "static_saliency":
        if temporal_alpha != 1:
            raise ValueError("Static saliency requires temporal_alpha=1 for independent per-frame inference")
        from Baselines.static_saliency import StaticSaliency
        control = StaticSaliency(static_checkpoint, spatial_sigma=spatial_sigma)
    else:
        control = FrameControl(method, center_sigma=center_sigma, spatial_sigma=spatial_sigma,
                               temporal_alpha=temporal_alpha)
    cap = cv2.VideoCapture(str(video))
    output_dir = Path(output_dir)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        mb_width, mb_height = (width + 15) // 16, (height + 15) // 16
        output_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            offsets = qp_offsets(control(frame), mb_height, mb_width, qp_min, qp_max)
            offsets.tofile(output_dir / f"qpoffset_{count:06d}.bin")
            count += 1
        if count == 0:
            raise RuntimeError(f"No decoded frames: {video}")
        metadata = dict(method=method, source_video=str(Path(video).resolve()), num_frames=count,
                        mb_width=mb_width, mb_height=mb_height, qp_min=qp_min, qp_max=qp_max,
                        spatial_sigma=spatial_sigma, temporal_alpha=temporal_alpha, center_sigma=center_sigma,
                        heatmap_shape=[32, 48], dtype="float32", order="raster_scan_row_major",
                        flat_map_policy="zero QP offsets")
        if method == "static_saliency":
            metadata["saliency_model"] = control.provenance
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    finally:
        cap.release()
    return time.perf_counter() - start


def binarize_maps(source_dir, output_dir, qp_min=-3, qp_max=10, roi_percentile=25):
    """Two-level ROI ablation derived from the continuous gaze QP maps.

    Per frame, the top `roi_percentile` percent of macroblocks (lowest continuous
    offset, rounded up, stable tie order) get `qp_min`; every other block gets
    `qp_max`. Flat frames keep zero offsets, matching the continuous maps.
    """
    if not 0 < roi_percentile < 100:
        raise ValueError("roi_percentile must be between 0 and 100")
    start = time.perf_counter()
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    metadata = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(metadata["num_frames"]):
        offsets = np.fromfile(source_dir / f"qpoffset_{index:06d}.bin", dtype=np.float32)
        binary = np.zeros_like(offsets)
        if offsets.max() > offsets.min():
            keep = math.ceil(offsets.size * roi_percentile / 100)
            binary[:] = qp_max
            binary[np.argsort(offsets, kind="stable")[:keep]] = qp_min
        binary.tofile(output_dir / f"qpoffset_{index:06d}.bin")
    metadata.update(method="gaze_binary", derived_from=str(source_dir.resolve()), qp_min=qp_min, qp_max=qp_max,
                    roi_percentile=roi_percentile, levels=[qp_min, qp_max])
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return time.perf_counter() - start


def fuse_maps(gaze_dir, motion_dir, output_dir, weight=0.3):
    """Late fusion of GazeLNN and frame-difference motion cues in QP-offset space.

    offset = (1 - weight) * gaze + weight * motion. Both maps share the grid and the
    [qp_min, qp_max] range, so the blend stays inside it. Where the motion map is flat
    (e.g. the first frame, which has no predecessor) the gaze offsets are kept unchanged.
    """
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Motion weight must be between 0 and 1")
    start = time.perf_counter()
    gaze_dir, motion_dir, output_dir = Path(gaze_dir), Path(motion_dir), Path(output_dir)
    metadata = json.loads((gaze_dir / "metadata.json").read_text(encoding="utf-8"))
    motion_metadata = json.loads((motion_dir / "metadata.json").read_text(encoding="utf-8"))
    keys = ("num_frames", "mb_width", "mb_height", "qp_min", "qp_max")
    if [metadata.get(k) for k in keys] != [motion_metadata.get(k) for k in keys]:
        raise ValueError("Gaze and motion QP maps must share frame count, grid and QP range")
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(metadata["num_frames"]):
        name = f"qpoffset_{index:06d}.bin"
        gaze = np.fromfile(gaze_dir / name, dtype=np.float32)
        motion = np.fromfile(motion_dir / name, dtype=np.float32)
        fused = gaze if motion.max() <= motion.min() else (1 - weight) * gaze + weight * motion
        np.clip(fused, metadata["qp_min"], metadata["qp_max"]).astype(np.float32).tofile(output_dir / name)
    metadata.update(method="gaze_motion", motion_weight=weight, derived_from=[str(gaze_dir.resolve()), str(motion_dir.resolve())],
                    fusion="late fusion in QP-offset space")
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return time.perf_counter() - start
