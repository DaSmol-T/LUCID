"""Fail-closed integrity and explicit 1-based DIEM frame mapping contracts.

Frame identity and nominal FPS do not establish external gaze-clock sync.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gazelnn.paths import file_sha256
from gazelnn.preprocessing import preprocessing_implementation_sha256, preprocessing_spec
from gazelnn.timing import frame_interval


def target_alignment_record(source, count, fps):
    return dict(version=1, source_sha256=file_sha256(source), source_frame_count=count,
                fps=float(fps), first_frame_number=1, unused_target_index=0,
                time_basis="annotation_frame_number_at_nominal_fps",
                timestamp_alignment_verified=False)


def read_target_alignment(data):
    if "alignment_json" not in data or "frame_numbers" not in data:
        raise ValueError("Targets lack frame/source alignment metadata; rebuild with diem/build_heatmaps.py")
    record = json.loads(str(data["alignment_json"]))
    count = record.get("source_frame_count", 0)
    if record.get("version") != 1 or not isinstance(count, int) or count <= 0 or \
            record.get("first_frame_number") != 1 or record.get("unused_target_index") != 0 or \
            len(record.get("source_sha256", "")) != 64:
        raise ValueError("Invalid DIEM target alignment contract")
    frame_interval(record["fps"])
    maps, valid = data["heatmaps"], data["valid"]
    if maps.ndim != 3 or not all(maps.shape) or valid.shape != (len(maps),) or valid.dtype != np.bool_:
        raise ValueError("Targets need heatmaps (T,H,W) and boolean valid (T,)")
    expected = np.r_[-1, np.arange(1, count + 1)]
    if not np.array_equal(data["frame_numbers"], expected) or len(data["valid"]) != count + 1:
        raise ValueError("Target frame numbers/count differ from source mapping")
    if valid[0] or np.any(maps[0]):
        raise ValueError("Unused DIEM annotation index zero must be empty and invalid")
    return record


def validate_frame_cache(folder, image_size, source=None):
    folder = Path(folder)
    metadata_path = folder / "frames_metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"Missing frame integrity metadata at {folder}; re-extract frames")
    record = json.loads(metadata_path.read_text(encoding="utf-8"))
    count = record.get("num_frames", 0)
    if record.get("version") != 2 or not isinstance(count, int) or count <= 0 or record.get("start_number") != 1 or \
            record.get("image_size") != list(image_size) or \
            record.get("resize") != preprocessing_spec(image_size)["resize"] or \
            record.get("preprocessing_implementation_sha256") != preprocessing_implementation_sha256():
        raise ValueError(f"Frame preparation/integrity contract differs at {folder}; re-extract frames")
    frame_interval(record["fps"])
    source = Path(source or record["source_video"])
    if not source.is_file() or file_sha256(source) != record.get("source_sha256"):
        raise ValueError(f"Frame source is missing or has changed: {source}")
    expected = {f"frame_{i:06d}.png" for i in range(1, count + 1)}
    if {p.name for p in folder.glob("frame_*.png")} != expected or set(record.get("frame_sha256", {})) != expected:
        raise ValueError(f"Missing/extra frame PNGs or incomplete hashes at {folder}; re-extract frames")
    for name in sorted(expected):
        validate_frame_file(folder / name, image_size, record["frame_sha256"][name])
    return record


def validate_frame_file(path, image_size, expected_hash):
    if not path.is_file() or file_sha256(path) != expected_hash:
        raise ValueError(f"Missing or changed frame PNG: {path}")
    try:
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != tuple(reversed(image_size)):
                raise ValueError(f"Frame must be RGB with size {image_size}: {path}")
            image.load()
            return np.array(image, dtype=np.uint8)
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Corrupt frame PNG: {path}") from exc
