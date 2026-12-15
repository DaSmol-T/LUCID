"""Recurrent-state reset schedules for the hidden-state ablation.

never    never reset; the state runs through the whole video (the default behaviour)
scene    reset at scene boundaries found by PySceneDetect
periodic reset every N frames
A reset clears the CfC hidden state and restores the centre-Gaussian previous-fixation prior.
"""

RESET_MODES = ("never", "scene", "periodic")
DEFAULT_RESET_INTERVAL = 30
SCENE_DETECTOR = "PySceneDetect ContentDetector (default threshold)"


def scene_cut_frames(video):
    """0-based indices of the first frame of every scene after the first."""
    try:
        from scenedetect import ContentDetector, detect
    except ImportError as exc:
        raise RuntimeError("Scene-based reset needs PySceneDetect: pip install scenedetect[opencv]") from exc
    scenes = detect(str(video), ContentDetector())
    return sorted({int(start.get_frames()) for start, _ in scenes} - {0})


def check_reset_options(mode, interval):
    if mode not in RESET_MODES:
        raise ValueError(f"Unknown reset mode: {mode}")
    if mode == "periodic" and (interval is None or int(interval) != interval or interval < 1):
        raise ValueError("Periodic reset needs a positive integer interval")


class ResetSchedule:
    """Decides, before each frame, whether the recurrent state starts fresh."""

    def __init__(self, mode="never", interval=None, video=None):
        check_reset_options(mode, interval)
        self.mode = mode
        self.interval = int(interval) if mode == "periodic" else None
        self.cuts = frozenset(scene_cut_frames(video)) if mode == "scene" else frozenset()

    def should_reset(self, frame_index):
        if frame_index == 0 or self.mode == "never":
            return False
        if self.mode == "scene":
            return frame_index in self.cuts
        return frame_index % self.interval == 0

    def record(self):
        record = dict(reset_mode=self.mode, reset_interval=self.interval)
        if self.mode == "scene":
            record.update(scene_cut_frames=sorted(self.cuts), scene_detector=SCENE_DETECTOR)
        return record
