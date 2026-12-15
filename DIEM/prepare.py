"""Prepare DIEM training data: parse gaze, build heatmaps, extract frames, inspect calibration.

Training is a separate, explicit step: python finetune_diem.py
"""

import argparse
import csv
import subprocess
import sys

from DIEM import config as cfg
from gazelnn.paths import PROJECT_ROOT


def run_script(module, *args):
    print(f"Starting DIEM.{module}...", flush=True)
    subprocess.run([sys.executable, "-m", f"DIEM.{module}", *args], cwd=PROJECT_ROOT, check=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    try:
        for script in ("parse_gaze", "build_heatmaps", "extract_frames"):
            run_script(script)
        videos = []
        report = cfg.OUTPUT_ROOT / "calibration_report.csv"
        if report.exists():
            with report.open(newline="", encoding="utf-8") as stream:
                videos = [row["video"] for row in csv.DictReader(stream)
                          if row.get("needs_review") == "no"]
        args = ["--frames", "5"]
        if videos:
            args += ["--videos", ",".join(videos)]
        run_script("inspect_calibration", *args)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"DIEM preparation stopped: {exc}")


if __name__ == "__main__":
    main()
