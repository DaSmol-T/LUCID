"""Pool per-video compression evaluations into cross-video statistics and figures, without re-scoring.

Run after one `run_pipeline.py --video <name> --output-dir "output file/runs/<name>"` per video:
    python -m Encoder.pool_results --runs-dir "output file/runs"
Reads <runs-dir>/*/compression_evaluation/results.json and writes <runs-dir>/_pooled/.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gazelnn.dataset_stats import (add_statistics_arguments, validate_statistics, aggregate_records,
                                   paired_comparisons, statistics_protocol, write_dataset_report)
from gazelnn.paths import OUTPUT_FILE_DIR

POOLED_METRICS = ["bitrate_kbps", "size_mb", "mse_global", "mse_roi", "mse_periphery",
                  "psnr_global", "psnr_roi", "psnr_periphery", "ssim_global", "ssim_roi", "ssim_periphery",
                  "ms_ssim_global", "vmaf_global", "psnr_p5", "ssim_p5", "ms_ssim_p5", "vmaf_p5", "vmaf_min",
                  "encode_fps", "pipeline_fps", "pipeline_processing_ms_per_frame"]
BD_PANELS = (("bdrate_vmaf_pct", "Full-frame VMAF"), ("bdrate_psnr_roi_pct", "Predicted-ROI PSNR"),
             ("bdrate_psnr_periphery_pct", "Periphery PSNR"))


def load_runs(runs_dir, skip):
    """Per-video results.json files, one per run folder, in a stable order."""
    runs = []
    for path in sorted(Path(runs_dir).glob("*/compression_evaluation/results.json")):
        if skip in path.parents:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        clips = {r["clip"] for r in data["detailed"]}
        runs.append(dict(folder=path.parents[1], data=data, clips=clips))
    if not runs:
        raise ValueError(f"No compression_evaluation/results.json under {runs_dir}")
    seen = {}
    for run in runs:
        for clip in run["clips"]:
            if clip in seen:
                raise ValueError(f"Video {clip} appears in {seen[clip]} and {run['folder']}; each video may be pooled once")
            seen[clip] = run["folder"]
    return runs


def runtime_table(records):
    """Mean per-video processing cost and encoding speed for each method."""
    table = {}
    for method in sorted({r["method"] for r in records}):
        per_video = {}
        for r in records:
            if r["method"] == method:
                per_video.setdefault(r["clip"], []).append(r)
        def mean_of(key):
            values = [np.mean([x[key] for x in rows if x.get(key) is not None and np.isfinite(x[key])])
                      for rows in per_video.values() if any(x.get(key) is not None and np.isfinite(x[key]) for x in rows)]
            return float(np.mean(values)) if values else None
        table[method] = dict(pipeline_ms_per_frame=mean_of("pipeline_processing_ms_per_frame"), encode_fps=mean_of("encode_fps"))
    return table


def method_table(dataset, runtime):
    """One row per method against uniform: pooled BD-rate with interval, plus runtime (the cohort summary table)."""
    rows = []
    aggregate = {(r["test_method"], r["metric"]): r for r in dataset["bdrate_aggregate"] if r["anchor_method"] == "uniform"}
    for method in sorted({m for m, _ in aggregate}):
        row = dict(method=method)
        for key, _ in BD_PANELS:
            stats = aggregate.get((method, key), {})
            row.update({f"{key}_mean": stats.get("mean"), f"{key}_ci_low": stats.get("ci_low"),
                        f"{key}_ci_high": stats.get("ci_high"), f"{key}_n_videos": stats.get("n_videos")})
        row.update(runtime.get(method, {}))
        rows.append(row)
    return rows


def plot_pooled(summary_rows, dataset, out_dir, only=None, prefix="pooled"):
    """Per-video BD-rate points with the cohort mean and interval, then a method-by-video heat table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from Encoder.plot_bdrate import COLORS, METHOD_ORDER, SHORT_NAMES, save_figure
    SHORT_NAMES = {**SHORT_NAMES, **({"gaze": "GazeLNN"} if prefix == "main" else {})}
    rows = [r for r in summary_rows if r.get("anchor_method") == "uniform"]
    methods = [m for m in METHOD_ORDER if any(r["test_method"] == m for r in rows)]
    methods += sorted({r["test_method"] for r in rows} - set(methods))
    if only:
        methods = [m for m in methods if m in only]
    clips = sorted({r["clip"] for r in rows})
    if not methods:
        raise ValueError("No BD-rates against uniform to plot")
    aggregate = {(r["test_method"], r["metric"]): r for r in dataset["bdrate_aggregate"] if r["anchor_method"] == "uniform"}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(15, max(3.6, .7 * len(methods) + 1.6)), sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, BD_PANELS):
        for i, method in enumerate(methods):
            values = np.array([r[key] for r in rows if r["test_method"] == method and r.get(key) is not None], dtype=float)
            color = COLORS.get(method, "#444444")
            ax.scatter(values, i + rng.uniform(-.15, .15, len(values)), s=22, color=color, alpha=.6, zorder=3)
            stats = aggregate.get((method, key), {})
            if stats.get("mean") is not None:
                ax.scatter(stats["mean"], i, marker="D", s=60, color="black", zorder=4)
                if stats.get("ci_low") is not None:
                    ax.hlines(i, stats["ci_low"], stats["ci_high"], color="black", lw=2, zorder=4)
        ax.axvline(0, color="black", lw=.8)
        ax.set(xlabel="BD-rate relative to uniform (%)", title=title)
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(range(len(methods)), [SHORT_NAMES.get(m, m) for m in methods])
    axes[0].invert_yaxis()
    fig.suptitle(f"Across-video BD-rate ({len(clips)} videos): dots = videos, diamond = mean, bar = bootstrap interval")
    fig.supxlabel("Negative = bitrate saved at equal measured quality. Intervals resample videos; they need at least two.", fontsize=9)
    files = save_figure(fig, out_dir, f"{prefix}_bdrate_distribution")
    fig, axes = plt.subplots(1, 2, figsize=(max(8, 1.2 * len(clips)) * 1.4, max(3.2, .6 * len(methods) + 1.4)), layout="constrained")
    for ax, (key, title) in zip(axes, BD_PANELS[:2]):
        grid = np.full((len(methods), len(clips)), np.nan)
        for r in rows:
            if r.get(key) is not None and r["test_method"] in methods:
                grid[methods.index(r["test_method"]), clips.index(r["clip"])] = r[key]
        limit = np.nanmax(np.abs(grid)) if np.isfinite(grid).any() else 1
        image = ax.imshow(grid, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        for (y, x), value in np.ndenumerate(grid):
            if np.isfinite(value):
                ax.text(x, y, f"{value:+.1f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(clips)), [Path(c).stem for c in clips], rotation=40, ha="right", fontsize=7)
        ax.set_yticks(range(len(methods)), [SHORT_NAMES.get(m, m) for m in methods])
        ax.set_title(title + " BD-rate (%)")
        fig.colorbar(image, ax=ax, shrink=.8)
    files += save_figure(fig, out_dir, f"{prefix}_bdrate_heatmap")
    return files


FIGURE_SETS = {
    "main": ("center", "motion", "static_saliency", "gaze"),
    "ablation": ("gaze", "gaze_binary", "gaze_motion"),
}


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_FILE_DIR / "runs")
    parser.add_argument("--out-dir", type=Path, help="Default: <runs-dir>/_pooled")
    parser.add_argument("--no-plots", action="store_true")
    add_statistics_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate_statistics(args.bootstrap_samples, args.confidence)
        runs_dir = args.runs_dir.expanduser().resolve()
        out_dir = (args.out_dir or runs_dir / "_pooled").expanduser().resolve()
        runs = load_runs(runs_dir, out_dir)
        records = [r for run in runs for r in run["data"]["detailed"]]
        summary_rows = [r for run in runs for r in run["data"]["summary"]]
        names = sorted({r["clip"] for r in records})
        coverage = [c for run in runs for c in (run["data"].get("dataset") or {}).get("coverage", [])]
        settings = dict(samples=args.bootstrap_samples, confidence=args.confidence, seed=args.statistics_seed,
                        expected_videos=names)
        from Encoder.evaluate_compression import SUMMARY_METRICS
        bd_metrics = [key for name, _ in SUMMARY_METRICS for key in (f"bdrate_{name}_pct", f"bd_{name}")]
        bd_rows = [row for row in summary_rows if "anchor_method" in row]
        dataset = dict(videos=names, coverage=coverage,
            aggregate=aggregate_records(records, ["method", "label"], POOLED_METRICS, video_field="clip", **settings),
            paired=paired_comparisons(records, POOLED_METRICS, group_fields=["label"], video_field="clip", **settings),
            bdrate_aggregate=aggregate_records(bd_rows, ["anchor_method", "test_method"], bd_metrics, video_field="clip", **settings),
            protocol=statistics_protocol(args.bootstrap_samples, args.confidence, args.statistics_seed),
            sources=[str(run["folder"]) for run in runs])
        dataset["per_video"] = [dict(clip=r["clip"], method=r["method"], label=r["label"],
                                      **{k: r.get(k) for k in POOLED_METRICS}) for r in records]
        dataset["protocol"]["within_video"] = "Pooled from per-video evaluations: PSNR from pooled pixel MSE; SSIM/MS-SSIM/VMAF mean frames. Across videos: arithmetic mean of clip scores; BD curves fitted per clip before averaging."
        write_dataset_report(out_dir, dataset)
        write_rows(out_dir / "pooled_summary_bdrate.csv", summary_rows)
        table = method_table(dataset, runtime_table(records))
        write_rows(out_dir / "method_table.csv", table)
        figures = []
        if not args.no_plots:
            figures = plot_pooled(summary_rows, dataset, out_dir / "plots")
            for prefix, only in FIGURE_SETS.items():
                try:
                    figures += plot_pooled(summary_rows, dataset, out_dir / "plots", only=only, prefix=prefix)
                except ValueError:
                    pass
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Pooling failed: {exc}\n")
    print(f"Pooled {len(names)} videos from {len(runs)} runs -> {out_dir}")
    if len(names) < 2:
        print("Warning: one video only; intervals and paired tests are undefined.")
    print(f"Report: {out_dir / 'dataset_report.md'}\nTable: {out_dir / 'method_table.csv'}")
    for name in figures:
        print(f"Figure: {out_dir / 'plots' / name}")


if __name__ == "__main__":
    main()
