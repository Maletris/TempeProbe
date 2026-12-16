"""Commands for immutable, independently reusable analysis products."""

from argparse import ArgumentParser
import json
from pathlib import Path
from xml.etree.ElementTree import ParseError


COMMANDS = {"detect", "preview-detection", "filter-roi", "preview-roi", "link", "preview-links",
            "score-points", "score-links", "diffusion", "temperature", "plot-distribution",
            "plot-temperature", "analyze-all", "pipeline"}


def main(argv: list[str]) -> None:
    from .linking import link, preview_links
    from .analysis_figures import plot_distribution, plot_temperature
    from .analysis_pipeline import analyze_all, pipeline
    from .diffusion import analyze
    from .localization import detect, preview_detection
    from .roi import filter_roi, preview_roi
    from .truth_analysis import score_links, score_points
    from .temperature import summarize_temperature

    parser = ArgumentParser(prog="simu-v2")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in sorted(COMMANDS):
        p = commands.add_parser(command)
        if command == "temperature":
            p.add_argument("inputs", nargs="+", type=Path)
            p.add_argument("--out", type=Path, required=True)
            continue
        if command in ("plot-distribution", "plot-temperature"):
            p.add_argument("table", type=Path)
            if command == "plot-distribution":
                p.add_argument("--summary", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True, help="New PNG/SVG filename stem")
            continue
        if command in ("analyze-all", "pipeline"):
            if command == "pipeline":
                p.add_argument("config", type=Path)
                p.add_argument("--runs", type=Path, default=Path("runs"))
                destination = p.add_mutually_exclusive_group(required=True)
                destination.add_argument("--out", type=Path, help="Confirmed new batch directory")
                destination.add_argument("--suggest-out", action="store_true")
                p.add_argument("--resume", action="store_true")
            else:
                p.add_argument("movie", type=Path)
                p.add_argument("--out", type=Path, required=True, help="Analysis cache directory")
            p.add_argument("--fiji", type=Path)
            p.add_argument("--timeout-s", type=float, default=300)
            p.add_argument("--radius-um", type=float, default=.24)
            p.add_argument("--threshold", type=float, default=500)
            p.add_argument("--margin-um", type=float, default=.5)
            p.add_argument("--link-um", type=float)
            p.add_argument("--gap-um", type=float)
            p.add_argument("--match-um", type=float, default=.45)
            p.add_argument("--preview-frame", type=int, default=0)
            p.add_argument("--no-gap", action="store_true")
            p.add_argument("--no-truth", action="store_true")
            continue
        p.add_argument("movie", type=Path)
        p.add_argument("--out", type=Path, required=True)
        if command in ("preview-detection", "filter-roi", "preview-roi"):
            p.add_argument("--detection", type=Path, required=True)
        if command in ("preview-roi", "link", "preview-links", "score-points", "score-links", "diffusion"):
            p.add_argument("--roi", type=Path, required=True)
        if command in ("detect", "link"):
            p.add_argument("--fiji", type=Path)
            p.add_argument("--timeout-s", type=float, default=300)
        if command.startswith("preview-"):
            p.add_argument("--frame", type=int, required=True)
        if command == "detect":
            p.add_argument("--radius-um", type=float, default=.24)
            p.add_argument("--threshold", type=float, default=500)
            p.add_argument("--frame-range", nargs=2, type=int, metavar=("START", "STOP"))
        if command == "filter-roi":
            p.add_argument("--margin-um", type=float, default=.5)
        if command == "link":
            p.add_argument("--link-um", type=float)
            p.add_argument("--gap-um", type=float)
            p.add_argument("--no-gap", action="store_true")
        if command in ("preview-links", "score-links", "diffusion"):
            p.add_argument("--linking", type=Path, required=True)
        if command == "score-points":
            p.add_argument("--match-um", type=float, default=.45)
            p.add_argument("--motion", type=Path)
        if command == "score-links":
            p.add_argument("--scoring", type=Path, required=True)
        if command == "diffusion":
            p.add_argument("--truth", action="store_true", help="Include the verified endpoint reference")
            p.add_argument("--motion", type=Path, help="Alternate path to the same motion archive")
    a = parser.parse_args(argv)
    report = None
    try:
        match a.command:
            case "detect":
                report = detect(a.movie, a.out, radius_um=a.radius_um, threshold=a.threshold, fiji=a.fiji,
                                timeout_s=a.timeout_s, frame_range=tuple(a.frame_range) if a.frame_range else None)
            case "preview-detection":
                preview_detection(a.movie, a.detection, a.frame, a.out)
            case "filter-roi":
                report = filter_roi(a.movie, a.detection, a.out, margin_um=a.margin_um)
            case "preview-roi":
                preview_roi(a.movie, a.detection, a.roi, a.frame, a.out)
            case "link":
                report = link(a.movie, a.roi, a.out, link_um=a.link_um, gap_um=a.gap_um,
                              allow_gap=not a.no_gap, fiji=a.fiji, timeout_s=a.timeout_s)
            case "preview-links":
                preview_links(a.movie, a.roi, a.linking, a.frame, a.out)
            case "score-points":
                report = score_points(a.movie, a.roi, a.out, radius_um=a.match_um, motion=a.motion)
            case "score-links":
                report = score_links(a.movie, a.roi, a.linking, a.scoring, a.out)
            case "diffusion":
                report = analyze(a.movie, a.roi, a.linking, a.out, motion=a.motion, include_truth=a.truth)
            case "temperature":
                report = summarize_temperature(a.inputs, a.out)
            case "plot-distribution":
                plot_distribution(a.table, a.summary, a.out)
            case "plot-temperature":
                plot_temperature(a.table, a.out)
            case "analyze-all" | "pipeline":
                opts = dict(radius_um=a.radius_um, threshold=a.threshold, margin_um=a.margin_um,
                            link_um=a.link_um, gap_um=a.gap_um, allow_gap=not a.no_gap, match_um=a.match_um,
                            preview_frame=a.preview_frame, fiji=a.fiji, truth=not a.no_truth, timeout_s=a.timeout_s)
                if a.command == "pipeline":
                    if a.resume and a.out is None:
                        parser.error("--resume requires --out")
                    report = pipeline(a.config, a.runs, a.out, resume=a.resume, **opts)
                    if a.suggest_out:
                        print(report["suggested_out"])
                        return
                else:
                    report = analyze_all(a.movie, a.out, **opts)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, ParseError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(directory=str(a.out), stage=report), indent=2, allow_nan=False))
