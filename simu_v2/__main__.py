from argparse import ArgumentParser
from decimal import Decimal, DecimalException
from importlib.util import find_spec
import json
from pathlib import Path
import sys

from .controller import Experiment, inspect_exposure, inspect_motion, inspect_optics, replay_movie
from .view import gate_preview, preview


def seconds(ms: str) -> float:
    try:
        return float(Decimal(ms) / 1000)
    except DecimalException as exc:
        raise ValueError("Invalid time in milliseconds") from exc


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {
        "detect", "preview-detection", "filter-roi", "preview-roi", "link", "preview-links", "score-points", "score-links",
        "diffusion", "temperature", "plot-distribution", "plot-temperature", "analyze-all", "pipeline",
    }:
        from .analysis_cli import main as analysis_main

        analysis_main(sys.argv[1:])
        return
    parser = ArgumentParser(prog="simu-v2", allow_abbrev=False,
                            description="Prepare, inspect and replay CPU microscopy experiments.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Print the effective settings as JSON (default)")
    mode.add_argument("--suggest-out", action="store_true", help="Print only the suggested batch path")
    mode.add_argument("--suggest-gates", action="store_true", help="Print the unvalidated tracking budget only")
    mode.add_argument("--generate-motion", action="store_true", help="Generate motion.h5 in a new --out directory")
    mode.add_argument("--inspect-motion", type=Path, help="Verify an archive read-only and show motion statistics")
    mode.add_argument("--inspect-exposure", type=Path, help="Check full-window emission counts and time means")
    mode.add_argument("--inspect-optics", type=Path, help="Check PSF coverage and per-frame photon budgets")
    mode.add_argument("--inspect-camera", type=Path, help="Check photon, electron and EMCCD frame statistics")
    mode.add_argument("--inspect-psf", action="store_true", help="Validate a PSF without a motion archive")
    mode.add_argument("--verify-movie", type=Path, help="Check a completed movie directory and source archive")
    parser.add_argument("--replay", type=Path, help="Render a motion archive; requires --suggest-out or --out")
    parser.add_argument("--motion-id", help="Expected motion content ID for --replay")
    parser.add_argument("--measured-psf", type=Path, help="JSON calibration for a measured TIFF stack")
    parser.add_argument("--psf-model", help="PSFGenerator diffraction model: GL (default), RW or BW")
    parser.add_argument("--psf-na", type=float, help="Numerical aperture for PSFGenerator")
    parser.add_argument("--psf-nm", type=float, help="Emission wavelength in nm for PSFGenerator")
    parser.add_argument("--psf-dir", type=Path, help="Explicit legacy MAT directory, not used by PSFGenerator")
    parser.add_argument("--frame", type=int, help="Inspect a single zero-based frame")
    parser.add_argument("--particle-id", type=int, help="Show one particle from the selected frame")
    parser.add_argument("--out", type=Path, help="New directory for configuration, motion or movie")
    parser.add_argument("--config", type=Path, help="JSON scene settings; CLI overrides take precedence")
    parser.add_argument("--frames", type=int, help="Number of acquired frames")
    parser.add_argument("--exposure-ms", type=seconds, help="Exposure time in milliseconds")
    parser.add_argument("--frame-interval-ms", type=seconds, help="Start-to-start interval in milliseconds")
    parser.add_argument("--seed", type=int, help="Nonnegative master seed")
    parser.add_argument("--temperature-c", type=float, help="Sample temperature in Celsius")
    parser.add_argument("--medium", help="Liquid identifier")
    parser.add_argument("--diameter-nm", type=float, help="Hydrodynamic diameter in nm")
    parser.add_argument("--concentration-um3", type=float, help="Particle number concentration, particles/um^3")
    parser.add_argument("--motion-span-um", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Full sample-space dimensions in um")
    parser.add_argument("--brightness-mean", type=float, help="Parent Gaussian mean in photons/particle/s")
    parser.add_argument("--brightness-std", type=float, help="Parent Gaussian standard deviation in photons/particle/s")
    parser.add_argument("--background-per-pixel-s", type=float, help="Background photons per pixel per second")
    parser.add_argument("--fov-um", type=float, help="Side of the square camera field in um")
    parser.add_argument("--pixels", type=int, help="Number of pixels per side")
    parser.add_argument("--pixel-um", type=float, help="Optional check against field size / pixels")
    parser.add_argument("--edge-margin-um", type=float, help="Analysis margin excluded on each side in um")
    parser.add_argument("--link-um", type=float, help="Override the adjacent-frame distance in um")
    parser.add_argument("--gap-um", type=float, help="Override the distance across one missed frame in um")
    args = parser.parse_args()
    optical = args.inspect_optics or args.inspect_camera
    inspection = args.inspect_motion or args.inspect_exposure or optical
    psf_options = {"psf_nm", "psf_dir", "measured_psf", "psf_model", "psf_na"}
    generator = {k: v for k, v in (("model", args.psf_model), ("na", args.psf_na)) if v is not None} or None
    supplied = {k for k, v in vars(args).items() if v is not None and v is not False}
    if args.verify_movie and supplied != {"verify_movie"}:
        parser.error("--verify-movie accepts only a movie directory")
    if args.motion_id is not None and not args.replay:
        parser.error("--motion-id requires --replay")
    imaging_options = psf_options | {"config", "brightness_mean", "brightness_std", "background_per_pixel_s",
                                     "fov_um", "pixels", "pixel_um", "edge_margin_um"}
    if args.replay:
        if supplied - imaging_options - {"replay", "motion_id", "suggest_out", "out"}:
            parser.error("Replay cannot override motion or run another stage")
        if not args.suggest_out and args.out is None:
            parser.error("--replay requires --suggest-out or a confirmed --out")
    if not (optical or args.inspect_psf or args.replay) and any(vars(args)[k] is not None for k in psf_options):
        parser.error("PSF options require an optical operation")
    if args.out is not None and (args.preview or args.suggest_out or args.suggest_gates or inspection):
        parser.error("--out cannot be combined with a read-only operation")
    if args.generate_motion and args.out is None:
        parser.error("--generate-motion requires --out; preview the name with --suggest-out first")
    if inspection is None and args.frame is not None:
        parser.error("--frame requires an archive inspection")
    if args.particle_id is not None and not (args.inspect_motion or args.inspect_exposure):
        parser.error("--particle-id requires --inspect-motion or --inspect-exposure")
    dependencies = ["numpy", "h5py"]
    if optical or args.inspect_psf or args.replay or args.verify_movie:
        dependencies.append("scipy")
    if optical or args.inspect_psf or args.replay or args.verify_movie:
        dependencies.append("tifffile")
    missing = [name for name in dependencies if find_spec(name) is None]
    if missing:
        parser.error(f"Missing CPU dependencies: {', '.join(missing)}. Install with python -m pip install .")
    try:
        if args.verify_movie:
            from .movie import verify_movie

            print(json.dumps(verify_movie(args.verify_movie), indent=2, allow_nan=False))
            return
        if args.replay:
            options = {key: vars(args)[key] for key in (supplied & imaging_options) - {"psf_model", "psf_na"}}
            result = replay_movie(args.replay, args.out, motion_id=args.motion_id, generator=generator, **options)
            print(result["suggested_out"] if args.suggest_out else json.dumps(result, indent=2, allow_nan=False))
            return
        if args.inspect_psf:
            from .psf import load_psf

            if supplied - psf_options - {"inspect_psf"}:
                parser.error("--inspect-psf takes only PSF options")
            _, info = load_psf(args.psf_nm, args.psf_dir, args.measured_psf, generator=generator)
            print(json.dumps(info, indent=2, allow_nan=False))
            return
        if inspection is not None:
            allowed = {"inspect_motion", "inspect_exposure", "frame", "particle_id"}
            if args.inspect_exposure or optical:
                allowed.update(("config", "brightness_mean", "brightness_std"))
            if optical:
                allowed.update(psf_options, ("inspect_optics", "fov_um", "pixels", "pixel_um", "edge_margin_um"))
            if args.inspect_camera:
                allowed.update(("inspect_camera", "background_per_pixel_s"))
            if supplied - allowed:
                parser.error("Archive inspection cannot override motion settings")
            if optical:
                report = inspect_optics(
                    inspection, args.frame, config=args.config, psf_nm=args.psf_nm, measured_psf=args.measured_psf,
                    psf_dir=args.psf_dir, generator=generator, brightness_mean=args.brightness_mean,
                    brightness_std=args.brightness_std, fov_um=args.fov_um, pixels=args.pixels,
                    pixel_um=args.pixel_um, edge_margin_um=args.edge_margin_um,
                    with_camera=bool(args.inspect_camera), background_per_pixel_s=args.background_per_pixel_s,
                )
            elif args.inspect_exposure:
                report = inspect_exposure(
                    inspection, args.frame, args.particle_id, config=args.config,
                    brightness_mean=args.brightness_mean, brightness_std=args.brightness_std,
                )
            else:
                report = inspect_motion(inspection, args.frame, args.particle_id)
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        experiment = Experiment.load(
            args.config, frame_count=args.frames, exposure_s=args.exposure_ms,
            frame_interval_s=args.frame_interval_ms, seed=args.seed, temperature_c=args.temperature_c,
            medium=args.medium, diameter_nm=args.diameter_nm,
            fixed_concentration_um3=args.concentration_um3, motion_span_um=args.motion_span_um,
            brightness_mean=args.brightness_mean, brightness_std=args.brightness_std,
            background_per_pixel_s=args.background_per_pixel_s,
            fov_um=args.fov_um, pixels=args.pixels, pixel_um=args.pixel_um, edge_margin_um=args.edge_margin_um,
            link_um=args.link_um, gap_um=args.gap_um,
        )
        if args.generate_motion:
            print(json.dumps(experiment.generate_motion(args.out), indent=2))
        elif args.out is not None:
            print(f"Prepared configuration only: {experiment.prepare_batch(args.out)}")
        elif args.suggest_gates:
            print(gate_preview(experiment))
        else:
            print(experiment.suggest_out() if args.suggest_out else preview(experiment))
    except (OSError, ValueError, TypeError, ArithmeticError, IndexError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
