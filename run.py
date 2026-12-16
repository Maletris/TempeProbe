"""Run in VS Code with the Tempe interpreter, or use python run.py."""

from argparse import ArgumentParser
from pathlib import Path

from simu_v2.runner import RunPlan


CONFIG = "configs/default.json"
ROOT = Path(__file__).resolve().parent
MODES = {"simulate": "新建运动和影片", "motion": "只生成运动轨迹",
         "replay": "复用轨迹生成新影片", "preview": "只预览，不写文件"}
MEDIA = {"water": "纯水", "cyclohexane": "环己烷"}


def main() -> None:
    parser = ArgumentParser(description="Run a configured experiment without choosing output paths.")
    parser.add_argument("--config", type=Path, default=Path(CONFIG))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--suggest-out", action="store_true")
    action.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    try:
        config = (ROOT / args.config).resolve()
        plan = RunPlan.load(config, ROOT / "runs")
        if args.suggest_out:
            print(plan.destination)
            return
        exp = plan.experiment
        s = exp.scene
        print(f"配置：{config}\n模式：{MODES[plan.mode]}（{plan.mode}）")
        if plan.mode == "replay":
            print("运动参数以所选档案为准，忽略模板中的物性、时序和种子。")
        print(f"运动档：{plan.motion}")
        print(f"样品：{MEDIA[s.medium]}  {s.temperature_c:g} °C  {s.diameter_nm:g} nm  "
              f"{s.fixed_concentration_um3:g} 个/µm³  预计 {exp.sample.expected_particles:g} 粒")
        print(f"采集：{s.frame_count} 帧  曝光 {s.exposure_s * 1000:g} ms  "
              f"周期 {s.frame_interval_s * 1000:g} ms")
        if plan.movie:
            print(f"相机视野：{s.fov_um:g} × {s.fov_um:g} µm  {s.pixels} × {s.pixels} px  "
                  f"{s.pixel_size_um * 1000:.2f} nm/px")
            psf = plan.psf_info
            if psf["kind"] == "psfgenerator":
                print(f"PSFGenerator：{psf['model']}  {psf['wavelength_nm']:g} nm  NA {psf['na']:g}")
            else:
                print(f"实测 PSF：{psf['source']}")
            print(f"PSF 范围：Z [{psf['z_min_um']:g}, {psf['z_max_um']:g}] µm  半径 {psf['support_um']:g} µm")
            print(f"成像：亮度 {exp.brightness.mean:g} ± {exp.brightness.std:g} 光子/秒  "
                  f"背景 {exp.camera.background_per_pixel_s:g} 光子/像素/秒  EM 增益 {exp.camera.em_gain:g}")
            print(f"影片：{plan.movie / 'movie.tif'}")
        if args.preview or plan.mode == "preview":
            return
        if input("按回车确认运行，输入其他内容取消：").strip():
            print("已取消。")
            return
        print(f"正在生成：{plan.destination}", flush=True)
        plan.execute()
        print(f"完成：{plan.movie / 'movie.tif' if plan.movie else plan.motion}")
    except (EOFError, KeyboardInterrupt):
        parser.exit(1, "\n操作已中止。\n")
    except (OSError, ValueError, TypeError, ArithmeticError, IndexError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
