# Simu_v2 · CPU 实验准备

提供独立安装、物性与批次预览、连接距离预算、配置确认和按稳定索引派生的随机流。无需 Fiji 或旧版 Simu。此版本不生成运动轨迹或影片，不执行检测、连接或温扫。

## 安装和只读预览

在本目录的 PowerShell 中执行，使用 Python 3.12 的 Tempe 环境：

```powershell
conda run -n Tempe --no-capture-output python -m pip install -e '.[test]'
conda run -n Tempe --no-capture-output python -m simu_v2 --help
conda run -n Tempe --no-capture-output python -m simu_v2 --preview
conda run -n Tempe --no-capture-output python -m simu_v2 --suggest-gates
conda run -n Tempe --no-capture-output python -m simu_v2 --frames 3 --exposure-ms 50 --frame-interval-ms 51.175 --seed 42
```

安装声明锁定 NumPy 1.26.4、h5py 3.14.0 和测试依赖 pytest 9.2.0。激活环境后也可直接用 `simu-v2`。不指定操作时默认输出预览 JSON，不创建批次。默认 1,000 帧、10 ms 曝光、10 ms 帧周期、主种子 20261207，总时长 10 s。上例的正常曝光间隙为 1.175 ms，观测时长为 0.15235 s，最后一次曝光结束后不再算额外间隙。

预览中的 `config` 是可重新载入的配置，`timing`、`geometry`、`sample` 和 `tracking_gate_budget` 是计算结果，`suggested_out` 为相对当前工作目录的路径。`--config` 可指定 UTF-8 JSON，优先级为命令行覆盖项 > 文件 > 内置默认值。例如：

```json
{
  "scene": {
    "temperature_c": 25,
    "medium": "water",
    "diameter_nm": 200,
    "motion_span_um": [100, 100, 40],
    "fixed_concentration_um3": 0.025,
    "fov_um": 50,
    "pixels": 417,
    "frame_count": 3,
    "exposure_s": 0.05,
    "frame_interval_s": 0.051175,
    "seed": 42
  },
  "particle_intensity": {"distribution": "gaussian", "mean": 100000, "std": 1000},
  "tracking": {"radius_um": 0.24, "threshold": 500, "edge_margin_um": 0.5,
               "link_um": null, "gap_um": null}
}
```

文件时长用秒，命令行用毫秒。曝光必须为正且不超过帧周期。帧数为正整数，种子为非负整数。不接受重复或未知字段，也不接受密度试片、目标面密度、目标 SNR 或旧项目的完整成像配置。

## 样品、标尺与门限

- `--medium water` 使用 IAPWS SR6-08 式 7（0.1 MPa，−20 至 110 °C 的液态水关联式，含亚稳区）；`cyclohexane` 使用 DOI 10.1007/s10765-024-03453-w 式 1，本项目限 7 至 75 °C。温度输入为 °C，预览给出 K、动力黏度 Pa·s、适用温区与来源。此处是黏度计算范围，不是实机测温标定范围。
- `--diameter-nm` 为水动力直径。按 Stokes–Einstein 计算 D。25 °C 的水、200 nm 对应约 0.000890 Pa·s 和 2.454 µm²/s。`--brightness-mean` 与 `--brightness-std` 是排除负值前的高斯参数，单位光子/粒/秒；均值非负、标准差为正，不改变 D。
- `--motion-span-um X Y Z` 指三个完整边长。三维数浓度 `--concentration-um3` 乘体积得到预计粒数，不是每帧固定粒数或检出点数。默认预计 10,000 粒，零浓度用于空场。
- 相机居中，`--fov-um` 除以 `--pixels` 得到标尺；可用 `--pixel-um` 校验，默认 50/417 µm/px 不能用四舍五入的 0.12 代替。`--edge-margin-um` 为每侧内缩量，默认 0.5 µm，分析边长 49 µm。视野和分析范围不改变运动窗口。
- `--suggest-gates` 只打印预算。帧步 m=1、2 分别用于相邻连接和跨过一个未检出帧。均匀曝光下，预算为 √[−ln(1−p) × (4D(mΔ−T/3)+2σ²)]，Δ 为帧周期，T 为曝光时长，p=0.99，假定二维定位 RMSE σ=0.029 µm。这是位移覆盖预算，**不是已验证的连接正确率**。
- `--link-um`、`--gap-um` 可独立覆盖，不改变 LoG 半径和阈值。`automatic_um` 仍列出原建议，`source` 标注来源。快照用 `null` 保留自动选择，修改条件后重新计算。实际变温运行前须按项目门限规则逐温度验证。

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --preview --medium cyclohexane --concentration-um3 0.01
conda run -n Tempe --no-capture-output python -m simu_v2 --suggest-gates --link-um 0.7
```

## 批次确认

先对最终配置运行 `--suggest-out`，只打印建议目录。建议名由本地日期、温度、介质、曝光毫秒、粒径组成；遇到已占用名称时依次尝试 `_02`、`_03`。示例：

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --suggest-out --seed 42
```

每批由操作者确认一次。确认后在同一工作目录中保留参数，将 `--suggest-out` 换成 `--out "已确认的新目录"`。当前只创建该目录并写入 `config.json`，不代表影片已完成。目录被占用时拒绝覆盖，需重新选名；不会自动改名重试。之后可将快照交给 `--config` 复核。不要将旧项目或其输出作为目标。

## 随机流与验证

`config.random_streams` 给出算法、规则版本及 17 种过程的固定编号与索引次序；快照中的规则与当前版本不一致会拒绝载入。主种子位于 `config.scene.seed`。默认使用 PCG64 和 SeedSequence，派生键依次为版本、过程编号、各无符号 64 位索引的低 32 位和高 32 位。只存规则，不存随机数数组。

```python
from simu_v2.streams import RandomStreams, Stream

streams = RandomStreams(20261207)
rng = streams.generator(Stream.BRIDGE, frame=7, particle_id=3)
increments = rng.standard_normal((12, 3))
```

同一键每次请求都从序列起点开始，连续取样要复用返回的生成器。帧号从 0 开始；端点编号按去重后的时间顺序，面编号依次对应 X、Y、Z 的负面和正面；粒子 ID 不使用筛选后的行号，事件编号取筛选前的发射顺序，像素编号取原画面行主序。不要把线程号、批号或重放编号混入索引。这里验证的是随机流隔离，不承诺跨版本或跨硬件逐位一致。

```powershell
conda run -n Tempe --no-capture-output python -m pytest -q
ruff check simu_v2 tests
mypy --strict --python-executable D:/App/anaconda3/envs/Tempe/python.exe simu_v2
```

命令行回归在临时目录运行，检查只读行为、覆盖优先级、非法参数、输出冲突和快照回读。随机流回归比较同一稳定 ID 在重排、分块、剔除无关粒子和其他过程取样前后的结果。后两条静态检查使用本机已有的 Ruff、mypy；其他机器需调整解释器路径。
