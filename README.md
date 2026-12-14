# Simu_v2 · CPU 实验准备

工单 01 提供独立安装、参数和批次目录预览、配置确认，以及按稳定索引派生随机流。无需 Fiji 或旧版 Simu。此版本不生成轨迹或影片，不计算黏度、理论 D 或连接门限。

## 安装和只读预览

在本目录的 PowerShell 中执行，使用 Python 3.12 的 Tempe 环境：

```powershell
conda run -n Tempe --no-capture-output python -m pip install -e '.[test]'
conda run -n Tempe --no-capture-output python -m simu_v2 --help
conda run -n Tempe --no-capture-output python -m simu_v2 --preview
conda run -n Tempe --no-capture-output python -m simu_v2 --frames 3 --exposure-ms 50 --frame-interval-ms 51.175 --seed 42
```

安装声明锁定 NumPy 1.26.4、h5py 3.14.0 和测试依赖 pytest 9.2.0。激活环境后也可直接用 `simu-v2`。不指定操作时默认输出预览 JSON，不创建批次。默认 1,000 帧、10 ms 曝光、10 ms 帧周期、主种子 20261207，总时长 10 s。上例的正常曝光间隙为 1.175 ms，观测时长为 0.15235 s，最后一次曝光结束后不再算额外间隙。

预览中的 `config` 是可重新载入的配置；`timing` 为计算结果，`suggested_out` 为相对当前工作目录的路径。`--config` 可指定 UTF-8 JSON，优先级为命令行覆盖项 > 文件 > 内置默认值。例如：

```json
{
  "scene": {
    "temperature_c": 25,
    "medium": "water",
    "diameter_nm": 200,
    "frame_count": 3,
    "exposure_s": 0.05,
    "frame_interval_s": 0.051175,
    "seed": 42
  }
}
```

文件时长用秒，命令行用毫秒。曝光必须为正且不超过帧周期。帧数为正整数，种子为非负整数。温度、介质标识和粒径用于命名，介质支持 `water` 或 `cyclohexane`。不接受重复或未知字段。本阶段不直接读取旧项目的完整相机和成像配置。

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
