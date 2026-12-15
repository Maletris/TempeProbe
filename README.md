# Simu_v2 · CPU 三维布朗运动与 EMCCD 影片重放

提供物性与批次预览、连接距离预算、稳定随机流、三维运动端点归档、逐光子布朗桥、数值或实测 PSF、EMCCD 读出及影片重放。生成影片无需 Fiji 或旧版 Simu。当前阶段不执行检测、连接或温扫。

## 安装和只读预览

在本目录的 PowerShell 中执行，使用 Python 3.12 的 Tempe 环境：

```powershell
conda run -n Tempe --no-capture-output python -m pip install -e '.[test]'
conda run -n Tempe --no-capture-output python -m simu_v2 --help
conda run -n Tempe --no-capture-output python -m simu_v2 --preview
conda run -n Tempe --no-capture-output python -m simu_v2 --suggest-gates
conda run -n Tempe --no-capture-output python -m simu_v2 --frames 3 --exposure-ms 50 --frame-interval-ms 51.175 --seed 42
```

安装声明锁定 NumPy 1.26.4、h5py 3.14.0、SciPy 1.17.1、tifffile 2026.3.3 和测试依赖 pytest 9.2.0。激活环境后也可直接用 `simu-v2`。不指定操作时默认输出预览 JSON，不创建批次。默认 1,000 帧、10 ms 曝光、10 ms 帧周期、主种子 20261207，总时长 10 s。上例的正常曝光间隙为 1.175 ms，观测时长为 0.15235 s，最后一次曝光结束后不再算额外间隙。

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

每批由操作者确认一次。确认后在同一工作目录中保留参数，将 `--suggest-out` 换成 `--generate-motion --out "已确认的新目录"`。仅传 `--out` 仍只创建目录并写配置，不生成轨迹。已有目标拒绝覆盖，需重新选名；不会自动改名重试。可将快照交给 `--config` 复核。不要将旧项目或其输出作为目标。

## 运动端点与检查

以下为短片示例。先预览目录，确认后再执行生成命令；`$batch` 指确认的全新目录。运动生成按帧输出，不启动相机或 Fiji。

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --frames 5 --seed 42 --suggest-out
# 取得目录确认后：
$batch = Read-Host 'Confirmed new batch directory'
conda run -n Tempe --no-capture-output python -m simu_v2 --frames 5 --seed 42 --generate-motion --out "$batch"
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-motion "$batch/motion.h5"
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-motion "$batch/motion.h5" --frame 0 --particle-id 0
```

`--inspect-motion` 不接受实验参数覆盖。默认逐帧核验全档并报告统计；`--frame` 仅验证所选帧和索引，`verified_frames` 为 1；帧号和 ID 从 0 开始，粒子在该帧无记录时明确报错。即使不指定粒子也可检查单帧。只读回查不代表已经重新成像。

- 每个不同的曝光开始和结束时刻各观察一次，样品坐标原点位于窗口中心。各轴独立增量方差为 2Dδt。曝光等于帧周期时，共享时刻不重复推进。若有间隙，粒子在间隙中继续扩散。
- 不反弹或回绕。离窗的旧 ID 在窗外继续运动，返回时仍用原 ID。对每个面按浓度、面积及步长采样外部新到达者，按跨过的面数去重，再用实际历史步长反向采样，排除以前已在窗口内的路径。首次到达按这些离散时刻定义，不追踪两端均在窗外的短暂穿越。
- 每帧保存至少一个端点位于窗口内的粒子，两端都存。`records` 为帧记录总数，含进入者和离开者，不能用作瞬时粒数。比较 `mean_start_count` 和 `mean_end_count` 与 `expected_particles`。曝光位移统计以开始在窗内的粒子为准，含离开者；`gap_variance_um2` 只统计连续两帧都出现的 ID，可能有选择偏差，仅作诊断。无样本时方差为 `null`。
- `motion.h5` 使用可变行数的 `particle_id`（int64）、`start_xyz` 和 `end_xyz`（N×3，float32，µm）；`offsets` 划定每帧半开行区间，空帧两偏移相同。`times_s` 是每帧的起止秒数（float64）。内部运动始终用 float64，回读提升到 float64 但不恢复量化损失。
- `metadata` 属性记录物理条件、标尺约定、时序、种子与版本；`content_id` 是元数据、时间、偏移及逐帧 SHA-256 摘要的哈希，不依赖相机、亮度或 ROI。打开校验索引，访问帧时校验记录及摘要。使用支持硬链接的本地文件系统（如 NTFS），完整写入并关闭临时档后才发布目标；仅存在 `config.json` 不表示成功。

```python
from pathlib import Path
from simu_v2.archive import MotionArchive

with MotionArchive(Path("motion.h5")) as archive:
    first = archive[0]
    for frame in archive:
        print(frame.index, len(frame.ids))
```

## 曝光均值核查

使用上一节的端点档案，只读计算，不写逐光子数据或影片。建议先用 `--frame` 指定一帧；不指定时逐帧遍历全档，耗时随粒子数和节点数增加。

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-exposure "$batch/motion.h5" --frame 0
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-exposure "$batch/motion.h5" --frame 0 --particle-id 0
```

运动种子、扩散系数和曝光时长使用档案值，不使用帧周期代替曝光时长。亮度默认取同目录的 `config.json`；可用 `--config` 指定相同运动条件的配置。没有配套配置时用内置亮度，`brightness_config` 为 `null`。可以用 `--brightness-mean`、`--brightness-std` 只覆盖亮度。报告给出实际采用的母分布、种子和运动内容标识。

- 每个 ID 从非负截断高斯分布得到固定速率，负值重抽，不重调均值。数量为泊松抽样，时刻为曝光内有序的均匀随机样本，每个粒子在每次曝光内共享一条三维布朗桥。所有窗口记录都参与，包括后续不会进入光学计算的粒子。
- `records` 是粒子和帧的记录数，`node_count` 是内部时刻总数，不是相机收到的光子数。`zero_node_records` 统计无内部节点的记录。`mean_to_midpoint_rms_um` 是曝光均值与两端坐标中点之差的 X、Y、Z 均方根，单位 µm，并非定位误差。空窗口的均值统计为 `null`。
- 单粒子报告含起止位置、曝光平均 XYZ、速率和内部节点数。曝光均值按首尾和全部节点的不等时间间隔做梯形积分，不加积分余项；零节点时返回端点中点。这是时间均值的数值近似，不是发射坐标的算术均值。

```python
from pathlib import Path
from simu_v2.archive import MotionArchive
from simu_v2.exposure import ExposureSampler
from simu_v2.sample import Brightness

with MotionArchive(Path("motion.h5")) as archive:
    sampler = ExposureSampler.from_archive(archive, Brightness())
    for frame in archive:
        result = sampler.means(frame)
        print(result.index, result.zero_nodes, result.mean_xyz_um.shape)
```

`means(frame, consume=...)` 可将用于计算均值的同一批事件逐粒子交给后续成像。回调中的 `times_s` 相对本次曝光起点，`xyz_um` 是样品坐标；不含额外的起止节点。回调应即时消费，不跨帧保留事件数组。正式影片与均值联合归档属于工单 08。

## 光学核查

读取外部 SMeagol 原表，不需要 MATLAB。默认取本机 `D:/Inbox/SMeagol_mat-master/SMeagol_mat-master` 的 `components/PSFdata`。也可设置 `SMEAGOL_ROOT` 指定项目根目录，或用优先级更高的 `--psf-dir` 直接指定存放 MAT 表的目录。原表不随仓库分发；缺表时光学命令报错，两个原表集成测试按缺失情况标记跳过。

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-optics "$batch/motion.h5" --frame 0
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-optics "$batch/motion.h5" --frame 0 --psf-nm 680
```

不指定帧号时逐帧核查全档。默认读取同目录配置；可用 `--config` 更换兼容配置，或只覆盖亮度、视野、标尺和分析余量。无配套配置时，时序、D、种子和运动窗口仍来自运动档，亮度和相机使用内置默认值。覆盖不足会在计算前报错。默认居中视野为 50 µm，标尺为 50/417 µm/px。

| 数值表 | 支撑半径 | 默认候选边长 | 有效 Z |
|---|---:|---:|---:|
| `numericalPSF_GibsonLanni_584nm_NA14.mat`（默认） | 5.12 µm | 60.24 µm | ±6.35 µm |
| `numericalPSF_GibsonLanni_680nm_NA149.mat` | 2.495 µm | 54.99 µm | ±6.35 µm |

原表没有长度单位字段，按 SMeagol 格式将 `z` 和 `R_uz` 从 nm 转换为 µm。`PfiniteR` 是 Z 相关的有限支撑保留率；`u` 是条件逆径向表的概率轴。保留率沿 Z 线性插值，半径沿概率和 Z 双线性插值，不做样条外推。两份原始文件在焦面附近分别有 52、3 处局部半径回落，按 SHA-256 识别并原样保留，报告 `radial_reversals`；其他非单调表拒绝使用。

每个粒子只根据完整起点或完整终点判一次资格。候选 XY 左闭右开，Z 包含首末层。运动窗口的正 Z 边界本身不归档，必须严格高于 PSF 末层，因此两张原表要求居中运动窗口厚度大于 12.70 µm。逐帧 `budgets` 满足：

`nodes = ineligible_nodes + outside_z + rejected_radius + retained`

依次为全窗口内部节点、无资格粒子的节点、合格粒子的表外 Z 事件、未通过有限半径保留率的事件、连续光学落点。`retained` **尚未裁到相机视野**，不是入框光子数、光电子数或 ADU。分析 ROI 不参与光学筛选。CLI 只输出汇总，不保存逐光子记录。要检查连续落点，可在 Python 中逐粒子消费：

```python
from pathlib import Path
from simu_v2.archive import MotionArchive
from simu_v2.controller import Experiment
from simu_v2.exposure import ExposureSampler
from simu_v2.optics import Optics
from simu_v2.psf import load_numerical

exp = Experiment.load(Path("config.json"))
with MotionArchive(Path("motion.h5")) as archive:
    archive.check_compatible(exp.scene, exp.sample)
    optics = Optics.from_scene(exp.scene, load_numerical(584))
    optics.region.check_coverage(archive.metadata["motion_span_um"])
    sampler = ExposureSampler.from_archive(archive, exp.brightness)
    means, budget = optics.expose(archive[0], sampler, consume=lambda pid, xy: print(pid, xy[:2]))
    print(budget)
```

## 实测 PSF 标定

使用 `tifffile==2026.3.3` 读取单通道灰度 ZYX TIFF，配套 UTF-8 JSON 如下。`stack` 相对于 JSON 所在目录；XY 使用像素中心坐标，允许亚像素，Z 焦点必须是整数层。`index_base` 为 0 或 1，同时用于 XYZ；`z_order` 为 `ascending` 或 `descending`，表示文件层序相对物理 Z 的方向。标尺显式给出，单位 µm。若 ImageJ、OME 或 TIFF 分辨率标签已有物理标尺，逐轴换算后与 JSON 核对；不一致、单位无法识别或字段重复时拒绝使用。

```json
{
  "stack": "bead.tif", "dxy_um": 0.044, "dz_um": 0.05,
  "center_xy": [51, 51], "focus_index": 31, "index_base": 1,
  "z_order": "ascending", "background_adu": 100
}
```

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-psf --measured-psf bead.json
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-optics "$batch/motion.h5" --frame 0 --measured-psf bead.json
```

扣除指定常数背景（默认 0），负值置零。以中心至最近外围像素中心的距离为完整支撑半径，按半径累加像素能量，不再乘环周长。逆 CDF 在 4097 个等距概率上取样，沿概率和深度线性插值；保留径向形状，忽略角向不对称。报告按物理 Z 升序列出截取损失、圈内能量、半径分位及保留率。可选 `retention` 为按**原文件顺序**给出的每层绝对保留概率；省略时明确假设为 1，不用 ADU 总和或截取比例替代。表外一律拒绝。

## EMCCD 读出

```powershell
conda run -n Tempe --no-capture-output python -m simu_v2 --inspect-camera "$batch/motion.h5" --frame 0
```

与 `--inspect-optics` 使用同一套 PSF 选项，另可指定 `--background-per-pixel-s`。以下为实验 JSON 的 `camera` 配置节默认值：

```json
{
  "camera": {
    "qe": 0.9, "background_qe": 0.9, "background_per_pixel_s": 500,
    "dark_e_per_pixel_s": 0.00025, "cic_e_per_pixel_frame": 0.005,
    "em_gain": 100, "read_noise_e": 50, "output_e_per_adu": 5, "bias_adu": 500
  }
}
```

列 X、行 Y，首像素中心为 `(-视野边长 + 像素尺寸)/2`，半像素分界处归入右侧或下一行。`retained = in_frame + outside_xy`。入框粒子光子只经一次二项 QE；背景光子速率乘曝光秒数和背景 QE 后做泊松采样。暗电流按秒、CIC 按帧独立产生输入电子。正输入按电子数作 Gamma 形状、EM 增益作尺度；增益 1 直通，零输入不倍增。叠加输出端高斯读噪，除转换系数并加偏置，再就近舍入（半值取偶）及 uint16 饱和。报告的均值和标准差在量化前计算。

默认参数为模拟假设，非实机标定。理想计数对照将 QE、增益及输出电子/ADU 设为 1，背景、暗电流、CIC、读噪、偏置设为 0。Python 的 `imaging.capture` 同时返回全窗口均值、像素光子数、电子及 ADU 结果。每过程按帧从 `pixel=0` 的 PCG64 序列取原始行主序像素对应的一个均匀分位；分块读出需传原图 `first_pixel`。

## 生成与重放影片

首部影片和后续重放都从只读 `motion.h5` 开始。先用同一套参数预览新目录，确认后才传 `--out`。以下 `$batch` 是已经完成运动生成的目录；`--motion-id` 可选，使用运动生成或检查报告中的 `content_id` 锁定指定运动档。

```powershell
$params = @("--replay", "$batch/motion.h5", "--psf-nm", "584", "--background-per-pixel-s", "500")
conda run -n Tempe --no-capture-output python -m simu_v2 @params --suggest-out
# 确认目录后：
$movie = Read-Host 'Confirmed new movie directory'
conda run -n Tempe --no-capture-output python -m simu_v2 @params --out "$movie"
conda run -n Tempe --no-capture-output python -m simu_v2 --verify-movie "$movie"
```

`--config` 可传与运动兼容的完整实验配置，或既有影片的 `config.json`。后一种用法核对影片配置摘要、运动身份与原 PSF 内容；显式指定新 `--psf-nm` 或 `--measured-psf` 可换表，此时不能单独用 `--psf-dir` 换目录。亮度、背景、相机视野和像素数可按命令行覆盖。修改其他相机参数时，将影片 JSON 内的 `config` 对象作为新实验配置输入，不要修改已发布的 JSON。无配套配置时使用运动档的物理和时序条件，成像用默认参数。换时序、温度、介质、粒径、浓度、运动窗口或运动种子需要重新生成运动。

```powershell
$again = @("--replay", "$batch/motion.h5", "--config", "$movie/config.json", "--measured-psf", "bead.json")
conda run -n Tempe --no-capture-output python -m simu_v2 @again --suggest-out
```

每次在独立目录生成以下三个文件。读取和计算按帧推进，端点从 float32 提升为 float64，曝光均值与图像来自同一次桥采样。完整写入后发布，已有目录拒绝覆盖；中断时原档和已完成影片不受影响，用新目录重新执行本阶段。

- `movie.tif`：ImageJ 时间栈，原始 uint16 ADU、XY 标尺、帧周期和曝光秒数；经典 TIFF 预留元数据空间，像素数据达到 3.9 GB 时拒绝写入。
- `exposure.h5`：`offsets` 为逐帧半开索引，`particle_id` 为 int64，`mean_xyz_um` 为全窗口 N×3 float32；属性绑定 `motion_id` 与 `movie_id`，不保存逐光子位置、光学质心或入框标记。
- `config.json`：生效参数、运动路径及身份、PSF 来源与哈希、算法、软件环境、随机流、逐帧预算、写入耗时、进程峰值常驻内存（含此前进程用量）和校验摘要。分析余量和追踪参数只纳入清单校验，不参与原图的 `movie_id`，调整 ROI 不改变 TIFF 字节。`--verify-movie` 需要原运动档，校验配置、两份文件、TIFF 时空标尺、运动身份和逐帧 ID。Python 的 `verify_movie(folder, motion=...)` 可指定迁移后的同一运动档。

## 随机流与验证

`config.random_streams` 给出算法、规则版本及 17 种过程的固定编号与索引次序；快照中的规则与当前版本不一致会拒绝载入。主种子位于 `config.scene.seed`。默认使用 PCG64 和 SeedSequence，派生键依次为版本、过程编号、各无符号 64 位索引的低 32 位和高 32 位。只存规则，不存随机数数组。

```python
from simu_v2.streams import RandomStreams, Stream

streams = RandomStreams(20261207)
rng = streams.generator(Stream.BRIDGE, frame=7, particle_id=3)
increments = rng.standard_normal((12, 3))
```

同一键每次请求都从序列起点开始，连续取样要复用返回的生成器。帧号从 0 开始；端点编号按去重后的时间顺序，面编号依次对应 X、Y、Z 的负面和正面；粒子 ID 不使用筛选后的行号，事件编号取筛选前的发射顺序，像素编号取原画面行主序。不要把线程号、批号或重放编号混入索引。这里验证的是随机流隔离，不承诺跨版本或跨硬件逐位一致。

光学的保留、半径、方位角分别从对应过程的帧号、粒子 ID 和 `event=0` 键出发，按原始事件序号偏移 PCG64，每事件每过程一个 64 位字。`propagate(..., first_event=...)` 分块时传入块首的原始事件序号，不按筛选后顺序重新编号。

```powershell
conda run -n Tempe --no-capture-output python -m pytest -q
ruff check simu_v2 tests
mypy --strict --python-executable D:/App/anaconda3/envs/Tempe/python.exe simu_v2
```

命令行回归在临时目录运行，检查只读行为、覆盖优先级、非法参数、输出冲突和快照回读。随机流回归比较同一稳定 ID 在重排、分块、剔除无关粒子和其他过程取样前后的结果。后两条静态检查使用本机已有的 Ruff、mypy；其他机器需调整解释器路径。

`tests/test_movie.py` 使用隔离短片，含本机 Fiji 的 Java/Jython 真实读取测试。可用 `FIJI_ROOT` 指定含捆绑 Java 的 Fiji.app（Windows），缺少该环境会标记跳过，不作为真实 Fiji 验收通过。
