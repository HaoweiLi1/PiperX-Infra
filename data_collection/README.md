# Recording and export

## 作用

录制器从三路相机缓存和伺服遥测写入 LeRobot 回合。导出器按回合划分训练集和测试集。
离线仿真可以按逻辑步写入同一数据格式。首次连接设备见[硬件配置](../docs/Hardware.md)。

| 路径 | 内容 |
| --- | --- |
| `recorder.py` | 录制器：每帧取三路最新画面和同拍指令与反馈，保留帧间每拍遥测 |
| `src/robot/telemetry.py` | 从 `piperx-infra-servo` 逐批取回反馈和指令 |
| `client.py` | 录制服务的客户端：采集程序和站点页用它开始、保存、查状态 |
| `export.py` | 把录制导出成训练集：降到训练帧率，按回合分 train 和 test |
| `scripts/data_collection/collect.py` | 采集程序：主臂或 quest3 控制机械臂（真机或模拟臂），任务标记开始和保存一个回合。加一种输入：写一个 `Policy` 和一个会话类 |
| `scripts/data_collection/recorder.py` | 录制服务：本机端口上的开始、保存、状态 |
| `scripts/data_collection/export.py` | 导出的命令行入口 |

遥操作的输入设备在 `src/teleop/`（[说明](../src/README.md)）。

## 录制格式

每个数据集在 `datasets/original/<name>/` 下独立保存（LeRobot v3.0）。在页面的 Dataset name 输入新名称或选已有名称，
也可在 `scripts.data_collection.collect` 传 `--dataset Session01`。不指定时，真机使用 `real`，模拟臂使用 `simulated`。
名称是单个目录名。同名追加回合，真机和模拟臂分开。Episode task 或 `--task` 是当前回合的指令文本，与数据集名无关。

```text
datasets/original/real/
├── meta/info.json                                     帧率 30、机器人类型 piper_x、字段表
├── meta/stats.json                                    每个字段的统计
├── meta/tasks.parquet                                 指令文字和它的 task_index
├── meta/episodes/chunk-000/file-000.parquet           每个回合一行：帧数、指令、在数据和视频文件里的位置
├── data/chunk-000/file-000.parquet                    每帧一行：状态、指令和索引
├── depth/episode-000000.arrow                         按帧索引的无损深度，默认三路
├── sensors/episode-000000.arrow                       机械臂与相机记录，含该回合使用的标定
└── videos/observation.images.<视角>/chunk-000/file-000.mp4    每路视角一个视频，回合首尾相接
```

每帧的字段：

| 字段 | 类型 | 内容 |
| --- | --- | --- |
| `observation.images.fixed` | 视频，400×640×3，RGB | 固定相机 `fixed_gemini335l`，1280×800 等比缩到 640 宽 |
| `observation.images.alternate` | 视频，400×640×3，RGB | 第二台固定相机 `alternate_gemini335l`，同上 |
| `observation.images.wrist` | 视频，480×640×3，RGB | 腕部相机 `dabai`，原始大小，已按 `rotation_deg` 转正 |
| `observation.state` | float32，7 个 | 实测的六个关节角（弧度，`joint1` 到 `joint6`）和实测夹爪开度（米，`gripper`） |
| `action` | float32，7 个 | 同一拍 servo 发给机械臂的六个关节角和夹爪开度，单位和名字同上。它是限速之后真正发出的指令，不是遥操设备给的目标 |
| `task` | 文本 | 这个回合开始时给的指令文字，也就是它的标注 |
| `timestamp` | float32 | 帧号除以数据集的 fps，单位秒；不是采集时刻 |
| `frame_index`、`episode_index`、`index`、`task_index` | int64 | LeRobot 自己加的索引 |

- 视角和相机的对应、帧率、画面宽度都在 `config/recording.yaml`；字段的定义只有一处，`src/utils/dataset.py`。
- 视频是 AV1（yuv420p，CRF 30，每 2 帧一个关键帧），没有音轨。
- 一帧里的东西是这一帧时刻各自最新的：画面最多早 0.1 秒，机械臂记录最多早 0.05 秒（`max_age_s`）。
- 30 Hz 是取样的频率，不保证每秒有 30 幅不同的画面。相机和录制器各走各的时钟，标称同为 30 Hz 也会重复或跳过画面，
  相机更慢时重复更多（腕部相机 11 月时每秒只有 13 到 15 幅）。启用深度的视角可由流 ID 和序号识别重复帧。
- LeRobot 保留七维状态、七维下发指令和 RGB。工位录制另存传感器记录和配置的深度，不录音。
- 导出保持 LeRobot 格式，默认 10 Hz，另有一份 `manifest.json`。用清单中的源回合号和降采样步长定位原始记录。

### 传感器记录

工位录制的 `sensors/episode-<六位回合号>.arrow` 以回合内的 `frame_index` 索引，每个 Arrow IPC batch 对应一帧。
`read_sensors(root, episode, frame)` 只读这一帧和该回合的标定快照，不解码视频和深度图。测量缺失时保留空值。
旧回合和 `write_simulation` 离线生成的回合可以没有此文件。

- `arm` 保留该次采样读到的整条 servo 遥测，包括关节角（rad）、速度（rad/s）、力矩（N·m）、夹爪开度（m）、
  力（N）、使能、跟踪误差和故障。`arm.command.joint_velocities_rad_s` 保留下发侧的关节速度（rad/s）。
  `arm.command` 区分同拍下发的关节和夹爪指令与策略目标，保留来源、保持原因和控制器标志。
  反馈接收、指令和采样的主机单调时间单位均为秒。
- `iter_servo(root, episode)` 按 `sequence` 依次读取整段遥测，包括两帧间的所有控制周期。起点是首帧对应的控制周期，
  停止录制时保持控制进程运行。录制器读到首条晚于停止请求的指令，以免漏掉正在发布的最后一拍。只保存指令时间不晚于停止请求的记录。
  实际时刻见 `command.monotonic_s`，
  `servo_rate_hz` 是设置频率（默认 200 Hz）。不要按 200/30 推算对应关系，用每帧的 `arm.sequence` 关联。
  同一拍若对应多帧，迭代时只出现一次。录制器按序号读取最近一秒的窗口，缺拍按采集失败处理，不插值。
  Arrow 的 `sample` 列保存画面对应的状态，`intervening` 列保存该帧之后至下一帧之前或停止时的其余遥测。
  只有含这两列的录制支持完整逐拍读取。
- `cameras[view]` 记录实际设备信息（含本地序列号）、配置的设备和视角映射、流 ID、序号、帧时刻、色彩设置及光学参数。
  `native_intrinsics` 和 `native_distortion` 对应物理相机，`intrinsics` 和 `distortion` 对应转正后原分辨率图像。
  `recorded_intrinsics` 按像素中心缩放到录制视频尺寸，畸变系数沿用转正后的值。
  `registered_depth` 保存 SDK 深度对齐后、图像转正前的深度内参、深度和 RGB 畸变系数、深度到 RGB 的旋转及平移（mm）。
  已保存的深度图已配准，不要再次应用深度到 RGB 的变换。基座或腕部外参的平移单位是 m。
- 回合开始时从 `camera.yaml` 重新读取 `calibration`，保留应用时的结果与检验误差。其中
  `extrinsics.T_reference_camera` 将物理相机光学坐标变换到固定相机的 `base_link` 或腕部的 `link6`（米）。
  `T_reference_upright` 用于转正后的图像，未标定时为空。`pose_calibration.applied_offsets_rad` 和
  `tcp_offset` 保留录制工位的编码器到模型映射与 TCP 位姿（米、弧度），不改变编码器读数。
- 传感器记录只在本地原始数据集中保存。分享原始数据前注意其中的硬件标识。关闭深度时仍保留传感器记录。

### 可选深度

`config/recording.yaml` 的 `depth_views` 默认为 `[fixed, alternate, wrist]`。仅录 RGB 时设为 `[]`，
在工位空闲时重启相机和录制服务。
只为选中的相机开启深度。Gemini 使用 SDK 的设备时钟同步，DaBai 在彩色帧到达时取最新可用深度帧，不等下一帧。两者的主机时间戳分别保留，运动时要考虑帧间时差。相机之间没有硬件同步。
每台相机将配对的 RGB 和深度放在同一个缓存槽里。录制时二者共用 `max_age_s.picture`，缺深度或超时的回合沿用原有失效规则。
只看 RGB 的读者（包括模型）跳过深度数组。
录制器用一个独立线程按顺序压缩和写入深度。采完下一帧才等待上一帧写完，结束时等最后一次写完再保存回合。
深度和传感器的 Arrow 写入均关闭内部并行压缩。深度写入期间可以采样下一帧，采样时间戳和设备序号保持不变。
下一次提交深度前，录制线程必须等上一帧写完。单次写入过慢也可能使录制进度落后超过一个画面周期，
此时当前回合会被整体丢弃。参见[同机并发测试](../docs/MEASUREMENTS.md#concurrent-recording-and-inference)。

- 从 SDK 取对齐到彩色像素的 uint16 深度原码，和 RGB 一起转正。固定视角保留 1280×800，腕部保留 640×480。
  固定视角的深度对应缩放前的彩色图。原码 0 表示无效，每帧的 `scale_mm` 为每个码值对应的毫米数。
- 每个回合的 `depth/episode-<六位回合号>.arrow` 与 LeRobot 行按回合内的 `frame_index` 对应。
  一个 Arrow IPC batch 是一帧，按视角分列。每行保留首值，后续像素减去左邻值，全行加 128 后按 uint16 回绕。
  将低、高字节分开，用 Zstandard 级别 1 无损压缩。读单帧只需该帧，`read_depth` 也可读未做行内差分的存档。
  `metadata` 中有相机名、流 ID 与序号、配对时钟、两帧的设备和主机时间戳（µs）、主机单调时间（s）、
  转正后的内参（像素）和畸变系数。录制时写临时文件，LeRobot 保存并关闭后才改名。中断可能留下 `.tmp`。
- 深度只随原始回合保存。策略观测和导出数据沿用 RGB 字段。可按导出清单的源回合号和降采样步长定位原图。

```python
from src.utils.dataset import depth_views, iter_servo, read_depth, read_sensors, sensor_path
from src.utils.paths import ORIGINAL_DIR

root = ORIGINAL_DIR / "real"
if sensor_path(root, 0).is_file():
    sample = read_sensors(root, episode=0, frame=0)
    print(sample["arm"]["joint_efforts_nm"], sample["cameras"]["fixed"]["recorded_intrinsics"])
    if "servo_rate_hz" in sample:
        for tick in iter_servo(root, episode=0):
            print(tick["sequence"], tick["command"]["monotonic_s"], tick["joint_velocities_rad_s"])
if "fixed" in depth_views(root, episode=0):
    raw, meta = read_depth(root, episode=0, frame=0, view="fixed")["fixed"]
    depth_m = raw.astype("float32") * (meta["scale_mm"] / 1000)
```

## 仿真数据接入

**保存一次仿真**。用 `write_simulation(episodes, fps)` 把各回合写进新的 `datasets/original/simulated/`。
每个回合是按时间顺序产生帧的可迭代对象，每一步一个样本，不要求仿真按墙钟时间运行。已有同名目录时停止，
不会覆盖。下面的 `steps` 由仿真提供，每步包含当前三路 RGB、实测关节、实测总开度、七维绝对动作（下发的指令或策略请求，见下面的动作来源）。
一个回合的状态或动作含 NaN、无穷大，或指令文字中途变了，就报错且不保存这个回合；之前的回合保留。

```python
import numpy as np
from data_collection.recorder import write_simulation
from src.utils.dataset import observation

def frames(steps, task):
    for images, joints_rad, opening_m, command in steps:
        obs = observation(images, joints_rad, opening_m)
        yield dict(obs, task=task, action=np.asarray(command, np.float32))

# images is keyed by fixed, alternate and wrist, with uint8 HWC arrays at the recorded sizes.
write_simulation([frames(steps, task)], fps=20)
```

**接入现成的仿真录制**。直接读源 LeRobot 目录，数据盘只保存导出结果。把 `--action-source` 设为录制实际保存的量。
它必须给出，没有默认值，录制本身不带这项信息。两者都使用绝对关节角和夹爪总开度。

- `servo_command`：经过控制器限速、在这一行状态的同一时刻下发的指令。工位录制就是这样，状态和指令取自 servo 的同一拍。
  外部录制只有同样配对才能用它：存的若是这一步结束时或下一步的指令，先在源端对齐。策略服务据此安排动作的时刻
  （[说明](../bench/README.md#接口)），配错会让动作整体偏早或偏晚。最后一帧只有当时已下发的指令，请求里还没走完的部分不在数据里。
- `policy_target`：策略的请求，例如仿真在推进前保存的目标。它不说明目标应在什么时刻到达：可能指当下，也可能指这一步结束，
  所以服务不为它调整时刻。

导出只记录声明并保持原值，不检查配对，不从数据推断时刻，也不能从请求反推出实际施加的指令。
关节增量、TCP 增量和归一化夹爪值应在源端转换。核对编码器零位、动作与观测的时序以及视角，文件形状无法证明这些一致。

```bash
python -m scripts.data_collection.export datasets/original/simulated datasets/refined/sim_run --action-source servo_command
python -m scripts.data_collection.export "$SIM_DATASET" datasets/refined/targets --action-source policy_target
```

## 接口

**录制**

- 录制服务只监听本机（5007）：`GET /status`，`POST /start {"label":"Reach","dataset":"Session01"}`，`POST /stop`。
- 输出见上面“录制格式”。机器人类型真机是 `piper_x`，模拟臂是 `piper_x_simulated`；已有数据集的帧率、视角或机器人类型
  对不上就拒绝写。
- 开始时三路画面和机械臂反馈都必须是新鲜的，否则拒绝开始。
- 录制中画面或反馈过期，servo 记录换成了另一个控制进程的（一个回合只认开始时的那个 `stream_id`），某一帧太晚，
  或者录制线程出了任何错，这个回合作废，不写入，原因在状态里。
- “太晚”在每次 `add_frame` 返回时判断：这时若已超过下一帧该开始的时刻一个帧周期以上（30 Hz 是 33 毫秒），就作废。
  没超过的停顿不报告，回合照常保存，`timestamp` 仍按帧号算。
- `Recorder` 的 `read_robot()` 每次返回一条与 `read_state()` 同格式的记录。反馈不可用时直接报告来源给出的原因。
  第一帧在数据集打开之后取，帧时钟从那时开始。
- 从开始前取样到最后一帧，暂停 Python 的自动垃圾回收：一次完整回收会让整个进程停约 0.1 秒（[实测](#已经验证的)）。
  编码和保存之前恢复成开始前的设置，回合作废或开始被拒时也恢复。暂停对整个录制进程有效，期间循环引用的对象不释放。
- 每个回合由同一线程采样和保存。画面先写成图片，收到停止请求后编码成视频。保存期间（`finalizing`）不能开始下一个回合。
  `finish()` 返回值表示是否接收了这次停止请求。保存结果看 `status()` 的 `episodes` 和 `error`。
- 每个回合保存完就关闭数据集的文件，下一次开始时再打开：已保存的回合立刻完整可读，关闭成功后保存计数才加一。
- 保存失败时原因写在状态里，录制服务不再接受新回合，要重启它。视频编码失败留下的数据文件不在回合元数据里，
  重启后的下一个回合把它覆盖。
- 录制服务每次运行第一次打开一个数据集时，核对回合元数据和计数（`meta/info.json`）一致。保存中途被杀会留下计数
  已加、元数据没有的回合；这时拒绝再写，不自动修复。导出也做这项核对，并拒绝含有不属于任何已保存回合的数据文件的
  录制。
- 采集程序里左握键（quest3）或回车（主臂）是任务标记，按录制服务自己的状态切换：没在录就开始一个回合，在录就结束并
  保存它，所以可以和站点页的按钮混用。回合被作废或没存上时，采集程序当时就显示原因。

**导出**（`export(source, output, fps, test_episodes, episodes, *, action_source)`）

- 输入是一个录制数据集，输出是新目录 `output`：`train/`、`test/`（给了 `--test-episodes` 才有）两个 LeRobot 数据集和
  `manifest.json`（格式 `piperx-infra-training-set`）。
- 从源 `meta/info.json` 读取帧率，降到 `recording.yaml` 的 `export_fps`（10 Hz）。工位 30 Hz 每 3 帧取 1 帧，
  仿真 20 Hz 每 2 帧取 1 帧。每回合从第 0 帧开始，图像、状态、动作同时取出。仅支持整倍数降采样。
- 每个回合整个进 train 或 test。测试回合由人给出，不随机抽，没有 dev 集。`--episodes` 只导出一部分回合。
- 画面大小、字段名、指令文字、机器人类型原样保留；模型自己缩放画面。
- `manifest.json` 记下录制的路径、两个帧率、步长、机器人类型、`action_source`，和每个导出回合对应的录制回合号、帧数、指令文字。
- 导出前按 `src.utils.dataset.validate_layout` 检查录制的帧率、视角和七个数的名字与顺序。训练回合不能为空。
  要导出的回合逐行检查，包括降采样跳过的行：状态和动作必须是有限值，一个回合只能有一条指令文字，否则在建输出目录前报错。
  用 `--episodes` 可以只导出其他回合。原始录制只读，输出目录必须是新的。

## 怎么运行

按[硬件配置](../docs/Hardware.md)启动站点。以下命令用 Quest 输入和模拟臂，
录制仍需要相机缓存和录制服务。导出前先保存回合，确认数据集名和动作来源。

```bash
python -m scripts.data_collection.collect --input quest --arm mock --dataset Session01 --task "Move the arm."
python -m scripts.data_collection.export datasets/original/Session01 datasets/refined/example --action-source servo_command
```

真机采集使用 `--arm real` 和 `--input leader` 或 `--input quest`，会使能并驱动机械臂。
先阅读[控制限制](../README.md#control-limits)。在站点页 **Replay** 选择数据集和回合回看。

站点页的 Record episode 和 Save episode 也能开始和保存回合。网页选择的名称只作用于从网页开始的回合。
配置：`config/recording.yaml`、`config/camera.yaml`。检查：`python -m pytest tests/test_data_collection.py`。

### 停止录制

先结束回合，等状态从 `finalizing` 回到 `idle`，确认 `error` 为空、`episodes` 加了一，再退出采集程序或停录制服务。

- 录制中退出采集程序，机械臂的记录随之过期，这个回合作废。单独停相机也一样。
- `scripts/station.sh stop` 和 `stop recorder` 会结束还开着的回合并尝试保存，等保存成功或失败后才返回，没有时限；全部停止时，
  录制服务退出后才停相机和站点页。停止期间不再接受新的开始，连着不发请求的客户端不影响停止。
- 保存失败时录制服务以状态 1 退出，原因在 `journalctl --user -u piperx-infra-recorder`。`station.sh stop` 本身不报告它，
  所以仍要先看状态再停。
- 停止信号只能发给录制服务的主进程，编码进程收到会中断。在终端里直接运行时，保存中按 Ctrl-C 会丢掉这个回合，
  服务报错退出。
- 被强行杀掉（SIGKILL、断电）的回合不会恢复。录制中被杀，画面留在数据集的 `images/` 里，重启后拒绝再录，
  直到人把这个文件夹移出数据集；程序不删除、不修复它。

## 已经验证的

- 三路深度，2026-12-31。带噪斜面的合成数据约占原始字节数的 34%，均匀随机深度接近 100%。
  [压缩和采集测量](../docs/MEASUREMENTS.md)记录了四核测试、写盘延迟注入和逐像素回读结果。

- 录制器，2026-12-08，合成画面：三路 640 宽的噪声画面（最难压缩的情况）30 Hz 连录 10 秒，300 帧一帧不少，保存用 7 秒。
  按相机原始分辨率（两路 1280×800）录时只有约 25 Hz，所以默认缩到 640 宽。
- LeRobot 的“边录边编码”在编码跟不上时会丢帧而只打一条警告，所以没有用它。
- 保存失败，2026-12-12，合成画面：数据行写完、视频没写成时录制服务拒绝再录；重启后追加一个回合，两个回合的帧索引连续，
  没有失败那一回合的行。
- 停止录制服务，2026-12-22，本机，噪声画面、真实的服务进程和编码，按 `station.sh` 的停法只给主进程发信号：录制中、
  编码中、保存超过 8 秒（人为延迟）、旁边有不发请求的客户端，试过的这几次回合都保存并逐帧读回。另一次 50 秒的回合
  存了 11 秒。写视频失败时以状态 1 退出，之前的回合可读。这不保证每次停止都能存上。
- 录制中暂停自动垃圾回收，2026-12-22，30 Hz，合成数据，不重试。除注明外，噪声画面走相机缓存，servo 记录 200 Hz。
  - 不暂停时，一次完整回收停 74 到 105 毫秒，发生的时机取决于之前创建了多少对象。它让开始被拒，或让回合作废：
    回收始于开始后 0.6 秒、1.6 秒、25 秒的都遇到过，同一进程连录时第 11 个回合也遇到过，报的是机械臂反馈过期。
    画面和机械臂记录直接在录制进程里生成时，回收始于开始后约 5 毫秒，到第 2 帧才报太晚。
  - 暂停后，录 51 秒，续录和新建各 1 次，都存下 1531 帧。另起进程录 3 秒，续录和新建各 4 次；
    同一进程连录 12 个 2 秒的回合；都全部保存，录制中没有完整回收。
  - 错开回收时机的 10 组配对（0.8 秒）：暂停的全部保存，不暂停的有 2 次开始被拒。
  - 录 51 秒时进程内存增加约 55 MB。连录 12 个回合从约 950 MB 涨到约 1100 MB，不暂停时也一样，原因没有查。
- 经 HTTP 录长回合，2026-12-22，同样的合成输入，录制服务单独起成普通进程，不重试：连续两个 52 秒的回合各存下 1561 帧，
  保存各用约 10 秒，进程正常退出。三路视频逐帧解码的帧数，和每行的索引、时间戳、指令文字、状态、动作都核对一致。
  进程内存从 925 MB 涨到 1093 MB。
- 从遥操到策略的完整流程，2026-12-22，合成主臂经主从示教的会话控制模拟臂，三路带帧号的 30 Hz 合成画面走相机缓存。
  下面的数字来自走完全程的那一次；作废的回合不重试，七个都是一次录成。
  - 六个录制进程先后往同一个数据集存了七个 10 秒的回合，共 2106 帧。每帧的状态、动作、任务和三路画面的帧号，
    都和录制器当时拿到的一致。这一次没有重复的画面，跳过 4 幅；同样设置的另一次，七个回合里有三个出现重复，
    最多的一个是腕部，301 帧里有 46 帧和前一帧是同一幅。
  - 导出成 10 Hz 的 train 605 帧、test 101 帧，逐帧对应正确；挑训练起点和两个模型的 `--dry-run` 通过。
  - 用导出的第一个训练回合的动作代替模型输出，经 `ModelPolicy` 在模拟臂上重放：关节最多差 0.49 度，
    夹爪从第三次预测起最多差 0.22 毫米。这只说明流程和动作时刻接得上，不说明模型的表现。

## 没有验证过的

- 录制器没有接过真实相机和真机，只用合成画面和模拟臂的记录检查过；真机上带录制时 servo 的实际周期没有测过。
- 停止只用普通进程模拟过 systemd 的信号，`station.sh` 的单元没有实际启停过。注销或关机时系统自己的时限仍可能强行结束
  保存。真实画面的回合保存要多久没有测过（[停止录制](#停止录制)）。
- 30 Hz 录制没有测过：超过 52 秒的回合、同一进程里两个以上的长回合、电脑负载高时。
- 导出没有在真实录制上跑过：本机没有录制数据。
- 导出明确使用 PyAV 解码视频。真实长回合的导出速度没有测过。
