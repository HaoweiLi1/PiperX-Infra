# data_collection：录制和训练集导出

## 作用

遥操作时把三路相机和机械臂录成 LeRobot 数据集，再把录制导出成 bench 能直接读的训练集。也可在仿真时按逻辑步写入，或直接读取外部生成的同格式数据。

| 路径 | 内容 |
| --- | --- |
| `recorder.py` | 录制器：每帧取三路最新画面和一条 servo 记录，写进 LeRobot 数据集 |
| `src/robot/telemetry.py` | 从 `socialarm-servo` 取最新的一对反馈和指令 |
| `client.py` | 录制服务的客户端：采集程序和站点页用它开始、保存、查状态 |
| `export.py` | 把录制导出成训练集：降到训练帧率，按回合分 train 和 test |
| `scripts/data_collection/collect.py` | 采集程序：主臂或 quest3 控制机械臂（真机或模拟臂），任务标记开始和保存一个回合。加一种输入：写一个 `Policy` 和一个会话类 |
| `scripts/data_collection/recorder.py` | 录制服务：本机端口上的开始、保存、状态 |
| `scripts/data_collection/export.py` | 导出的命令行入口 |

遥操作的输入设备在 `src/teleop/`（[说明](../src/README.md)）。

## 录制格式

一个录制就是一个 LeRobot 数据集（格式 v3.0，LeRobot 0.6.2 写出），不另加文件。真机录到 `datasets/original/real/`，
模拟臂录到 `datasets/original/simulated/`；一次开始到保存是一个回合，回合不断追加。

```text
datasets/original/real/
├── meta/info.json                                     帧率 30、机器人类型 piper_x、字段表
├── meta/stats.json                                    每个字段的统计
├── meta/tasks.parquet                                 指令文字和它的 task_index
├── meta/episodes/chunk-000/file-000.parquet           每个回合一行：帧数、指令、在数据和视频文件里的位置
├── data/chunk-000/file-000.parquet                    每帧一行：状态、指令和索引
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
- 没有存的：深度、声音、各相机的采集时刻、关节速度和力矩、夹爪力、servo 的保持和故障标志、遥操设备给的目标、
  相机内外参。其中关节速度和力矩、夹爪力、保持标志、目标，servo 每拍都发布（`socialarm-servo`），录制器没有写进数据集。
- 导出的训练集是同一种格式，10 Hz，另有一份 `manifest.json`，见下面“导出”。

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

- 录制服务只监听本机（5007）：`GET /status`，`POST /start {"label": 指令文字}`，`POST /stop`。
- 输出见上面“录制格式”。机器人类型真机是 `piper_x`，模拟臂是 `piper_x_simulated`；已有数据集的帧率、视角或机器人类型
  对不上就拒绝写。
- 开始时三路画面和机械臂反馈都必须是新鲜的，否则拒绝开始。
- 录制中画面或反馈过期，某一帧开始得比该有的时刻晚超过一个帧周期，servo 记录换成了另一个控制进程的（一个回合只认
  开始时的那个 `stream_id`），或者录制线程出了任何错，这个回合作废，不写入，原因在状态里。
- `Recorder` 的 `read_robot()` 每次返回一条与 `read_state()` 同格式的记录。反馈不可用时直接报告来源给出的原因。
  第一帧在数据集打开之后取，帧时钟从那时开始。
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
  `manifest.json`（格式 `socialarm-training-set`）。
- 从源 `meta/info.json` 读取帧率，降到 `recording.yaml` 的 `export_fps`（10 Hz）。工位 30 Hz 每 3 帧取 1 帧，
  仿真 20 Hz 每 2 帧取 1 帧。每回合从第 0 帧开始，图像、状态、动作同时取出。仅支持整倍数降采样。
- 每个回合整个进 train 或 test。测试回合由人给出，不随机抽，没有 dev 集。`--episodes` 只导出一部分回合。
- 画面大小、字段名、指令文字、机器人类型原样保留；模型自己缩放画面。
- `manifest.json` 记下录制的路径、两个帧率、步长、机器人类型、`action_source`，和每个导出回合对应的录制回合号、帧数、指令文字。
- 导出前按 `src.utils.dataset.validate_layout` 检查录制的帧率、视角和七个数的名字与顺序。训练回合不能为空。
  要导出的回合逐行检查，包括降采样跳过的行：状态和动作必须是有限值，一个回合只能有一条指令文字，否则在建输出目录前报错。
  用 `--episodes` 可以只导出其他回合。原始录制只读，输出目录必须是新的。

## 怎么运行

```bash
scripts/station.sh start                       # 三台相机、录制服务、站点页（真机工位，暂不执行）
python -m scripts.data_collection.collect --input quest --arm mock --task "指令文字"          # 模拟臂
python -m scripts.data_collection.collect --input leader|quest --arm real --task "指令文字"   # 真机，暂不执行
python -m scripts.data_collection.export datasets/original/real datasets/refined/<名字> --action-source servo_command --test-episodes 3 7
lerobot-dataset-viz --repo-id real --root datasets/original/real --episode-index 0            # 回看
```

站点页的 Record episode 按钮也能开始和保存回合，文字框里填指令。
配置：`config/recording.yaml`、`config/camera.yaml`。检查：`python -m pytest tests/test_data_collection.py`。

### 停止录制

先结束回合，等状态从 `finalizing` 回到 `idle`，确认 `error` 为空、`episodes` 加了一，再退出采集程序或停录制服务。

- 录制中退出采集程序，机械臂的记录随之过期，这个回合作废。
- `scripts/station.sh stop` 只等 8 秒，到时强行结束。真实长度的回合可能存不完，留下的不一致不会自动修复。

## 已经验证的

- 录制器，2026-12-08，合成画面：三路 640 宽的噪声画面（最难压缩的情况）30 Hz 连录 10 秒，300 帧一帧不少，保存用 7 秒。
  按相机原始分辨率（两路 1280×800）录时只有约 25 Hz，所以默认缩到 640 宽。
- LeRobot 的“边录边编码”在编码跟不上时会丢帧而只打一条警告，所以没有用它。
- 保存失败，2026-12-12，合成画面：数据行写完、视频没写成时录制服务拒绝再录；重启后追加一个回合，两个回合的帧索引连续，
  没有失败那一回合的行。
- 导出，2026-12-12，本机，合成录制（三个回合，每个 90 帧，画面是录制的大小）：导出、挑训练起点、bench 的
  `--dry-run` 依次跑通；检查里逐帧核对了导出帧和录制帧的对应。

## 没有验证过的

- 录制器没有接过真实相机和真机，只用合成画面和模拟臂的记录检查过；真机上带录制时 servo 的实际周期没有测过。
- 真实长度的回合保存要多久没有测过，保存中途停录制服务的后果也没有在服务上试过（[停止录制](#停止录制)）。
- 导出没有在真实录制上跑过：本机没有录制数据。
- 导出明确使用 PyAV 解码视频。真实长回合的导出速度没有测过。
