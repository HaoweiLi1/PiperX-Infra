# data_collection：录制和训练集导出

## 作用

遥操作时把三路相机和机械臂录成 LeRobot 数据集，再把录制导出成 bench 能直接读的训练集。只做真实数据采集这一段。

| 路径 | 内容 |
| --- | --- |
| `recorder.py` | 录制器：每帧取三路最新画面和一条 servo 记录，写进 LeRobot 数据集 |
| `robot_source.py` | 读 servo 发布的记录（`socialarm-servo`），每条只给一次 |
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
| `timestamp` | float32 | 帧号除以 30，秒；不是采集时刻 |
| `frame_index`、`episode_index`、`index`、`task_index` | int64 | LeRobot 自己加的索引 |

- 视角和相机的对应、帧率、画面宽度都在 `config/recording.yaml`；字段的定义只有一处，`src/utils/dataset.py`。
- 视频是 AV1（yuv420p，CRF 30，每 2 帧一个关键帧），没有音轨。
- 一帧里的东西是这一帧时刻各自最新的：画面最多早 0.1 秒，机械臂记录最多早 0.05 秒（`max_age_s`）。
- 没有存的：深度、声音、各相机的采集时刻、关节速度和力矩、夹爪力、servo 的保持和故障标志、遥操设备给的目标、
  相机内外参。其中关节速度和力矩、夹爪力、保持标志、目标，servo 每拍都发布（`socialarm-servo`），录制器没有写进数据集。
- 导出的训练集是同一种格式，10 Hz，另有一份 `manifest.json`，见下面“导出”。

## 接口

**录制**

- 录制服务只监听本机（5007）。`GET /status` 查询状态，`POST /start` 传 `label` 与 `stream_id`，
  `POST /stop` 传该回合的 `stream_id`。采集程序用控制进程返回的标识，站点页用当前显示的标识。
- 输出见上面“录制格式”。机器人类型真机是 `piper_x`，模拟臂是 `piper_x_simulated`；已有数据集的帧率、视角或机器人类型
  对不上就拒绝写。
- 开始时三路画面和机械臂反馈都必须是新鲜的，否则拒绝开始。
- 录制中画面或反馈过期，某一帧开始得比该有的时刻晚超过一个帧周期，servo 记录换成了另一个控制进程的（一个回合只认
  开始时的那个 `stream_id`），或者录制线程出了任何错，这个回合作废，不写入，原因在状态里。
- 第一帧在数据集打开之后取，帧时钟从那时开始。
- 画面先写成图片，保存回合时再编码成视频，所以不会丢帧；保存期间（状态 `finalizing`）不能开始下一个回合。
- 关闭数据文件成功后才增加保存计数。保存失败时报告错误并停止追加。服务重启后第一次打开各数据集时，
  核对已提交的回合编号、帧区间、实际帧索引与总数。计数已更新而回合缺失时直接报错，保留现场。
  视频编码失败留下的未提交尾文件由 LeRobot 在下次追加时复用。导出要求磁盘上的数据文件和已提交回合完全对应。
- 回合结束后，状态的 `timing` 给出指令与反馈的最大时间差，每个视角与反馈的最大时间差（毫秒），
  以及相邻帧使用同一图像时间戳的次数。这些诊断只用于检查采集质量，不改变动作标签。
- 左握键（Quest）或回车（主臂）交给独立录制线程处理。线程根据服务状态开始或结束回合，
  HTTP 请求期间主臂的停止输入仍由操作线程读取。回合结束后可以在站点页查看保存状态或错误。

**导出**（`export(source, output, fps, test_episodes, episodes)`）

- 输入是一个录制数据集，输出是新目录 `output`：`train/`、`test/`（给了 `--test-episodes` 才有）两个 LeRobot 数据集和
  `manifest.json`（格式 `socialarm-training-set`）。
- 帧率从录制的 30 Hz 降到 `recording.yaml` 的 `export_fps`（10 Hz）：导出的第 k 帧就是录制的第 3k 帧，画面、状态、
  指令都是那一帧的，不插值也不平均。录制帧率除不尽导出帧率时拒绝。
- 每个回合整个进 train 或 test。测试回合由人给出，不随机抽，没有 dev 集。`--episodes` 只导出一部分回合。
- 画面大小、字段名、指令文字、机器人类型原样保留；模型自己缩放画面。
- `manifest.json` 记下录制的路径、两个帧率，和每个导出回合对应的录制回合号、帧数、指令文字。
- 导出前按 `src.utils.dataset.validate_layout` 检查原始字段、顺序、类型、维度、相机和帧率。训练回合不能为空。原始录制只读，输出目录必须是新的。

## 怎么运行

```bash
scripts/station.sh start                       # 三台相机、录制服务、站点页（真机工位，暂不执行）
python -m scripts.data_collection.collect --input quest --arm mock --task "指令文字"          # 模拟臂
python -m scripts.data_collection.collect --input leader|quest --arm real --task "指令文字"   # 真机，暂不执行
python -m scripts.data_collection.export datasets/original/real datasets/refined/<名字> --test-episodes 3 7
lerobot-dataset-viz --repo-id real --root datasets/original/real --episode-index 0            # 回看
```

站点页的 Record episode 按钮也能开始和保存回合，文字框里填指令。
配置：`config/recording.yaml`、`config/camera.yaml`。检查：`python -m pytest tests/test_data_collection.py`。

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
- 真实长度的回合保存要多久没有测过。`scripts/station.sh` 停服务只等 8 秒，中途退出可能留下未完成的回合。
  重启检查发现元数据与文件不一致时不会自动修复。
- 导出没有在真实录制上跑过：本机没有录制数据。
- 本机的 torchcodec 加载不了（环境里没有 FFmpeg 的动态库），LeRobot 读视频时退回 PyAV；速度没有比较过。
