# Measurements

## Concurrent recording and inference

**The recorder discarded two episodes during the 600 s test on 2026-12-31.**
Only the final five minutes were saved. The test driver started a new dataset after each failure. The camera
publishers, model, mock arm and Chrome kept running. The production recorder requires a new Start request.

### Setup

One Linux host ran three synthetic 30 Hz RGB-D publishers, a 200 Hz MockArm, the station
recorder, Live in headless Chrome and a warmed LaWAM checkpoint on loopback. The model
returned eight waypoints at 10 Hz and scheduled the first four. A request therefore had
400 ms from observation to the last scheduled waypoint.

| Resource | Test allocation |
| --- | --- |
| CPU | Core Ultra 9 285K, affinity restricted to 6 performance and 12 efficiency cores |
| RAM | Shared 24 GiB cgroup, swap disabled |
| GPU | One desktop RTX 5090, 44 SMs visible under CUDA MPS, 12 GiB device allocation budget |
| Storage | Lexar NM790 NVMe SSD, ext4, temporary directory |

The target was 75% of a 275HX laptop with 32 GiB RAM and an RTX 5080 Laptop GPU.
The allocation approximates core counts and capacity. Laptop clocks, thermal limits, memory
bandwidth, USB transfer and CAN traffic were outside the experiment.

Each publisher cycled through 24 pre-rendered MuJoCo poses with RGB noise. Synthetic depth
used a ramp, noise of 0–24 codes, a moving depth edge, invalid pixels and frame identifiers.
The real cache, observation builder, recorder and inference client handled the frames.
The images were independent of arm motion. This measures throughput and timing.

### Recording deadlines

| Attempt | Last sample (s) | Frames sampled | Result |
| --- | ---: | ---: | --- |
| 1 | 175.03 | 5,252 | Discarded, 44 ms late |
| 2 | 299.04 | 3,687 | Discarded, 49 ms late |
| 3 | 599.98 | 9,011 | Reached Stop |

A frame is sampled before the recorder waits for the preceding depth write. In attempt 1,
a 105.43 ms write overlapped the next sample. Another 70.85 ms elapsed between the end of
that read and the next depth write. In attempt 2, the preceding write took 4.17 ms, but
the next write began 78.92 ms after the frame read.
In that interval the group's I/O pressure counter rose by 72 ms. At both events all three
synthetic publishers had gaps of 80–100 ms. Diagnostic files shared the recording disk.
These observations establish deadline misses. They do not isolate compression, filesystem
latency or the instrumentation as the cause.

### Timing over 600 seconds

| Measurement (ms) | Median | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: |
| Servo interval | 5.00 | 5.06 | 5.13 | 9.71 |
| Recording interval within attempts | 33.33 | 33.47 | 33.60 | 37.86 |
| Read RGB-D and assemble observation | 3.65 | 5.07 | 5.71 | 18.53 |
| Depth transform, compression and write | 4.19 | 4.85 | 6.34 | 105.43 |
| Observation timestamp to prediction return | 146.97 | 156.44 | 159.09 | 320.62 |
| Preview JPEG request on loopback | 3.06 | 3.64 | 4.08 | 10.68 |

An independent reader saw 119,996 consecutive ticks (199.993 Hz) without holds.
All 1,489 predictions arrived within their scheduled window. Each camera published 18,000
sequences. The browser received HTTP 200 for all 7,200 image requests. Request time excludes
camera age and display latency. Of 200 browser checks, 199 saw three fully loaded images
and one saw two. The recording counts exclude the initial availability check. The interval statistics omit gaps between attempts.

The group reached its 24 GiB budget. At the end of capture, file cache accounted for
19.0 GiB. Anonymous memory rose from 4,078 to 4,426 MiB, recorder RSS from 1,303 to
1,399 MiB and station page RSS from 149 to 162 MiB. Servo RSS stayed at 418 MiB and device
memory usage at 7,511 MiB. The browser process tree's summed RSS rose from 1,080 to
2,074 MiB, including shared mappings. One run cannot establish whether growth persists
across repeated sessions.

### Saved episode

The third attempt returned to idle about 61 s after Stop (one-second polling). AV1 encoding
ran after sampling. Temporary RGB images occupied about 9.3 GiB before encoding.
The final episode used 13.48 GiB, including 13.42 GiB of registered depth. At 47.96 MB/s,
depth took 33.94% of the raw uint16 size for this scene.

- All three AV1 streams decoded to 9,011 frames with the expected dimensions and timestamps.
  The second fixed view repeated one source frame and skipped one. The other two sequences were
  continuous. A sampled row can contain the same camera sequence as the preceding row.
- All 27,033 decoded depth maps matched the source pixels exactly, including the wrist rotation.
  State and action vectors in all 9,011 Parquet rows matched the sensor file.
- The saved interval contained 60,071 consecutive servo ticks. Sequences, timestamps, tracking
  error and joint 1 feedback and command matched the independent reader through Stop. The mock
  arm supplied zero efforts. Calibration was unset and camera identities and intrinsics were synthetic.
- Anonymous memory peaked at 5,284 MiB during finalization and returned to about 4,432 MiB.
  No process was killed for lack of memory. No observations from the two discarded attempts
  were included in the saved dataset.

## Streaming commands and driver faults · 2026-12-31

With the same one-second J1 ramp from 0 to 0.4 rad, the 200 Hz servo sent identical commands
for teleoperation and predictions sampled at 5, 10, 20, 30, 50 and 100 Hz. A first-order MockArm
with 52 ms lag measured 0.372781 rad after one second. This lag is a test input. Model timestamps
drive interpolation and expiration. Across 6,000 ticks each at 20, 52 and 100 ms simulated lag,
changing random targets every 50 ticks gave peak commanded speed 170°/s, acceleration 720°/s² and
jaw speed 0.2 m/s.

A fixed, freshly timestamped joint with no driver fault received the full 0.4 rad step.
The 30° tracking tolerance exceeds that step. A blocked 1 rad move tripped the tracking fault.
For a separate high-speed test, a fast simulated joint (0.1 ms lag) reached 170°/s before
its reading froze at 0.473054 rad. Injecting a driver stall on tick 56 used to leave a command
at 0.815941 rad after braking. Both model and teleoperation now command 0.473054 rad on that tick,
hold the grip and latch the fault. This is a discontinuous reset of the host position reference.
These tests do not measure impact force, firmware detection latency or physical stopping distance.

## Servo history and capture · 2026-12-31

On tmpfs, alternating three runs of 500 calls each with synthetic rows and a 200-sample window
gave these median times. A paused reader resumed after 2,000 writes and read sequences 2000–2199.
Three readers also checked 30,000 publications across stream restarts, wrap and slot growth.

| Operation | JSON snapshot (µs) | Shared ring (µs) |
| --- | ---: | ---: |
| Publish one tick | 52.88 | 9.46 |
| Read latest | 734.63 | 18.24 |
| Read seven new ticks | 741.65 | 43.91 |

Stop can fall between timestamping and publishing a command. An immediate read missed sequence 1007
in one run. Reading through the first post-stop timestamp and excluding it preserved the full interval.
The following five-second runs used a 200 Hz MockArm and 30 Hz image sampling. An independent poller
compared each command sequence and timestamp from just after Start through Stop. The saved interval also
includes the ticks at the first sample. Preview requested three RGB views at 4 Hz each and state at 2 Hz.

| CPU allocation and input | Frames | Ticks saved | Matched ticks | Tick p95 (ms) | Depth write p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Host, RGB-D | 151 | 1001 | 999/999 | 5.031 | 4.24 / 5.06 |
| Host, RGB-D with preview | 151 | 1005 | 1003/1003 | 5.031 | 5.10 / 5.97 |
| Host, RGB with preview | 151 | 1003 | 1001/1001 | 5.026 | — |
| Four CPUs, RGB-D | 150 | 992 | 990/990 | 6.362 | 4.30 / 5.04 |
| Four CPUs, RGB-D with preview | 151 | 996 | 995/995 | 6.610 | 4.37 / 5.29 |
| Four CPUs, RGB with preview | 151 | 999 | 998/998 | 5.075 | — |
| One CPU for servo, three for RGB-D and preview | 151 | 1008 | 1005/1005 | 5.135 | 4.98 / 10.03 |

All depth maps matched bit for bit. The four-CPU test used Linux affinity on CPUs 20–23
for synthetic camera publishers, capture, preview and servo. With preview, the RGB-D sampling
interval p95 was 33.44 ms sharing all four and 35.06 ms reserving one for the servo.
Host load and scheduling vary. Affinity was set only for this experiment. The recorder saves
every published tick, including timing jitter. It cannot restore cycles the servo never ran.

Inserting a single 45 ms sleep in depth write 55 on four CPUs gave a 49.24 ms write.
The four surrounding capture intervals were 33.42, 33.30, 33.23 and 33.38 ms.
A prior inline test gave 54.38 and 12.25 ms. A prolonged slowdown will still delay sampling.
The temporary-file tests exclude camera transfer and sustained storage load.

## Lossless depth · 2026-12-31

The same three synthetic uint16 images (two 1280 × 800, one 640 × 480) used a horizontal
ramp plus uniform noise from 0 through 24 codes. The table measures encoding and transforms
on one CPU, excluding file writes. Delta uses adjacent pixels within a row and a reversible
128-code offset. Each view can be decoded independently at any frame.

| Encoding | Fraction of raw bytes | Median CPU time per three views (ms) |
| --- | ---: | ---: |
| Byte planes + Zstandard 1 | 51.5% | 3.04 |
| Delta planes + Zstandard 1 | 34.0% | 3.97 |
| Delta planes + Zstandard 3 | 33.9% | 4.09 |
| Delta planes + LZ4 frame | 50.2% | 3.07 |
| PNG 1 | 46.6% | 64.62 |

Recorded depth including Arrow overhead was 242 MB for 151 frames, about 48 MB/s at 30 Hz.
Delta and Zstandard 1 took 18.1% of raw on a smoother ramp, 29.5% on a scene with holes and
depth edges and about 100% on uniformly random uint16 codes. Real scene content determines
the savings. A separate test round-tripped all 65,536 codes and the previous byte-plane layout.

## Station preview · 2026-12-31

The station process used 125,064 KiB before the first mesh request and 128,744 KiB afterwards.
Export ran in a temporary process. The first request took 0.517 s and a cached request took
0.215 ms with the Flask test client. The prior EGL path kept about 582 MiB resident.
Headless Chrome with software WebGL 2 fetched one 2,932,742-byte compressed scene across live
diagnostics and replay. Comparing 25 poses and two TCP offsets against MuJoCo gave
maximum pivot, slide and TCP position error of 2.32e-8 m. The browser test covered orbit, zoom, reset, sent-pose overlay,
recorded calibration and playback. It excludes network transport and a physical display.

## Model client timing · 2026-12-31

Two RTX 5090s served one short-run checkpoint each. For each process start, the client sent six
requests with three MuJoCo views and mock arm feedback. Times cover the WebSocket call including
model execution, excluding rendering and checkpoint loading.

| Model | First call without warm-up | First call after warm-up | Next five after warm-up | Shape |
| --- | --- | --- | --- | --- |
| π0.5 | 495 ms | 123 ms | 122–130 ms | 10 × 7 |
| LaWAM | 723 ms | 93 ms | 92–116 ms | 8 × 7 |

The four scheduled steps at 10 Hz cover 400 ms. The cold clients skipped both first responses.
With one warm-up before opening the socket, both first responses arrived within the window.
With interpolation from the observation command, two more runs gave 119 and 127 ms for π0.5,
95 and 96 ms for LaWAM. In the last run, service startup including model loading and warm-up took
163 s and 12 s respectively. These small samples do not measure sustained throughput or task performance.

## Tracking a model command · 2026-11-21

The earlier streaming controller rejected π0.5 commands after 3–6 s. At 27°/s the arm lagged beyond
the executor's 0.12 s allowance. The station bounded the joint goal to 0.06 rad from feedback and
the jaw goal to 10 mm from feedback. A paired hardware check recorded 0.52° on J1 and 1.4 mm of jaw
travel across 21 requests, each taking at most 26 ms.

Those offsets and request times describe the earlier executor. The current station uses its shared
servo for paired joint and jaw commands, with the same limits as the other control sources.

## Station measurements · 2026-11-20 to 2026-12-03

2026-11-20 到 12-03 在当时的工位上做的测量，按时间写下，不再更新。现在的限值和设置（`config/robot.yaml`）以它们为依据：
改限值要有这样的跟踪证据。之后的改动（12-03 的统一限值、控制进程里的主从示教、12-08 以后的录制器）没有再上真机，
现在还缺什么见 [src/README.md](../src/README.md#没有验证过的)。

- 文中的“演示”“demo 任务”“演示页”“ROS 链路”“交接状态”“手持物体”是当时的程序和功能，这些旧程序不随当前版本分发。
- 这些测量的每拍记录不在本机，这里只留数字。

- 2026-12-03 的统一限值（170 度/秒、720 度/秒²、偏差停止 30 度、夹爪力 5 N、固件速度 100%）只在模拟机械臂上跑过；
  下面的真机测量是当时的限值。依据是仓库外主从程序当天的 13 段录制（5.3 分钟，限值 180/720）：人手最快 244 度/秒，
  超过 172 度/秒只占运动时间的 0.05%；从臂实测最快 115 度/秒；同一时刻的偏差 99% 在 11.4 度以内、最大 21 度；
  指令到实测的滞后中位 82 ms。把同样的手部动作离线过一遍限速器，指令落后于手的角度 99% 在 4.7 度以内（45/180 时 27.9 度）。
- 经控制进程的主从示教只在模拟机械臂上跑过；夹爪设 5 N 时真实的力没有测过，录制里设 2 N 时测到 2.3 N。
- 规划运动的 Stop 现在按 720 度/秒² 刹停，持物时会不会滑脱要上真机确认。
- 关节原点标定的来历（2026-11-17，`config/robot.yaml` 的 `pose_calibration`）：操作员把夹爪示教到目测水平的 Reset 姿态，
  编码器读数是 [0.018, 35.724, −66.854, 47.638, 1.563, 0.404] 度；之前模型里的 Reset 是
  [0.081, 35.820, −66.897, 37.390, −1.838, 0.473] 度，之前的偏置只有 J4 的 −2.0446 度。新偏置 = 旧偏置 + 旧 Reset − 示教 Reset
  = [0.063, 0.096, −0.043, −12.293, −3.401, 0.069] 度。原始示教文件在提交 `8387e0a7` 的 `config/calibration/1117_1736/`。
- 第一次上真机（2026-11-20，当时为快速响应模式、50 Hz）：
  - 示教按钮结束拖动示教后，`AgxArm` 切到 CAN 控制并在实测位姿使能，没有动作。
  - `hold` 10 秒：周期中位 20.0 ms、最大 21.6 ms，反馈年龄中位 5.1 ms，各关节保持误差 0.000 度。
  - `step` 8 度、15 度/秒：滞后 91 到 135 ms（J1 到 J3 约 90 到 105 ms，J4 到 J6 约 130 ms），最大跟踪偏差
    1.4 到 2.2 度；15 度、40 度/秒（J1 到 J3）：滞后约 92 ms，最大偏差 3.6 到 4.1 度，按 45 度/秒约 4.5 度。
  - 停下后有 0.2 到 0.4 度的稳态偏差，只有 J4 回到 0.1 度以内；J6 对 0.4 度的指令不动。
  - 演示页 Reset 从拖动后的位姿回到 READY：0.66 秒，峰值指令速度 38.5 度/秒，最大跟踪偏差 3.8 度，
    终点在 0.5 度以内。按下 Reset 后规划时出现一次 109 ms 的周期，随后 5 拍连发（当时在保持，没有指令跳变）；
    控制循环已改为不补发。
  - 正常退出和 `hold --abort` 异常退出后，机械臂都保持 CAN 控制和使能，10 秒内漂移 0.000 度，夹爪不动。
- 固件模式和下发频率的对比（2026-11-20 真机；同一组关节轨迹：J1、J2、J3 各 15 度，J5 8 度，J2 和 J3 同时 12 度，峰值 40 度/秒、
  115 度/秒²）。6 个运动关节平均：

  | 底层 | 滞后 | 运动中最大偏差 | 停下后偏差 |
  | --- | --- | --- | --- |
  | 新底层，MOVE J，50 / 100 / 200 Hz | 65 / 57 / 52 ms | 2.44 / 2.23 / 2.11 度 | 0.017 / 0.019 / 0.013 度 |
  | 新底层，快速响应，50 / 200 Hz | 94 / 83 ms | 3.35 / 3.07 度 | 0.34 / 0.32 度，一直不稳定 |
  | 当时的 ROS 2 链路，MOVE J，200 Hz | 60 ms | 2.31 度 | 0.018 度 |

  差别来自固件模式和下发频率；速度百分比 25 和 50 在这组峰值 40 度/秒的轨迹上没有区别（45 度/秒时有，见 11-21 的记录）。据此底层定为 MOVE J、200 Hz，
  跟踪容差 5 度，开始和到位容差 0.5 度。已采的 quest3 遥操录制（11-15、11-16）是快速响应模式、30 Hz：
  指令比实测超前 96 到 142 ms，指令静止时偏差 0.06 到 0.9 度。
- 200 Hz 周期抖动（模拟机械臂，2026-11-20）：同一进程里规划时（逆解、TOPP-RA、碰撞检查占住 GIL），16% 的周期
  超过 10 ms，最长 30 到 39 ms；碰撞模型重建、页面的 JSON 和解码不影响；冻结 GC 没有改善。GIL 切换间隔改为
  0.5 ms 后降到 2%（最长 16 ms）；控制循环放进独立进程后只剩 0.2 到 0.4%（最长 12 到 14 ms），与空闲时相当。
  空闲时仍有每 60 到 130 ms 一次、2 到 5 ms 的抢占，钉在单个核上也一样，是系统层面的（无实时调度，CAN 适配器
  每秒约 2300 次 USB 中断，桌面进程约占 30% CPU）；旧 ROS 控制器同样拿不到实时调度。
- 控制进程（`robot/control.py`，2026-11-20 真机，MOVE J、200 Hz，READY 附近 4 到 8 cm 的直线）：程序里不停地规划
  （3 秒 32 次）时，保持的周期最长 11.0 ms，超过 10 ms 的占 0.3%（同一进程时真机上出现过 109 ms）；边规划边执行，
  最长 7.5 ms；空闲时最长 9.5 ms。直线走到 0.35 秒时 Stop：指令 0.285 秒后静止，离规划路径 0.008 mm（实测 0.9 mm），
  静止 1 秒后各关节与指令相差 0.06 度以内（J6 差一个编码器刻度 0.3 度）。夹爪运动中 Stop，指令停在当时的开度。
  程序在运动中被 SIGKILL：控制进程沿路径刹停，写下交接状态后自行退出，CAN 上不再有监听。
- 停掉 ROS 站点后第一次连接时，第一拍的实测关节已经和启动时读到的差了最多 0.4 度（J1 -0.22 到 0 度，J3 0.39 度），
  随后被保持指令拉回；第二次连接没有这种现象。原因未查（可能与 ROS 驱动退出时留下的状态有关）。
- 控制进程真机复测（2026-11-21，MOVE J、200 Hz，READY 附近）：
  - 机械臂固件 S-V1.9-1（硬件 H-V1.2-1）；健康时故障位为空，驱动器和夹爪状态帧在启动时就到；固件碰撞保护等级六个
    关节都是 0（不检测）；固件关节限速 3.0 rad/s、限加速度 5.0 rad/s²，高于 `servo` 的限值。
  - 保持：空闲时周期最长 6.0 ms；同一程序里不停规划（3 秒 36 次）时最长 8.2 ms，超过 7.5 ms 的占 0.29%。
  - 演示页那样的 Reset（PTP 回 READY，最大关节变化 38.5 度，峰值 44.9 度/秒）：1.24 秒，终点在 0.2 度以内；
    J4 运动中最大跟踪偏差 4.67 度（起点在 J4 限位前 2.4 度、手臂伸出），接近 5 度容差。规划好的非接触运动只记录，
    但遥操和策略的流式目标在这种姿态下满速运动可能误停。
  - 4 cm 直线上下（边执行边规划）最大偏差 2.0 度；8 cm 直线 0.35 秒时 Stop：指令 0.295 秒后静止，峰值减速
    152 度/秒²，指令离路径 0.008 mm、实测 0.57 mm；夹爪张开途中 Stop，指令停在当时开度。
  - 程序在直线运动中被 SIGKILL：控制进程沿路径刹停（离路径 0.008 mm），写下交接状态（等于最后指令）后退出。
  - 交接状态：正常退出后下一个程序沿用夹爪指令和夹持力（1 N）并删除文件；控制进程被杀后不写文件，下一个程序用
    默认夹持力和实测开度；另一个程序把夹爪张开 15 mm 后，下一个程序不沿用，第一拍指令就是实测开度，夹爪不回拉。
  - 关节轨迹（单关节 15 度、J5 8 度、J2 和 J3 同时 12 度，峰值 40 度/秒）：加速度 120、160、180 度/秒² 下滞后
    54 到 66 ms，最大偏差分别为 1.7 到 2.7、1.7 到 2.8、1.8 到 2.9 度，到位误差 0.04 度以内；J4、J6 单独 15 度
    滞后 60 到 71 ms，J4 在 45 度/秒、180 度/秒² 下最大 3.25 度。
  - 连接只读信息之后（只使能和设模式，没发关节指令），再连接时 J4 已变了 0.45 度、J5 0.29 度；上一个程序是用快速响应
    模式的主从示教。和 11-20 停 ROS 后首次连接的 0.4 度可能同一原因（切模式时固件执行了旧目标），未复现确认。
  - 固件速度百分比（同一条 READY 到拍照位的 PTP，指令 45 度/秒）：25 时 J4 匀速段只有 42.3 到 42.9 度/秒（固件上限
    3.0 rad/s 的 25% 是 43 度/秒），偏差涨到 5.0 度；50 和 100 时 44 度/秒，偏差 4.3 到 4.4 度。配置改为 50。
  - demo 任务不碰桌面、不依赖感知的段（Fist、Photo、Happy 的展示和八字、Cup 的走廊和递交）：实际执行比规划多
    0.01 到 0.13 秒；`object` 段最大偏差 1.6 到 2.6 度。`object` 档改为 0.9 是按离线规划对照当时采集站程序的
    分段耗时定的，带实物的验收还没做。
- 待做：遥操在 MOVE J 下的手感；是否给控制进程实时优先级（需要 sudo 配置用户的
  实时优先级上限）；遥操经控制进程只在模拟机械臂上跑过。
- 遥操移植和原版的差别：位姿算到 TCP 而不是法兰，用工位标定模型；控制器每秒决策 50 次（原版 30 次），servo 以 200 Hz 下发；固件从快速响应模式改为 MOVE J；松开握键时
  指令立即冻结与原版一致，但慢速回零位和抓取姿态过渡现在经过 servo 的限速，会比原版略滞后。手感要上真机确认。
- 桌面碰撞容差 2026-11-30 从 5 mm 放宽到 50 mm：抓贴桌面的物体时，模型里的指尖比真实位置低约 3 cm，把抓取误判成撞桌面。
  2026-12-03 用当天录制的腕部深度离线查出原因在 J4 零位修正（`robot.yaml` `pose_calibration`），不在桌面尺寸：
  - 11 个静止姿态里，按现在的修正（J4 −12.3 度，2026-11-17 由目测水平的一个姿态反推）算出的桌面倾斜 9.7 度、高出实测 92 mm；
    换成 2026-10-18 触点拟合的修正（J4 −2.0 度），倾斜 0.9 度，高度和 `config/tabletop.yaml` 差 9 mm；直接拟合这批数据得 −2.7 度。
  - 两次触板的原始采样重新拟合（J4 和探针长度一起解，各 7 个触点）：2026-10-18 得 −2.1±0.2 度，2026-11-16 得 −4.0±0.5 度，
    触点误差均方根 2 到 3 mm；换成现在的 −12.3 度，同样的触点误差是 14 到 21 mm。
  - 夹爪手指的实际长度没有量过。触板拟合出的 180 mm 是当时探针尖端的位置，不能拿来和模型的手指比；按 −2.0 度算，当天录制里
    模型指尖最低会到桌面以下约 14 mm，腕部画面里的指尖也比模型短，要用尺子量。
  - 固定相机看到的桌面倾斜 12.8 度，而 2026-11-16 标定当时板面只倾斜 0.8 度，所以相机很可能在那之后动过，要重新标定。
  工位保留现有映射、READY 和桌面坐标。上述数字只作偏差记录，未据此改动零位、示教姿态或桌面碰撞容差。
  在那之前桌面保护很弱；`tests/test_infra.py` 里按 5 mm 写的检查（`collision_model_reports`）用自己的 5 mm 设置运行。
  机械臂碰自己的容差 2026-12-03 单独收回 5 mm：当天 13 段录制的 10,638 个实测姿态没有一个自碰接触；4,000 个随机姿态里
  它找出 78 个自碰，50 mm 只找出 2 个。
- 主臂跟随不平滑、参考手的速度（2026-12-03，离线；现在的默认是平滑、不参考）：12 段录制过限速器，指令落后于手的角度 99% 在 1.5 度以内（不参考时 4.7 度），
  最大 6.1 度（13.3 度）。从指令到实测的约 82 ms 不受影响。手突然停住会冲过头，真机手感没有试。
- `free` 和 `object` 两档还没有带实物验收（`object` 档下手持的物体不掉）。
- TCP 限位是否也应该约束 PTP 运动，还没有决定；现在 PTP 只受关节限位约束。
- 手眼标定还没有用真实相机和机械臂做过。模拟（88×66 mm 的板，角点噪声 0.2 像素，编码器噪声 0.03 度，2026-12-03）：关节零位正确时
  固定相机位置误差中位 0.7 mm，最大约 3 mm；J4 零位故意错 9.6 度，固定相机 150 组全部解回来，误差约 0.1 度；腕部相机 150 组里
  3 组报“画面和关节对不上”，要重拍，其余 J4 误差在 0.4 度以内，但 J2 可能差几度。模拟画面里固定相机在 0.55 m 以内识别率 90% 以上。
- 相机只开彩色流的采集还没有在设备上跑过；三台相机同时采集加录制的 USB 带宽、掉帧和 CPU 占用要在工位上实测。
- 第二台 Gemini 335L（`alternate_gemini335l`）要接 USB 3 才能跑满 30 帧；旧记录里它接在 USB 2 上，需确认。
