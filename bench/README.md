# Fine-tuning and serving

The bench trains π0.5 and LaWAM with LeRobot. It takes an [exported training split](../data_collection/README.md#export)
and serves absolute joint and gripper waypoints over a local WebSocket.
For an in-process model, see [extension points](../README.md#extension-points).

## Quick start

Run from the checkout root in the `piperx-infra` environment. Install the base weights once.
Choose `pi05` or `lawam`. The default recipe uses two GPUs.

```bash
python -m install.weights
train=datasets/refined/example/train
python -m scripts.bench.sample "$train"
python -m scripts.bench.finetune pi05 "$train" --dry-run
python -m scripts.bench.finetune pi05 "$train" --smoke --sample-indices "${train}_starts.npz"
python -m scripts.bench.serve "weights/finetuned/pi05/<run>/run/checkpoints/last/pretrained_model"
```

Replace `<run>` with the training directory name. In another terminal, run the mock arm until Ctrl-C.

```bash
MUJOCO_GL=egl python -m scripts.bench.run_policy --arm mock --images mujoco --task "Move the arm."
```

The mock arm accepts MuJoCo views, camera caches (`--images cameras`) or black frames for protocol
checks. The client and station recorder share the same observation builder.

## Training

| Component | π0.5 | LaWAM |
| --- | --- | --- |
| Base | `lerobot/pi05_base` | `jialei02/lawam-libero-sft-lerobot` |
| Parameters | Rank-16 LoRA on language attention and FFN, full vision and action modules | Upstream freezing, arm state supplied to the flow model |
| Views | All three | Fixed and alternate as primary views, wrist as a wrist view |
| Prediction at 10 Hz | 10 steps | 8 steps |
| Learning rate | 1e-4 to 1e-5, 3.3% warm-up | 1e-4 to 5e-7, 6% warm-up |
| Parallelism | Accelerate data parallel | FSDP2, LAM vector quantization in float32 |

[bench.yaml](../config/bench.yaml) defines both recipes. The full budget is 4,000 optimizer
updates of 64 frames. Two GPUs with eight frames each accumulate four microsteps per update.
The global batch must be divisible by the product of GPU count and per-device batch size.
Training uses bf16, colour and sharpness augmentation, and checkpoints at the midpoint and end.

- [Sampling](sampling.py) optionally keeps moving frames and the two seconds before movement,
  selecting every fifth frame elsewhere. Without a sample file every frame can start a chunk.
- [Input checks](recipe.py) require the training manifest, matching views, 10 Hz state and action
  fields in station order, and an episode long enough for a full prediction. The selected model
  must match the base configuration. A dry run checks metadata and prints the schedule and command.
  Weights and tokenizers load during training.
- [Training](trainer.py) uses joint offsets relative to the measured pose at the start of the chunk.
  The gripper remains absolute. Offset normalization uses the training split's 1st and 99th percentiles.
  The processors recover absolute commands at inference.
- `scenario` uses the episode instruction. `neutral` uses the same fixed instruction during training
  and inference. A smoke run defaults to 200 microsteps and saves inference weights.
- [Run management](run.py) resumes from the latest checkpoint after a CUDA illegal memory access
  or SIGSEGV when training made progress. Other errors end the run.

## Checkpoints

Keep the run directory, checkpoint and referenced base together. A π0.5 checkpoint includes
an adapter that loads over the run's local base configuration and linked weights.

```text
weights/finetuned/<model>/<run>/
├── provenance.json
├── train.log
├── base/                         # π0.5
└── run/checkpoints/<step>/pretrained_model/
    └── policy_contract.json
```

The run records the command, budget, inputs and attempts. The training split digest covers
`manifest.json` and `meta/info.json`. The base digest covers `config.json`. Media, rows and weight
files are outside these digests. A sample file belongs to the split used to produce it.

Each checkpoint declares the action contract and source, inference mode, rate, views, robot type,
instruction settings and dataset. The trainer writes the contract before updating `last`.

## Policy protocol

The [server](server.py) warms the model with three black RGB views and a zero state before opening
the socket and `/healthz`. Each connection starts a new episode and resets model state. The server
handles one episode at a time through the OpenPI client and MessagePack.

| Message | Fields |
| --- | --- |
| Metadata | Checkpoint contract plus `protocol`, `model`, `chunk_size` and `n_action_steps` |
| Request | `observation.images.<view>` (uint8 HWC RGB), `observation.state`, `task`, optional `sampling_seed` |
| Response | `actions` with shape (steps, 7), six angles in radians and total jaw opening in metres |

For `servo_command`, label zero was already sent at observation time. The server removes it once,
leaving nine π0.5 steps or seven LaWAM steps. For `policy_target`, the server keeps label zero.
The source dataset determines the timing of a policy request.

The [client](../src/policy/model.py) schedules the first four waypoints by default.
`serve --execute-steps` selects the execution horizon. The command active at observation time is
the interpolation origin. The first prediction is due one model period later. At 10 Hz,
four waypoints span 400 ms. The servo keeps running during inference. A reply arriving after
its execution window is skipped. The next request uses a fresh observation.

Scheduled execution requires `chunk` mode. A `select_action` server returns one step from its
own queue per request via `predict(row)`. The chunk alignment above applies only to chunk replies.

## Station entry

The following command can enable and move the arm.
Use only after station commissioning, with an operator, an unobstructed workspace and a hardware stop.
Start the camera workers and a trusted local checkpoint server separately. Test with the mock arm first.

```bash
python -m scripts.bench.run_policy --arm real --images cameras --confirm-clear --task "Hold position."
```

The task text is model input, never a stop command. The client checks the three camera caches, chunk mode,
`piper_x` robot type, view names, action source, units and rate before opening CAN. A simulated checkpoint
is refused. After enable, the policy observes actual encoder angles in radians and jaw width in metres.
There is no automatic move to the mock ready pose. Stale observations end the run. A latched fault ends
the model session on the next control read. Ctrl-C exits the application.

## Validation

```bash
MUJOCO_GL=egl python -m pytest tests/test_bench.py
```

A two-GPU smoke test used 96 synthetic frames, one optimizer update per model, checkpoint reload
and six predictions per connection against rendered mock-arm observations.
See [inference measurements](../docs/MEASUREMENTS.md) for timings. This checks data and policy
interfaces. It provides no estimate of task success or training convergence.
