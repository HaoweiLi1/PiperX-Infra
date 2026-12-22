# SocialArm agent guide

Current user instructions take precedence. Make the smallest correct change and preserve unrelated edits.
These conventions apply to every contributor and coding agent working in this checkout.

Each check, fallback, abstraction, dependency, file or test needs a demonstrated failure, a contract or a
concrete need.

## Scope and authorization

- Analysis, review and research alone authorize no edits. Implement only what was asked; do not substitute an
  alternative or add features. Ask one precise question and wait if scope or intent is unclear. Once a phase
  or task is authorized, carry it out without asking again for each step.
- The repository is the infrastructure of one PiPER-X station, on which the owner's projects build. It has
  three parts: the control base, real data collection, and the bench (fine-tuning and serving pi0.5 and
  LaWAM). It is independent of every other repository: it names none and depends on none besides the
  third-party sources of `external/`. Task simulation, evaluation, API models and tasks are out of scope;
  add one only when asked. The owner defines tasks and success criteria.
- The real-arm code stays complete and readable, but it is not deployed for now: do not start a real-arm
  entry (`--arm real`, `scripts/station.sh`) unless the owner asks for it in that conversation.
- Ask before moving the arm, starting or stopping services, starting a training run, deleting or moving data
  or weights, pushing, or creating a branch, worktree or top-level directory. Never interrupt a running
  physical task; before restarting a service confirm that no task, teaching or calibration is active.
- State a safety concern once for the same action and risk.

## Shared working tree

- One checkout, one branch (`main`). Several agents may work in it. Read `git status` first.
- Say which files you will change before you start. Never change, revert or stage work you did not make.
  Never force-push, reset, stash or clean.

## Structure

| Allowed path | Responsibility |
| --- | --- |
| `src/` | The control base, imported as `src.*`: `robot`, `teleop`, `policy`, `camera`, `utils` |
| `data_collection/`, `bench/` | The libraries of the two applications, imported as `data_collection.*` and `bench.*` |
| `scripts/` | CLI workflows, run as `python -m scripts.<group>.<name>` from the root, and `station.sh` |
| `tests/` | Contract, safety and regression tests, one `test_<part>.py` per part |
| `config/` | Parameters, ports and calibration profiles that code reads |
| `webpage/` | The station page and the headset page |
| `install/` | The environment, setup, source checkout with patches, base-weight download |
| `docs/` | `MEASUREMENTS.md`: dated measurements from the arm, the evidence for the limits |
| `external/` | Tracked manifest, vendored arm and camera sources, ignored checkouts |
| `datasets/`, `weights/` | Ignored links to `~/hdd1/SocialArm/datasets` and `~/hdd1/SocialArm/weights` |
| `logs/` | Ignored run outputs, diagnostics and runtime state |

- Root files are `README.md`, `AGENTS.md`, `.gitignore` and `pyproject.toml`. Extend the root or the table
  only with approval.
- Read the [project map](README.md#结构) and the owning directory's README before editing that layer.
- Imports: `src`, `data_collection` and `bench` never import `scripts`, `tests` or `webpage`. `src` imports
  neither application library, and `data_collection` and `bench` do not import each other; they meet at the
  dataset layout, the checkpoint contract file and the policy protocol. `webpage` may call `src` and
  the recorder's client (`data_collection.client`).
- Three layers. Applications are the entries in `scripts/`. The policy layer makes everything that decides
  what the arm does a `Policy` that returns an `Action` (`src/robot/arm.py`): `src/teleop` for the leader arm
  and Quest 3, `src/policy` for a served model, the planner for planned paths. The control layer below it
  (`src/robot`: control process, servo, arm driver) is the same for all of them, on the real arm and on the
  simulated one; nothing above it sends to an arm, and no limit or protection is written above it.
- The three contracts have names: `socialarm-arm` (`Policy`, `Action`, `Arm`), `socialarm-policy` (the
  observation and what a policy server declares) and `socialarm-servo` (telemetry). No name of a contract,
  schema, file or function carries a version (`v1`, `_new`, `_old`): a change replaces the old form in the
  same commit, and git history holds what it was.
- Only `src/robot` talks to CAN, and one program writes to a CAN interface at a time.
- Resolve paths through `src.utils.paths`. Read settings with `src.utils.config.load`. Tunable parameters,
  ports and data names live in `config/`, not in code; each key has a reader and each quantity a unit.
- Importing a module starts no process, thread, device or page. Never modify `sys.path`.
- One Conda environment, `socialarm`. Create no others. There is no ROS.
- Third-party source lives in `external/` on the local disk with its origin and revision in
  `external/sources.json`, unmodified apart from patch files recorded there. An unknown revision is recorded as
  unknown, never guessed. Keep licenses intact.
- Give each fact one README, in Chinese where useful. The READMEs describe the present only; what was
  removed is in git history and in no document. A measurement that justifies a limit goes to
  `docs/MEASUREMENTS.md` with its date. No archive folder, no HISTORY, HANDOFF, TODO or notes files.

## Extending the station

- Start from one complete path through the station. Identify the input, policy, action, observation and saved
  artifact before adding code. Reuse the current entry and contracts when only the model or sensor changes.
  Keep task logic and simulator dependencies outside this checkout. Exchange observations, actions or LeRobot
  datasets across that boundary. Never point imports at another checkout.
- Exercise a new policy on the simulated arm first. Use rendered observations for closed-loop checks, camera
  caches for sensor integration and black frames only for protocol tests. Keep the same control process and
  servo for hardware. Report mock control, rendering, data round trips, training and hardware results separately.
- Before writing, identify the owning path in the table. Use temporary directories for synthetic tests,
  `logs/<component>/` for local diagnostics, and the data drive for persistent datasets and weights. Keep
  generated output, scratch scripts and work reports out of the root and source folders. Update the owning
  README for a new public interface, including units, input and output paths and a runnable example.

## Data and weights

- One data layout everywhere: LeRobot datasets (format v3.0) with the views, state and action of
  `src/utils/dataset.py`. Recording, export, training and the policy server use these names; do not add
  another format or another set of names.
- All datasets and weights live under `~/hdd1/SocialArm/`, outside Git, reached through the root links
  `datasets` and `weights` and in code through `src.utils.paths`. Verify the mount (`findmnt -T ~/hdd1`)
  before writing. No data folder inside the checkout and no local fallback: without the drive, programs fail
  on the missing path.
- `datasets/original/` holds recordings: the LeRobot datasets `real` and `simulated`; the recorder only
  appends episodes. Recorded episodes are never edited, and nothing derived is written there.
- Keep external recordings read-only. Use the source metadata for FPS. A policy target and the command
  actually sent by the servo can differ. Declare which one `action` contains at export and keep that fact
  through the checkpoint. Never relabel a requested target as an applied command.
- `datasets/refined/<name>/` holds one export with `train/`, optional `test/`, `manifest.json` and optional
  `train_starts.npz`. Record the source, rates, stride and episode mapping in the manifest.
- `weights/` holds one folder per base model with its `source.json` (repository and revision), the download
  cache `huggingface/`, and `finetuned/<model>/<run>/` with the run's provenance and a contract file in every
  checkpoint. Checkpoints are not deleted while a result names them.
- A file that code reads as a setting (a calibration profile) lives in `config/`, not in the datasets.
- People label what counts as the appropriate response. An episode's label is its task text, given when it
  is recorded. A finished motion, a contact estimate and a person's confirmed receipt are three separate
  facts; record them separately.
- A training set splits by recorded episode and has no dev split. Settings and checkpoints are not selected
  on the test split.

## Code

- Simplify by removing duplicate work and redundant boundaries. Preserve the observable behavior, error
  propagation and measured protections. Compare equivalent inputs before and after, and separate application
  code from tests, documentation and vendored code when reporting size or speed changes.
- Reuse project code, installed packages and the standard library in that order. One implementation per
  operation. A change removes what it makes obsolete: callers, settings, tests, documents.
- No defensive programming. Validate external input and interface contracts once, where data enters. Beyond
  that add no check, fallback, retry, default, compatibility branch or broad `except` unless it prevents a
  failure that was observed or it is a safety behaviour listed in the root README. Let other errors surface.
  Do not answer a problem that might occur with rules or with several sets of parameters.
- Use mature packages for planning, kinematics and training (TOPP-RA, MuJoCo, LeRobot) before writing an
  algorithm by hand.
- Joint position limits come from the URDF; speed and acceleration limits are stated once in `config/`.
  Change a limit only with tracking evidence from the arm. Speed profiles are fractions of the limits and
  may be tuned on request.
- Taught poses store raw encoder joints with the calibration they were taught under. Never edit taught data
  to fit a calibration change.
- The bench recipes are the ones that were run; change a recipe value only on request and record the reason
  beside the value in `config/bench.yaml`.
- English for code, comments, configuration, commit messages and page text. Four spaces, double quotes, at
  most 120 columns, unit suffixes (`duration_s`) and `UPPER_CASE` constants. Every script and module opens
  with purpose, inputs, outputs and units. Comments give reasons only.
- Commit a pure move of code on its own, before the feature that changes its behaviour.

## Checking claims

For conclusions that would change code, data, a limit or a decision, your own and those of others:

- Challenge the assumption: read the code that runs and look for a counterexample. A document, or a test that
  does not exercise the claim, is no evidence.
- Reproduce a finding before fixing it, then run the same check again. Never adjust the check to the result.
- State what remains unknown (the arm, cameras, training) and what would settle it. A review reports this; it
  does not authorize editing documents.

## Tests and delivery

Add `test_*` functions only for interface contracts, safety behaviours and fixed regressions, on synthetic
data in temporary directories. Keep test hooks out of product code and never weaken an assertion to make code
pass.

```bash
python -m pytest tests/test_bench.py -k "schedule"     # while editing
python -m pytest tests/test_bench.py                   # each affected file before a commit
python -m ruff check <changed files>
git diff --cached --check                              # before every commit
```

Do not run the whole test suite or ruff over the whole repository. Review status and diff, stage owned paths
only, and commit once per feature: all the changes of one large feature go into one commit, not one commit per
step; only a pure move that precedes it is separate. Author and committer are the owner of the agent account
that made the change, as set in the local git configuration. The message ends with the tool and
model that wrote it, for example `Co-Authored-By: Codex (gpt-6.1-terra) <noreply@openai.com>`.
Lead a report with the outcome; separate what was verified (with the command), what is inferred and what is
unknown, and name the checks that were not run.
