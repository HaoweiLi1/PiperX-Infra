# PiperX-Infra agent guide

For every contributor and coding agent in this checkout. The current user request comes first, then this guide and
the code as they are now. Assumptions carried over from earlier sessions, saved notes or other projects are leads
to check against them. Use a skill when it helps or when the user's instructions call for it.

## Scope and authorization

- Own an authorized change from approach to checked result, without asking again for each step. Make the smallest
  correct change; do not substitute an alternative or add features. Settle routine choices yourself. Ask one precise
  question only when the request, the code and the READMEs leave open something that would change the scope, a
  contract, a limit, recorded data or hardware.
- Analysis, review and research alone authorize no edits.
- This is the infrastructure of one PiPER-X station: the control base, data collection and the bench. Tasks, task
  simulation, evaluation and API models are out of scope unless asked for. The owner defines tasks and success
  criteria. The repository names and depends on no other repository besides the third-party sources of `external/`.
- The real-arm code stays complete and readable but is not deployed for now: do not start a real-arm entry
  (`--arm real`, `scripts/station.sh`) unless the owner asks for it in that conversation.
- Ask before moving the arm, starting or stopping services, starting a training run, deleting or moving data or
  weights, pushing, or creating a branch, worktree or top-level directory. Never interrupt a running physical task;
  before restarting a service confirm that no task, teaching or calibration is active.
- State a safety concern once for the same action and risk.

## Shared working tree

- One checkout, one branch (`main`), possibly several agents. Read `git status` first and say which files you will
  change.
- Never change, revert or stage work you did not make. Never force-push, reset, stash or clean.

## Structure

- The [project map](README.md#structure) says what belongs where. Read it and the owning directory's README before
  editing a layer. New root files or top-level folders need approval.
- `src`, `data_collection` and `bench` never import `scripts`, `tests` or `webpage`. `src` imports neither
  application library, and those two do not import each other: they meet at the dataset layout, the checkpoint
  contract file and the policy protocol. `webpage` may import `src` and `data_collection.client`.
- Whatever decides what the arm does is a `Policy` that returns an `Action` (`src/robot/arm.py`). Only `src/robot`
  sends to an arm or talks to CAN, with one writer per CAN interface. Rate limits, collision checks and holds live
  there once, for the real and the simulated arm. A policy may clip its own output to the range an `Action` allows.
- Contracts, schemas, files and functions carry no version in their names (`v1`, `_new`, `_old`). A change replaces
  the old form in the same commit.
- Paths come from `src.utils.paths`, settings from `src.utils.config.load`. Tunable parameters, ports, data names
  and calibration profiles live in `config/`; each key has a reader and each quantity a unit.
- Importing a module starts no process, thread, device or page. Never modify `sys.path`.
- One Conda environment, `piperx-infra`; create no others. There is no ROS.
- Third-party source stays unmodified in `external/` apart from the patches recorded in `external/sources.json`.
  An unknown revision is recorded as unknown. Keep licenses intact.
- Each fact has one README, in Chinese where useful, and READMEs describe the present only. Measurements that justify
  a limit go to `docs/MEASUREMENTS.md` with their date. No archive folder, no HISTORY, HANDOFF, TODO or notes files.

## Extending the station

- Reuse the current entry and contracts when only the model or sensor changes
  ([where each component connects](README.md#extension-points)). Other projects connect through the policy protocol or
  LeRobot datasets; never import from another checkout.
- The [interfaces](README.md#validation) are judged on their own, not by a downstream project, a trained model or the
  real arm. Report mock control, rendering, data round trips, training and hardware as separate results.
- Try a new policy on the simulated arm first: rendered observations for the closed loop, camera caches for camera
  integration, black frames only for the protocol.
- Synthetic tests write to temporary directories and local diagnostics to `logs/<component>/`. Keep generated output,
  scratch scripts and work reports out of the root and source folders.
- Document a new public interface in the owning README, with units, paths and a runnable example.

## Data and weights

- One layout everywhere: LeRobot v3.0 datasets with the names of `src/utils/dataset.py`. The frame rate of a source
  comes from its own metadata.
- Datasets and weights live on the data drive under `~/hdd1/PiperX-Infra/`, reached through the ignored root links
  `datasets` and `weights`. Check the mount (`findmnt -T ~/hdd1`) before writing. There is no local fallback.
- `datasets/original/` only gains episodes. Recorded episodes and external recordings are never edited, and derived
  data goes to `datasets/refined/<name>/` with a manifest of its source, rates, stride and episode mapping.
- Declare at export whether `action` holds the command the servo sent or a policy target, and keep that through the
  checkpoint. Never relabel a requested target as an applied command.
- Every checkpoint keeps its provenance and contract file, and is not deleted while a result names it.
- People label the appropriate response; an episode's label is the task text given when it is recorded. A finished
  motion, a contact estimate and a person's confirmed receipt are separate facts.
- Split by recorded episode, with no dev split. Never select settings or checkpoints on the test split.

## Code

- A check, fallback, abstraction, dependency, file or test needs a demonstrated failure, a contract or a concrete
  need. A failure counts when it happened on the station or was reproduced by running the real code, synthetic input
  included. A check of a contract or of a safety behaviour in the root README stands without one. Remove a check only
  after showing that its reason no longer holds.
- Beyond that, no defensive programming: validate input once, where it enters, and let other errors surface. Do not
  answer a problem that might occur with rules or with several sets of parameters.
- Reuse project code, installed packages, then the standard library. Use mature packages for planning, kinematics and
  training (TOPP-RA, MuJoCo, LeRobot). One implementation per operation; a change removes what it makes obsolete.
- Simplifying preserves observable behaviour, error propagation and measured protections.
- Joint position limits come from the URDF; speed and acceleration limits are stated once in `config/` and change only
  with tracking evidence from the arm. Speed profiles are fractions of the limits and may be tuned on request.
- Taught poses keep raw encoder joints and the calibration they were taught under. Never edit them to fit a
  calibration change.
- Change a bench recipe value only on request, with the reason beside it in `config/bench.yaml`.
- English for code, comments, configuration, commit messages and page text. Four spaces, double quotes, at most 120
  columns, unit suffixes (`duration_s`), `UPPER_CASE` constants. Modules and scripts open with purpose, inputs,
  outputs and units. Comments give reasons only.

## Checking claims

- Before a conclusion changes code, data or a limit, read the code that runs and look for a counterexample. A document,
  or a test that does not exercise the claim, is no evidence.
- Reproduce a defect before fixing it and rerun the same check afterwards. Never adjust the check to the result.
- Say what remains unknown (the arm, cameras, training) and what would settle it.

## Tests and delivery

Tests cover interface contracts, safety behaviours and fixed regressions, on synthetic data. Keep test hooks out of
product code and never weaken an assertion to make code pass.

```bash
python -m pytest tests/test_bench.py -k "schedule"     # while editing
python -m pytest tests/test_bench.py                   # the test file of each affected part, before a commit
python -m ruff check <changed files>
git diff --cached --check                              # before every commit
```

No repository-wide pytest or ruff run. Review status and diff, stage only your own paths and commit once per feature,
however large; only a pure move of code gets its own commit, before the feature. Commit with the identity of the local
git configuration and end the message with a `Co-Authored-By` line for the tool and model that wrote it. Lead a report
with the outcome; separate what was verified (with the command), inferred and unknown, and name the checks not run.
