# Portable entry points

Run commands from `training/`. The installation instructions and four preflight/train command sequences are in `README.md`. Set interpreter locations explicitly when they differ from the documented Windows virtual environments:

```powershell
$env:WHEELLEG_PHYSICS_PYTHON = (Resolve-Path 'wheelleg_dreamwaq/.venv/Scripts/python.exe').Path
$env:WHEELLEG_LEARNER_PYTHON = (Resolve-Path 'dreamwaq_supermimic_official/.venv/Scripts/python.exe').Path
$env:WHEELLEG_MUJOCO_PYTHON = (Resolve-Path 'wheelleg_dreamwaq/sim2sim/mujoco/.venv/Scripts/python.exe').Path
$physics = $env:WHEELLEG_PHYSICS_PYTHON
$learner = $env:WHEELLEG_LEARNER_PYTHON
```

On Linux use each environment's `bin/python`. `runtime.json` can instead supply `physics_python`, `learner_python`, and `mujoco_python`; `WHEELLEG_RUNTIME_CONFIG` selects another runtime file. Relative configuration paths start at `training/`; process environment overrides the runtime JSON's interpreter fields. Missing explicitly selected interpreters fail.

Prepare new four-way configurations without starting physics or training:

```powershell
& $learner -B -m university_reproduction.common.run --prepare --output results/configs/walking --num-envs 8192 --updates 1000 --seed 42 --save-interval 25
& $physics -B -m university_reproduction.recovery.run --prepare --output results/configs/recovery --num-envs 8192 --updates 1000 --seed 42 --save-interval 25
& $learner -B tools/inspect_configs.py --walking results/configs/walking --recovery results/configs/recovery
```

Use new output directories. These configurations describe the current published source, including its path adaptation. They do not claim to recreate the unavailable exact historical Fudan recovery V1 source. Do not train directly from provenance configurations: their SHA identities describe the original source.

Frozen four-policy source and single-case plan checks:

```powershell
& $physics -B -m university_reproduction.evaluation.sources --output results/frozen_sources.json
& $physics -B -m university_reproduction.evaluation.run --prepare-only --case fudan_walking --no-video --output results/plans/fudan_walking
& $physics -B -m university_reproduction.evaluation.run --prepare-only --case scut_walking_pgs --no-video --output results/plans/scut_walking
& $physics -B -m university_reproduction.evaluation.run --prepare-only --case fudan_recovery --no-video --output results/plans/fudan_recovery
& $physics -B -m university_reproduction.evaluation.run --prepare-only --case scut_recovery_tgs --no-video --output results/plans/scut_recovery
```

Remove `--prepare-only` to run Isaac evaluation. Additional cases are `scut_walking_tgs`, `fudan_switch`, and `scut_switch_tgs`. `--num-envs` must be a positive multiple of eight, at least eight. A selected case, changed sample count, or omitted videos produces `SelectedPolicyEvaluationReportV1`; it never receives the original complete-delivery qualification. The original complete delivery still requires all seven 128-instance quantitative cases and six independent video sessions. Diagnostic evaluation switch gates use simulation truth; the deployed IMU/encoder sensor controller is a separate component.

The copied real 128-instance paired sessions contain initial states, randomized parameter readbacks, and original completion summaries, rather than a new simulated trajectory. Prepare MuJoCo and full closed-chain replay plans:

```powershell
& $learner -B -m mujoco_sim2sim.run --prepare-only --output results/plans/mujoco
& $learner -B -m fudan_closed_chain_replay.run --prepare-only --output results/plans/closed_chain
```

Remove `--prepare-only` to execute the corresponding simulator workers. These workers select the physics/MuJoCo interpreters above. `paired_isaac_evaluation` and `mujoco_geometry` in the runtime JSON can point to other complete, SHA-verifiable paired inputs. The default paired archive is `archives/wheel_leg_rl_runs/four_policy_evaluation_20261126_b`; the default cooked geometry is `outputs/mujoco_geometry_20261126`.

MuJoCo geometry conversion also needs official USD Python libraries. If its Python cannot find a unique installed Isaac USD extension, set `WHEELLEG_USD_LIBRARIES` to the installed official extension directory containing `pxr/Usd`. The loader rejects missing or ambiguous libraries; no USD runtime is bundled here.

`provenance/evaluation_inputs` preserves the original source envelopes and completion/failure evidence. Only required original evaluation files and the four final weights are read and SHA-verified. The 39 original intermediate-weight references remain in the unmodified historical metadata and in an explicit unshipped-reference list; their weight files are not included and no complete training-output closure is claimed. `provenance/export_inputs` is a separate minimal package reconstructed for strict firmware export. Do not interchange the two indices.

The runtime JSON can override `evaluation_sources` and `evaluation_artifact_locations` for another package using the same frozen-history schema and role/identity contract. This frozen evaluator intentionally checks the four specific historical final models. New training checkpoints are exported through `tools/export_firmware.py --request`; they must not be renamed into the frozen evaluation package.

All SHA gates remain active. Original E:/R: locations inside historical records are retained as provenance and translated only when a runtime consumer opens a copied resource. No network weights, ONNX tensors, PACE coefficients, gains, reward terms, or physics constants are changed by this relocation.
