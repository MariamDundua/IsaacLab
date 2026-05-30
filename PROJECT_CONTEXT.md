# Project Context

## Goal
Build a Franka Panda eye-in-hand manipulation project in Isaac Lab. Phase 1 is a robust manipulation baseline. Phase 2 is a vision-based policy that removes privileged object pose from policy observations.

## Current Status
- Baseline task works: `Isaac-Lift-Cube-Franka-v0`.
- Best known run: `2026-05-25_06-44-16`.
- Best known checkpoint: `model_1499.pt`.
- Observed behavior: robot lifts cube reliably in the baseline setup.

## What Worked
- Using the stock Lift task as the starting point produced stable and repeatable behavior.
- Keeping the setup simple helped isolate training quality and checkpoint selection.

## What Failed / Deprioritized
- Custom `ball_track` + OSC reward shaping produced unstable or unnatural behavior and poor visual quality.
- This direction is deprioritized until a stronger baseline and cleaner task formulation are in place.

## Current Strategy
1. Keep Lift as the baseline reference.
2. Create a Lift-based custom variant (code-level changes first).
3. Add camera observations (eye-in-hand) in Phase 2.
4. Gradually remove privileged object pose inputs from policy observations.

## Custom Tasks (registered)
All custom code lives in:
`source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/config/franka/custom_env_cfg.py`
and is registered in the sibling `__init__.py`.

| Task ID | Config class | Observations | Purpose |
| --- | --- | --- | --- |
| `Isaac-Lift-Cube-Franka-Custom-v0` | `FrankaCubeLiftCustomEnvCfg` | baseline (unchanged) + wrist cam in scene | Parity check; camera renders but is not used by policy |
| `Isaac-Lift-Cube-Franka-Camera-v0` | `FrankaCubeLiftCameraEnvCfg` | proprio + privileged object pose + wrist-cam features | Validate vision pipeline trains while privileged signal still present |
| `Isaac-Lift-Cube-Franka-Vision-v0` | `FrankaCubeLiftVisionEnvCfg` | proprio + wrist-cam features (NO privileged object pose) | Phase 2 goal: vision-based policy |

Each task has a matching `-Play-v0` variant (50 envs, no corruption).

### Design notes
- Eye-in-hand camera is mounted on `panda_hand` (offset copied from the official Franka stack visuomotor task).
- Image features use a frozen pre-trained encoder (`mdp.image_features`, ResNet18). It outputs a flat feature vector that concatenates with proprioception, so the existing MLP PPO config (`LiftCubePPORunnerCfg`) works without network changes.
- The goal-pose command (`target_object_position`) is kept in all variants because it is the task specification, not privileged perception.

## Environment Constraint (IMPORTANT)
- Isaac Sim / Isaac Lab does NOT run on macOS. Code can be edited on the Mac, but all training/play/testing must run on a Linux machine with an NVIDIA GPU (the rented instance).
- Symptom on Mac: `ModuleNotFoundError: No module named 'isaaclab'` — expected, not a bug.

## Immediate Next Steps (run on Linux GPU instance)
1. Parity check: `Isaac-Lift-Cube-Franka-Custom-v0` should train identically to the stock baseline.
2. Pipeline check: train `Isaac-Lift-Cube-Franka-Camera-v0` (with `--enable_cameras`) and confirm it learns.
3. Phase 2 goal: train `Isaac-Lift-Cube-Franka-Vision-v0` and compare lift success vs. the camera/baseline variants.
4. If vision training is weak, consider: larger camera resolution, a different encoder (e.g. `theia-tiny-...`), or longer training.

## Training Commands
```bash
# Baseline (reference)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Lift-Cube-Franka-v0 --headless --max_iterations=1500

# Custom parity (camera in scene, behavior unchanged)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Lift-Cube-Franka-Custom-v0 --headless --max_iterations=1500

# Camera + privileged (validate vision pipeline) - NOTE: --enable_cameras
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Lift-Cube-Franka-Camera-v0 --headless --enable_cameras --max_iterations=1500

# Vision-only (Phase 2 goal) - NOTE: --enable_cameras
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Lift-Cube-Franka-Vision-v0 --headless --enable_cameras --max_iterations=1500
```

## Notes for Next Agent
- Do not restart from `ball_track` as the primary path right now.
- Treat `Isaac-Lift-Cube-Franka-v0` + `model_1499.pt` as the current anchor point.
- Prefer incremental changes and verify behavior after each change.
- Camera tasks REQUIRE the `--enable_cameras` flag or the camera data will be empty.
- The custom tasks were authored on macOS and have NOT yet been runtime-tested; expect to need minor fixes when first run on the GPU instance (e.g. encoder model download, camera flag, memory tuning).
