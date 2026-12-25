# Submission image build and check scripts

These scripts were used to build the OpenLET Docker submission package around the LeTools-Learning policy server. They are included as engineering references; model weights, the conda-pack environment, Docker images, and image tar/zip files are not committed.

| File | Purpose |
|---|---|
| `Dockerfile` | Image build recipe based on the official ROS/LeTools runtime. |
| `package_openlet.sh` | Build wrapper: checks, runtime export, conda-pack, `docker build`, export. Replace all `/path/to/...` defaults with local paths. |
| `check_submission.py` | Checks submission zip layout and runs a Docker-based evaluation smoke test. |
| `run_with_gpu.template.sh` | Launcher template; fill `@IMAGE_NAME@` and `@CONTAINER_NAME@`. |
| `openlet/entrypoint.sh`, `patch_runtime.py`, `profile.sh` | Container startup hooks and runtime path shims. |
| `.dockerignore` | Build-context exclusions. |

The archived 10k LoRA artifact is an unmerged PEFT DCP; `patches/merge_lora_export.py` must be run before putting adapted weights into this submission image. No post-LoRA image or simulator score is claimed in this repository.
