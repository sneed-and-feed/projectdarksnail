# DarkSnail GCP GPU Runner (`Cloud Run Jobs` & `Spot GCE VMs`)

Headless GPU execution harness for DarkSnail Jupyter notebooks (including [`notebooks/darksnail_v08_best_of_k_click_colab.ipynb`](../../notebooks/darksnail_v08_best_of_k_click_colab.ipynb) and archived [`v0.7.0`](../../notebooks/darksnail_v07_falsification_click_colab.ipynb) / [`v0.6.0`](../../notebooks/darksnail_v06_macro_causal_colab.ipynb) suites) on Google Cloud Platform (GCP), engineered to run `google/gemma-4-31B-it` (`bfloat16`, ~62 GiB weights) cleanly on **Cloud Run `1x NVIDIA RTX PRO 6000 (96 GiB)`** with zero `tmpfs` overflow.

> [!IMPORTANT]
> **Pre-Flight Checks Before Running Any Command Below**
> 1. Replace every placeholder (`<PROJECT_ID>`, `<PROJECT_NUMBER>`, `<REGION>`, `<ZONE>`, `<BUCKET>`, `<PHASE1_RUN>`, `<HF_TOKEN>`) in local untracked copies only. **Never commit real GCP project IDs, project numbers, bucket names, service account emails, or tokens into git.**
> 2. **Check & Request GPU Quota First:** Fresh GCP accounts frequently start with `0` quota for `NVIDIA RTX PRO 6000` (Cloud Run GPU / `g4`) and `NVIDIA A100 80GB` (`a2-ultragpu-1g`). Confirm non-zero quota in your target `<REGION>` under **GCP Console → IAM & Admin → Quotas & System Limits**.
> 3. **Validate CLI Flags Locally:** Always run `--dry-run` locally on CPU before building or launching a GPU job.

---

## Architecture & Container Hygiene

- **Zero Baked Model Weights:** `Dockerfile` installs only CUDA 12.8 tooling, PyTorch (`cu128` for Blackwell `sm_120` / Hopper / Ampere), Transformers, Papermill, `nbconvert`, `google-cloud-storage`, `arc-agi`, `arcengine`, and the minimal Rust toolchain for `rust/darksnail_sparse_rs`.
- **Headless Runner (`run_headless_notebook.py`):**
  - Accepts `--model-dir /mnt/models/gemma-4-31B-it` (sets `MODEL_PATH`, `DARKSNAIL_BACKBONE`, and `HF_HUB_OFFLINE=1` so the notebook streams directly from GCS FUSE without touching HuggingFace Hub or local `tmpfs`).
  - Accepts **`--params-json '{"KEY":val,...}'`** (merged before repeatable `--param KEY=VALUE` overrides). **Always prefer `--params-json` on Cloud Run Jobs**: passing multiple `--param` entries inside `gcloud run jobs create --args="--param,A,--param,B"` fails with `ERROR: argument --args: "--param" cannot be specified multiple times`.
  - Runs the notebook via `papermill`, writes `runner_receipt_<stamp>.json` + the executed `.ipynb` (and optional `--export-html`), and uploads all receipts/plots/ZIPs to `--gcs-upload gs://<BUCKET>/...` even if a late cell fails.
  - Supports `--dry-run` on CPU to validate notebook JSON, parsed parameters, and resolved paths before spending GPU credits.

---

## Step 1: Cached Cloud Build via Declarative Templates (`cloudbuild.template.yaml` & `gcloudignore.template`)

Using Cloud Build with `--cache-from` and `gcloudignore.template` keeps upload context lean (~62 MiB, preserving `checkpoints/jepa_v04/` while excluding `.git/`, `.venv/`, `.lake/`, Rust `target/`, and historical `results/`) for ~4-minute rebuilds:

```bash
export PROJECT_ID="<PROJECT_ID>"
export REGION="<REGION>"
export REPO="darksnail-gpu"

gcloud config set project "${PROJECT_ID}"

# One-time Artifact Registry setup
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker \
  --location="${REGION}"

# Copy templates to untracked local files and substitute placeholders
sed -e "s|<PROJECT_ID>|${PROJECT_ID}|g" \
    -e "s|<REGION>|${REGION}|g" \
    scripts/gcp_gpu_runner/cloudbuild.template.yaml > /tmp/cloudbuild.local.yaml

# Submit 2-step cached Docker build (E2_HIGHCPU_8, CLOUD_LOGGING_ONLY)
gcloud builds submit \
  --config=/tmp/cloudbuild.local.yaml \
  --ignore-file=scripts/gcp_gpu_runner/gcloudignore.template \
  .
```

---

## Step 2: Declarative Cloud Run Two-Phase Execution (`1x RTX PRO 6000 96 GiB`) + GCS FUSE `/mnt/models`

### Why GCS FUSE & Two-Phase Splits Are Mandatory on Cloud Run Jobs

1. **Zero `tmpfs` Overflow (`tmpfs_delta < 64 MiB`):** Cloud Run's writable container filesystem is an in-memory `tmpfs` shared with RAM. Downloading `google/gemma-4-31B-it` (`~62 GiB` in `bfloat16`) into `/tmp` or `~/.cache/huggingface` will immediately OOM-kill the job. Mounting a regional GCS bucket read-only at `/mnt/models` via `gcsfuse.run.googleapis.com` streams shards straight into the RTX PRO 6000's 96 GiB VRAM with `< 64 MiB` `tmpfs` delta.
2. **Two-Phase Checkpoint Reuse & Output Isolation:**
   - **Phase 1 (`job_v08_phase1.template.yaml`, or `job_v07_phase1.template.yaml`):** Runs **only** 8-family Goal-DSL `Stiefel-LoRA` training (`RUN_GOAL_LORA_TRAIN=true`, `RUN_EVAL_ARMS=false`, `ALLOW_GATE3_OVERRIDE=0`), enforces convergence checks, and archives the `.safetensors` adapter + `SHA256SUMS.txt` + sanitized receipts to `gs://<BUCKET>/darksnail-runs/v08-phase1`.
   - **Phase 2 (`job_v08_phase2.template.yaml`, or `job_v07_phase2.template.yaml`):** Reuses the verified Phase-1 checkpoint directly from read-only GCS FUSE (`/mnt/models/darksnail-runs/<PHASE1_RUN>/...safetensors`, `RUN_GOAL_LORA_TRAIN=false`, `RUN_EVAL_ARMS=true`) and writes the 4-arm 25-game / 183-level ablation receipts to a **dedicated** prefix (`gs://<BUCKET>/darksnail-runs/v08-phase2`) so Phase-1 artifacts are never overwritten.
   - `run_headless_notebook.py` automatically scrubs concrete GCS bucket URIs to `gs://<BUCKET>/...` inside written `runner_receipt_*.json` artifacts while uploading to the real `--gcs-upload` destination at runtime.

### 2.1 Stage `google/gemma-4-31B-it` Once into a Regional GCS Bucket

Stage weights in the **same `<REGION>`** as your Cloud Run Job for zero cross-region egress charges:

```bash
export BUCKET="<BUCKET>"

gcloud storage buckets create "gs://${BUCKET}" \
  --location="${REGION}" \
  --uniform-bucket-level-access

python3 -c '
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="google/gemma-4-31B-it",
    local_dir="/tmp/gemma-4-31B-it",
    token=os.environ["HF_TOKEN"],
)
'
gcloud storage cp --recursive /tmp/gemma-4-31B-it "gs://${BUCKET}/gemma-4-31B-it"
```

### 2.2 Deploy & Launch Phase 1 (8-Family Goal-LoRA Training + Gate 3)

Use `gcloud run jobs replace` with the declarative `apiVersion: run.googleapis.com/v1` YAML templates (avoiding CLI `--args` duplicate `--param` traps and explicitly pinning `gpu-zonal-redundancy-disabled: 'true'`, `cpu: '20'`, `memory: 80Gi`, `nvidia-rtx-pro-6000`, `maxRetries: 0`, `timeoutSeconds: '10800'`):

```bash
export PROJECT_NUMBER="<PROJECT_NUMBER>"

sed -e "s|<PROJECT_ID>|${PROJECT_ID}|g" \
    -e "s|<PROJECT_NUMBER>|${PROJECT_NUMBER}|g" \
    -e "s|<REGION>|${REGION}|g" \
    -e "s|<BUCKET>|${BUCKET}|g" \
    scripts/gcp_gpu_runner/job_v08_phase1.template.yaml > /tmp/job_v08_phase1.local.yaml

gcloud run jobs replace /tmp/job_v08_phase1.local.yaml --region="${REGION}"
gcloud run jobs execute darksnail-v08-phase1-lora --region="${REGION}" --async
```

### 2.3 Deploy & Launch Phase 2 (4-Arm Paired 25-Game Evaluation Reusing Phase-1 Adapter)

After verifying Phase-1 metrics in `gs://<BUCKET>/darksnail-runs/<PHASE1_RUN>/v08_goal_lora_train_receipt.json`, launch Phase 2:

```bash
export PHASE1_RUN="v08-phase1"   # exact GCS subfolder containing gemma4_arc3_v08_goal_dsl_stiefel_lora.safetensors

sed -e "s|<PROJECT_ID>|${PROJECT_ID}|g" \
    -e "s|<PROJECT_NUMBER>|${PROJECT_NUMBER}|g" \
    -e "s|<REGION>|${REGION}|g" \
    -e "s|<BUCKET>|${BUCKET}|g" \
    -e "s|<PHASE1_RUN>|${PHASE1_RUN}|g" \
    scripts/gcp_gpu_runner/job_v08_phase2.template.yaml > /tmp/job_v08_phase2.local.yaml

gcloud run jobs replace /tmp/job_v08_phase2.local.yaml --region="${REGION}"
gcloud run jobs execute darksnail-v08-phase2-eval --region="${REGION}" --async
```

> [!TIP]
> Ensure the Cloud Run Job's service account has `roles/storage.objectViewer` on `gs://<BUCKET>/gemma-4-31B-it/*` and `gs://<BUCKET>/darksnail-runs/*`, plus `roles/storage.objectAdmin` (or `objectCreator`) on `gs://<BUCKET>/darksnail-runs/*`.

---

## Local CPU Dry-Run Verification (`--params-json`)

Before submitting a Cloud Build or launching Cloud Run, verify the runner, `--params-json`, and notebook JSON locally on CPU:

```bash
python3 scripts/gcp_gpu_runner/run_headless_notebook.py \
  --notebook notebooks/darksnail_v08_best_of_k_click_colab.ipynb \
  --model-dir /mnt/models/gemma-4-31B-it \
  --output-dir results/gcp_dry_run_v08 \
  --gcs-upload "gs://<BUCKET>/darksnail-runs/v08-dry-run" \
  --params-json '{"SMOKE_TEST":false,"ARC3_SEED":0,"MAX_ACTIONS":1000,"RUN_GOAL_LORA_TRAIN":true,"RUN_EVAL_ARMS":false}' \
  --dry-run
```

---

## Alternative: Spot GCE VM (`a2-ultragpu-1g` A100-80GB or `g4` RTX PRO 6000) + Auto-Shutdown

If Cloud Run GPU quota is unavailable in your region, a Spot GCE VM with a 200 GB PD-SSD and a `trap 'sudo shutdown -h now' EXIT` wrapper remains supported:

```bash
export ZONE="<ZONE>"
export VM_NAME="darksnail-spot-gpu"

gcloud compute instances create "${VM_NAME}" \
  --zone="${ZONE}" \
  --machine-type=a2-ultragpu-1g \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --boot-disk-size=200GB \
  --boot-disk-type=pd-ssd \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --scopes=https://www.googleapis.com/auth/cloud-platform
```

Remember to delete the VM (`gcloud compute instances delete "${VM_NAME}" --zone="${ZONE}" --quiet`) once receipts are safely verified in `gs://<BUCKET>/darksnail-runs/` so the 200 GB boot disk stops incurring storage fees.

---

## Credit-Protection Checklist

- **Set a GCP Billing Budget Alert** before launching GPU jobs.
- **Co-locate Storage & Compute:** Keep Artifact Registry, GCS bucket (`gs://<BUCKET>`), and Cloud Run GPU region identical (`<REGION>`) for zero intra-region transfer cost.
- **Always validate with `--dry-run`, `pytest`, and local Gate 2 CPU parity first** before spending GPU minutes.
- **Always pin `maxRetries: 0`** in Cloud Run Job YAML templates so a runtime error never retries silently.
