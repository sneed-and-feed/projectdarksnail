# DarkSnail GCP GPU Runner (`Cloud Run Jobs` & `Spot GCE VMs`)

Headless GPU execution harness for [`notebooks/darksnail_longctx_hyperopt_colab.ipynb`](../../notebooks/darksnail_longctx_hyperopt_colab.ipynb) on Google Cloud Platform (GCP), designed to run `google/gemma-4-31B-it` (`bfloat16`, ~62 GiB weights) cleanly within a 50 USD credit budget.

> [!IMPORTANT]
> **Pre-Flight Checks Before Running Any Command Below**
> 1. Replace every placeholder (`<PROJECT_ID>`, `<REGION>`, `<ZONE>`, `<BUCKET>`, `<HF_TOKEN>`) with your own values. Never commit real project IDs, account emails, or tokens into git.
> 2. **Check & Request GPU Quota First:** Fresh GCP accounts frequently start with `0` quota for `NVIDIA RTX Pro 6000` (Cloud Run GPU / `g4`) and `NVIDIA A100 80GB` (`a2-ultragpu-1g`). Open **GCP Console → IAM & Admin → Quotas & System Limits** and confirm non-zero quota in your target `<REGION>` before launching.
> 3. **Validate CLI Flags Locally:** Cloud Run GPU and `g4` GCE flags evolve across `gcloud` SDK releases. Always verify exact flags on your installed CLI with `gcloud help run jobs create` and `gcloud help compute instances create` prior to execution.

---

## Architecture & Container Hygiene

- **Zero Baked Model Weights:** `Dockerfile` installs only CUDA 12.4 tooling, PyTorch, Triton, Transformers, Papermill, `nbconvert`, `google-cloud-storage`, and the minimal Rust toolchain for `rust/darksnail_sparse_rs`. Keeping the 62 GiB model out of the container keeps Artifact Registry pushes/pulls fast and storage costs negligible.
- **Headless Runner (`run_headless_notebook.py`):**
  - Accepts `--model-dir /mnt/models/gemma-4-31B-it` (sets `MODEL_PATH`, `DARKSNAIL_BACKBONE`, and `HF_HUB_OFFLINE=1` so the notebook reads directly from GCS FUSE or local SSD without hitting HuggingFace Hub).
  - Runs the notebook via `papermill`, writes `runner_receipt_<stamp>.json` + the executed `.ipynb` (and optional `--export-html`), and uploads all receipts/plots/ZIPs to `--gcs-upload gs://<BUCKET>/...` even if a late cell fails.
  - Supports `--dry-run` on CPU to verify notebook JSON and paths before spending GPU credits.

---

## Step 1: Build & Push the Lean Image to Artifact Registry

```bash
export PROJECT_ID="<PROJECT_ID>"
export REGION="<REGION>"            # e.g. us-central1 (choose a region with GPU quota)
export REPO="darksnail-gpu"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/darksnail-runner:latest"

gcloud config set project "${PROJECT_ID}"

# One-time Artifact Registry setup
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker \
  --location="${REGION}"

gcloud auth configure-docker "${REGION}-docker.pkg.dev"

# Build from repository root (zero model weights baked in)
docker build -f scripts/gcp_gpu_runner/Dockerfile -t "${IMAGE}" .
docker push "${IMAGE}"
```

---

## Option A: Cloud Run Job (`1x RTX Pro 6000 96 GiB`) + GCS FUSE `/mnt/models`

### Why GCS FUSE Is Mandatory on Cloud Run Jobs

Cloud Run's writable container filesystem is an in-memory `tmpfs` capped at **32 GiB** (shared with container RAM). Downloading `google/gemma-4-31B-it` (`~62 GiB` in `bfloat16`) into `/tmp` or `~/.cache/huggingface` inside a Cloud Run Job will immediately exhaust the 32 GiB `tmpfs` cap and OOM-kill the container.

Mounting a **regional GCS bucket** read-only at `/mnt/models` via **Cloud Run GCS FUSE** bypasses the 32 GiB `tmpfs` limit completely: `safetensors` streams directly from GCS into the RTX Pro 6000's 96 GiB VRAM with zero local disk duplication.

### A.1 Stage `google/gemma-4-31B-it` Once into a Regional GCS Bucket

Stage the weights in the **same `<REGION>`** as your Cloud Run Job to avoid inter-region network egress charges (e.g., from a cheap short-lived CPU VM or Cloud Shell/workstation):

```bash
export BUCKET="<BUCKET>"

# Create a regional bucket co-located with your GPU region
gcloud storage buckets create "gs://${BUCKET}" \
  --location="${REGION}" \
  --uniform-bucket-level-access

# Stage model weights into gs://<BUCKET>/gemma-4-31B-it/
# (Mounted at /mnt/models via GCS FUSE -> container sees /mnt/models/gemma-4-31B-it)
# (Run on a host with >=80 GB free disk and HF_TOKEN exported)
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

### A.2 Create & Execute the Cloud Run GPU Job

Verify GPU and volume-mount flags with `gcloud help run jobs create` first, then create and run the job:

```bash
gcloud run jobs create darksnail-longctx-eval \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --gpu=1 \
  --gpu-type=nvidia-rtx-pro-6000 \
  --cpu=8 \
  --memory=64Gi \
  --task-timeout=3600s \
  --max-retries=0 \
  --add-volume=name=models-vol,type=cloud-storage,bucket="${BUCKET}",readonly=true \
  --add-volume-mount=volume=models-vol,mount-path=/mnt/models \
  --args="--notebook,notebooks/darksnail_longctx_hyperopt_colab.ipynb,--model-dir,/mnt/models/gemma-4-31B-it,--output-dir,/tmp/darksnail_run,--gcs-upload,gs://${BUCKET}/darksnail-runs/cloudrun,--export-html"

# Launch the job and stream execution status
gcloud run jobs execute darksnail-longctx-eval --region="${REGION}" --wait
```

> [!TIP]
> Ensure the Cloud Run Job's service account has `roles/storage.objectViewer` on `gs://<BUCKET>/gemma-4-31B-it/*` and `roles/storage.objectAdmin` (or `objectCreator`) on `gs://<BUCKET>/darksnail-runs/*`.

---

## Option B: Spot GCE VM (`a2-ultragpu-1g` A100-80GB or `g4` RTX Pro 6000) + Auto-Shutdown

If Cloud Run GPU quota is unavailable in your region (or you want direct local NVMe/PD-SSD caching for RO `mmap` cold-KV tests), a **Spot GCE VM** with a **200 GB** disk and automatic shutdown on completion is a cost-effective alternative.

### B.1 Create the Spot GPU VM (200 GB Disk)

Validate exact machine type and accelerator flags with `gcloud help compute instances create`:

```bash
export ZONE="<ZONE>"                # e.g. us-central1-a (zone with A100-80GB or G4 availability)
export VM_NAME="darksnail-spot-gpu"
export BUCKET="<BUCKET>"

# Example 1: Spot A100-80GB (a2-ultragpu-1g)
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

*(For a `g4` RTX Pro 6000 VM, swap `--machine-type` to the `g4-standard-*` shape listed by `gcloud compute machine-types list --zones="<ZONE>" --filter="name~'^g4'"`.)*

### B.2 Run Headlessly with Guaranteed Auto-Shutdown

SSH into the VM and run inside a `trap 'sudo shutdown -h now' EXIT` wrapper so the VM halts automatically whether the notebook succeeds or throws an exception:

```bash
gcloud compute ssh "${VM_NAME}" --zone="${ZONE}" --command='
set -euo pipefail
trap "echo [AUTO-SHUTDOWN] Powering off VM to protect credits...; sudo shutdown -h now" EXIT

export HF_TOKEN="<HF_TOKEN>"
export MODEL_DIR="/var/tmp/models/gemma-4-31B-it"
mkdir -p "${MODEL_DIR}" /var/tmp/darksnail_run

# Option 1: Pull pre-staged weights from your regional GCS bucket (fastest)
gcloud storage cp --recursive "gs://<BUCKET>/gemma-4-31B-it/*" "${MODEL_DIR}/"

# Option 2: Or omit --model-dir and let HF_TOKEN download into /var/tmp/hf_cache
# export HF_HOME="/var/tmp/hf_cache"

git clone --branch feat/cold-kv-bitplane-expand \
  https://github.com/sneed-and-feed/projectdarksnail.git /var/tmp/darksnail
cd /var/tmp/darksnail

python3 scripts/gcp_gpu_runner/run_headless_notebook.py \
  --notebook notebooks/darksnail_longctx_hyperopt_colab.ipynb \
  --model-dir "${MODEL_DIR}" \
  --output-dir /var/tmp/darksnail_run \
  --gcs-upload "gs://<BUCKET>/darksnail-runs/gce-spot" \
  --export-html
'
```

### B.3 Clean Up Disks After Downloading Receipts

Stopping a GCE VM stops GPU/CPU billing, **but the 200 GB PD-SSD continues accruing storage charges until deleted**. Once your receipts are safely in `gs://<BUCKET>/darksnail-runs/`, delete the VM (and verify the boot disk is auto-deleted):

```bash
gcloud storage ls "gs://${BUCKET}/darksnail-runs/"
gcloud compute instances delete "${VM_NAME}" --zone="${ZONE}" --quiet
```

---

## Local CPU Dry-Run Verification

Before pushing to GCP, verify the runner script and notebook JSON locally on CPU:

```bash
python3 scripts/gcp_gpu_runner/run_headless_notebook.py \
  --notebook notebooks/darksnail_longctx_hyperopt_colab.ipynb \
  --model-dir /mnt/models/gemma-4-31B-it \
  --output-dir results/gcp_dry_run \
  --gcs-upload "gs://<BUCKET>/darksnail-runs/dry-run" \
  --dry-run
```

---

## Credit-Protection Checklist (50 USD Budget)

- **Set a GCP Billing Budget Alert** at 15 USD / 30 USD / 45 USD before starting.
- **Co-locate Storage & Compute:** Keep Artifact Registry, GCS bucket (`gs://<BUCKET>`), and GPU region identical (`<REGION>`) for zero intra-region GCS transfer cost.
- **Test with `--dry-run` and fast CPU `pytest` first** before burning GPU minutes.
- **Always use `--max-retries=0`** on Cloud Run Jobs and `trap ... shutdown -h now` on GCE VMs so a script error never loops silently overnight.
