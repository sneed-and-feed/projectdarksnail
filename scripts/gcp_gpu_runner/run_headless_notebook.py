#!/usr/bin/env python3
"""
Headless GPU Notebook Runner for Project DarkSnail (Cloud Run Jobs & Spot GCE VMs).

Executes a DarkSnail Jupyter notebook (default: `notebooks/darksnail_longctx_hyperopt_colab.ipynb`)
via `papermill`, injects local GCS FUSE model paths (`--model-dir /mnt/models/gemma-4-31B-it`)
or HuggingFace cache settings, saves the executed `.ipynb` + optional HTML export + JSON
receipts to `--output-dir`, and optionally uploads all artifacts to a GCS bucket (`gs://...`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_NOTEBOOK = "notebooks/darksnail_longctx_hyperopt_colab.ipynb"
_GCS_BUCKET_URI_RE = re.compile(r"gs://(?!<BUCKET>(?:/|$))[^/\s\"']+")


def _sanitize_gcs_uris(obj: Any) -> Any:
    """Recursively replace concrete `gs://<bucket>` URIs with `gs://<BUCKET>`, preserving path suffixes."""
    if isinstance(obj, str):
        return _GCS_BUCKET_URI_RE.sub("gs://<BUCKET>", obj)
    if isinstance(obj, dict):
        return {k: _sanitize_gcs_uris(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_gcs_uris(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_gcs_uris(v) for v in obj)
    return obj


def _write_sanitized_receipt(receipt_path: Path, receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Write `runner_receipt_*.json` with concrete GCS bucket names scrubbed to `gs://<BUCKET>`."""
    sanitized = _sanitize_gcs_uris(receipt)
    receipt_path.write_text(json.dumps(sanitized, indent=2), encoding="utf-8")
    return sanitized


def _parse_json_params(raw_json: Optional[str]) -> Dict[str, Any]:
    """Parse `--params-json` JSON object string into a parameter dictionary."""
    if raw_json is None or not str(raw_json).strip():
        return {}
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --params-json payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"--params-json must decode to a JSON object (dict), got {type(parsed).__name__}."
        )
    cleaned: Dict[str, Any] = {}
    for key, val in parsed.items():
        k_str = str(key).strip()
        if not k_str:
            raise ValueError("Empty key in --params-json.")
        cleaned[k_str] = val
    return cleaned


def _parse_key_value_params(raw_params: List[str]) -> Dict[str, Any]:
    """Parse repeatable `--param KEY=VALUE` arguments with lightweight JSON/bool/int typing."""
    parsed: Dict[str, Any] = {}
    for item in raw_params:
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}; expected KEY=VALUE.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in --param {item!r}.")
        val_str = raw_val.strip()
        try:
            parsed[key] = json.loads(val_str)
        except json.JSONDecodeError:
            parsed[key] = val_str
    return parsed


def _parse_gcs_uri(gcs_uri: str) -> Tuple[str, str]:
    """Split `gs://<bucket>/<optional/prefix>` into `(bucket_name, prefix)`."""
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"--gcs-upload must start with 'gs://', got: {gcs_uri!r}")
    remainder = gcs_uri[len("gs://") :].strip("/")
    if not remainder:
        raise ValueError(f"Missing bucket name in --gcs-upload: {gcs_uri!r}")
    parts = remainder.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1].strip("/") if len(parts) == 2 else ""
    return bucket_name, prefix


def _validate_notebook_json(notebook_path: Path) -> Dict[str, Any]:
    """Verify the target `.ipynb` exists and is valid notebook JSON."""
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "cells" not in data:
        raise ValueError(f"File is not a valid Jupyter notebook (missing 'cells'): {notebook_path}")
    return data


def _upload_directory_to_gcs(local_dir: Path, gcs_uri: str) -> List[str]:
    """
    Upload every file under `local_dir` to `gcs_uri`.
    Uses `google-cloud-storage` Python SDK first, falling back to `gcloud storage cp` / `gsutil`.
    """
    bucket_name, prefix = _parse_gcs_uri(gcs_uri)
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    uploaded: List[str] = []

    try:
        from google.cloud import storage  # type: ignore

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        for path in files:
            rel = path.relative_to(local_dir).as_posix()
            blob_name = f"{prefix}/{rel}" if prefix else rel
            blob = bucket.blob(blob_name)
            blob.upload_from_filename(str(path))
            uploaded.append(f"gs://{bucket_name}/{blob_name}")
        return uploaded
    except ImportError:
        pass

    dest = f"gs://{bucket_name}/{prefix}/" if prefix else f"gs://{bucket_name}/"
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "cp", "--recursive", str(local_dir / "*"), dest]
        subprocess.run(cmd, check=True)
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "-m", "cp", "-r", str(local_dir), dest]
        subprocess.run(cmd, check=True)
    else:
        raise RuntimeError(
            "GCS upload requested, but neither `google-cloud-storage`, `gcloud`, nor `gsutil` is available."
        )

    for path in files:
        rel = path.relative_to(local_dir).as_posix()
        blob_name = f"{prefix}/{rel}" if prefix else rel
        uploaded.append(f"gs://{bucket_name}/{blob_name}")
    return uploaded


def _export_notebook_html(executed_nb: Path, html_path: Path) -> bool:
    """Convert executed `.ipynb` to standalone HTML using `nbconvert` if installed."""
    try:
        from nbconvert import HTMLExporter  # type: ignore
        import nbformat  # type: ignore

        nb_node = nbformat.read(str(executed_nb), as_version=4)
        body, _ = HTMLExporter().from_notebook_node(nb_node)
        html_path.write_text(body, encoding="utf-8")
        return True
    except ImportError:
        if shutil.which("jupyter"):
            subprocess.run(
                [
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "html",
                    "--output",
                    str(html_path.name),
                    "--output-dir",
                    str(html_path.parent),
                    str(executed_nb),
                ],
                check=True,
            )
            return True
    return False


def _execute_notebook(
    input_nb: Path,
    output_nb: Path,
    *,
    kernel_name: str,
    parameters: Dict[str, Any],
    timeout_sec: int,
    cwd: Path,
) -> str:
    """Run the notebook via `papermill` (preferred) with `nbclient` fallback."""
    try:
        import papermill as pm  # type: ignore

        pm.execute_notebook(
            str(input_nb),
            str(output_nb),
            parameters=parameters or None,
            kernel_name=kernel_name,
            cwd=str(cwd),
            execution_timeout=None if timeout_sec < 0 else timeout_sec,
            log_output=True,
            progress_bar=False,
        )
        return "papermill"
    except ImportError:
        pass

    try:
        import nbformat  # type: ignore
        from nbclient import NotebookClient  # type: ignore

        nb = nbformat.read(str(input_nb), as_version=4)
        client = NotebookClient(
            nb,
            timeout=None if timeout_sec < 0 else timeout_sec,
            kernel_name=kernel_name,
            resources={"metadata": {"path": str(cwd)}},
        )
        client.execute()
        nbformat.write(nb, str(output_nb))
        return "nbclient"
    except ImportError as exc:
        raise RuntimeError(
            "Neither `papermill` nor `nbclient` is installed. "
            "Install via `pip install papermill nbconvert ipykernel`."
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute a DarkSnail GPU notebook headlessly on Cloud Run Jobs or GCE VMs."
    )
    parser.add_argument(
        "--notebook",
        type=str,
        default=DEFAULT_NOTEBOOK,
        help=f"Path to input .ipynb file (default: {DEFAULT_NOTEBOOK}).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help=(
            "Local directory containing pre-staged model weights (e.g., GCS FUSE mount "
            "/mnt/models/gemma-4-31B-it). Sets MODEL_PATH & DARKSNAIL_BACKBONE."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/gcp_gpu_run",
        help="Directory for executed .ipynb, receipts, ZIP bundle, and runner_receipt.json.",
    )
    parser.add_argument(
        "--gcs-upload",
        type=str,
        default=None,
        help="Optional GCS destination URI (e.g., gs://<BUCKET>/darksnail-runs/<run_id>).",
    )
    parser.add_argument(
        "--kernel",
        type=str,
        default="python3",
        help="Jupyter kernel name for papermill execution (default: python3).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=-1,
        help="Per-cell execution timeout in seconds (-1 disables timeout; default: -1).",
    )
    parser.add_argument(
        "--params-json",
        type=str,
        default=None,
        metavar="JSON",
        help=(
            "JSON object string of notebook parameter overrides (merged before repeatable "
            "--param KEY=VALUE flags; prevents duplicate --param errors in `gcloud run jobs create --args`)."
        ),
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Optional repeatable notebook parameter override (forwarded to papermill & env).",
    )
    parser.add_argument(
        "--export-html",
        action="store_true",
        help="Also export the executed notebook to HTML via nbconvert.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, notebook JSON, and resolved paths without executing cells.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    input_nb = Path(args.notebook)
    if not input_nb.is_absolute():
        input_nb = (repo_root / input_nb).resolve()

    nb_meta = _validate_notebook_json(input_nb)
    cell_count = len(nb_meta.get("cells", []))

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (repo_root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    executed_nb = output_dir / f"{input_nb.stem}_executed_{run_stamp}.ipynb"
    html_out = output_dir / f"{input_nb.stem}_executed_{run_stamp}.html"

    params = _parse_json_params(args.params_json)
    params.update(_parse_key_value_params(args.param))

    # Wire local GCS FUSE model mount or HF cache into environment for notebook cells
    model_source = "huggingface_hub"
    if args.model_dir:
        model_path = Path(args.model_dir)
        if not args.dry_run and not model_path.exists():
            raise FileNotFoundError(
                f"--model-dir does not exist: {model_path}. "
                "Verify GCS FUSE volume mount (e.g. /mnt/models/gemma-4-31B-it)."
            )
        os.environ["MODEL_PATH"] = str(model_path)
        os.environ["DARKSNAIL_BACKBONE"] = str(model_path)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        model_source = f"local_dir:{model_path}"

    os.environ["DARKSNAIL_OUT_DIR"] = str(output_dir)
    if args.gcs_upload:
        # Validate GCS URI upfront before spending GPU compute
        _parse_gcs_uri(args.gcs_upload)
        os.environ["GCS_OUT_BUCKET"] = args.gcs_upload

    for k, v in params.items():
        os.environ[str(k)] = str(v)

    plan: Dict[str, Any] = {
        "timestamp_utc": run_stamp,
        "repo_root": str(repo_root),
        "input_notebook": str(input_nb),
        "cell_count": cell_count,
        "executed_notebook": str(executed_nb),
        "output_dir": str(output_dir),
        "model_source": model_source,
        "gcs_upload": args.gcs_upload,
        "kernel": args.kernel,
        "timeout_sec": args.timeout,
        "parameters": params,
        "dry_run": bool(args.dry_run),
    }
    print(json.dumps(plan, indent=2), flush=True)

    if args.dry_run:
        return 0

    t0 = time.monotonic()
    status = "success"
    engine = "unknown"
    error_message: Optional[str] = None
    html_exported = False
    uploaded_uris: List[str] = []

    try:
        engine = _execute_notebook(
            input_nb,
            executed_nb,
            kernel_name=args.kernel,
            parameters=params,
            timeout_sec=args.timeout,
            cwd=repo_root,
        )
        if args.export_html and executed_nb.is_file():
            html_exported = _export_notebook_html(executed_nb, html_out)
    except Exception as exc:
        status = "failed"
        error_message = f"{type(exc).__name__}: {exc}"
        print(f"[ERROR] Headless notebook execution failed: {error_message}", file=sys.stderr, flush=True)

    elapsed_sec = round(time.monotonic() - t0, 2)
    receipt = {
        **plan,
        "status": status,
        "engine": engine,
        "elapsed_sec": elapsed_sec,
        "html_exported": html_exported,
        "html_path": str(html_out) if html_exported else None,
        "error": error_message,
    }
    receipt_path = output_dir / f"runner_receipt_{run_stamp}.json"
    _write_sanitized_receipt(receipt_path, receipt)

    # Upload outputs (including partial executed notebook on failure for debugging!)
    if args.gcs_upload:
        try:
            uploaded_uris = _upload_directory_to_gcs(output_dir, args.gcs_upload)
            receipt["uploaded_gcs_uris"] = uploaded_uris
            _write_sanitized_receipt(receipt_path, receipt)
            print(f"[OK] Uploaded {len(uploaded_uris)} artifacts to {args.gcs_upload}", flush=True)
        except Exception as upload_exc:
            print(f"[WARN] GCS upload failed: {upload_exc}", file=sys.stderr, flush=True)
            if status == "success":
                return 2

    return 0 if status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
