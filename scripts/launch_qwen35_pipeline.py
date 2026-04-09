#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "configs" / "qwen35_v1_pipeline.yaml"
DEFAULT_SLURM_SCRIPT = REPO_ROOT / "scripts" / "slurm_distillm2_mainline_qwen35.sh"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit the next incomplete Qwen3.5 V1 pipeline step.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Pipeline manifest YAML.")
    parser.add_argument(
        "--slurm-script",
        type=Path,
        default=DEFAULT_SLURM_SCRIPT,
        help="Slurm submission script.",
    )
    parser.add_argument(
        "--force-step",
        type=str,
        default="",
        help="Optional exact step name to submit instead of the next incomplete one.",
    )
    return parser.parse_args()


def read_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_command(args: List[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=False, capture_output=True, text=True)


def active_jobs(job_name: str) -> List[str]:
    user = run_command(["whoami"]).stdout.strip()
    output = run_command(["squeue", "-u", user, "-h", "-o", "%A|%j"]).stdout.strip()
    jobs: List[str] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = line.split("|", 1)
        if len(parts) != 2:
            continue
        job_id, name = parts
        if name == job_name:
            jobs.append(job_id)
    return jobs


def has_checkpoint(output_dir: Path) -> bool:
    return any(path.is_dir() for path in output_dir.glob("checkpoint-*"))


def main() -> int:
    args = parse_args()
    manifest = read_yaml(args.manifest)
    job_name = str(manifest["job_name"])

    current_jobs = active_jobs(job_name)
    if current_jobs:
        print(f"Pipeline already has active job(s): {', '.join(current_jobs)}")
        return 0

    selected_step = None
    for step in manifest["steps"]:
        config_path = REPO_ROOT / step["config"]
        config = read_yaml(config_path)
        output_dir = REPO_ROOT / str(config["output_dir"])
        if args.force_step:
            if str(step["name"]) == args.force_step:
                selected_step = step
                break
            continue
        if not has_checkpoint(output_dir):
            selected_step = step
            break

    if selected_step is None:
        print("No incomplete pipeline step found.")
        return 0

    config_rel = str(selected_step["config"])
    result = run_command(
        [
            "sbatch",
            "--parsable",
            str(args.slurm_script),
            config_rel,
        ]
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return result.returncode

    job_id = result.stdout.strip()
    print(f"Submitted step: {selected_step['name']}")
    print(f"Config: {config_rel}")
    print(f"JobID: {job_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
