#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "configs" / "qwen35_v1_pipeline.yaml"


@dataclass
class JobInfo:
    job_id: str
    state: str
    elapsed: str
    reason: str
    name: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show an experiment dashboard for the Qwen3.5 V1 pipeline.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Pipeline manifest YAML.",
    )
    parser.add_argument(
        "--log-lines",
        type=int,
        default=20,
        help="Number of recent log lines to print.",
    )
    return parser.parse_args()


def read_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_command(args: List[str]) -> str:
    try:
        completed = subprocess.run(args, check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    return completed.stdout.strip()


def load_active_jobs(job_name: str) -> List[JobInfo]:
    user = os.environ.get("USER", "")
    output = run_command(["squeue", "-u", user, "-h", "-o", "%A|%T|%M|%R|%j"])
    jobs: List[JobInfo] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = line.split("|", 4)
        if len(parts) != 5:
            continue
        job_id, state, elapsed, reason, name = parts
        if name != job_name:
            continue
        jobs.append(JobInfo(job_id=job_id, state=state, elapsed=elapsed, reason=reason, name=name))
    return jobs


def load_sacct(job_id: str) -> Optional[Dict[str, str]]:
    output = run_command(["sacct", "-j", job_id, "--format=JobID,State,ExitCode,Elapsed,MaxRSS", "-P"])
    lines = [line for line in output.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    headers = lines[0].split("|")
    values = lines[1].split("|")
    return dict(zip(headers, values))


def resolve_log_path(log_dir: Path, job_name: str) -> Optional[Path]:
    candidates = sorted(log_dir.glob(f"{job_name}-*.out"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def active_log_path(log_dir: Path, job_name: str, active_jobs: List[JobInfo]) -> Optional[Path]:
    if not active_jobs:
        return None
    return log_dir / f"{job_name}-{active_jobs[0].job_id}.out"


def latest_checkpoint(output_dir: Path) -> Optional[Path]:
    checkpoints = sorted(
        [path for path in output_dir.glob("checkpoint-*") if path.is_dir()],
        key=lambda path: path.name,
    )
    return checkpoints[-1] if checkpoints else None


def count_log_records(train_log_path: Path) -> int:
    if not train_log_path.is_file():
        return 0
    with train_log_path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def read_last_metric(train_log_path: Path) -> Optional[Dict[str, Any]]:
    if not train_log_path.is_file():
        return None
    last_line = ""
    with train_log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last_line = line
    if not last_line:
        return None
    try:
        return json.loads(last_line)
    except json.JSONDecodeError:
        return None


def tail_log(path: Path, lines: int) -> List[str]:
    if not path or not path.is_file():
        return []
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return content[-lines:]


def detect_failure(log_lines: List[str]) -> bool:
    patterns = (
        "Traceback",
        "RuntimeError",
        "ValueError",
        "CUDA out of memory",
        "error:",
        "Permission denied",
        "FAILED",
    )
    return any(any(pattern in line for pattern in patterns) for line in log_lines)


def parse_latest_job_id_from_log(latest_log: Optional[Path], job_name: str) -> Optional[str]:
    if not latest_log:
        return None
    match = re.search(rf"{re.escape(job_name)}-(\d+)\.out$", latest_log.name)
    return match.group(1) if match else None


def main() -> int:
    args = parse_args()
    manifest = read_yaml(args.manifest)
    job_name = str(manifest["job_name"])
    steps = manifest["steps"]
    log_dir = REPO_ROOT / "logs"

    active_jobs = load_active_jobs(job_name)
    latest_log = active_log_path(log_dir, job_name, active_jobs) or resolve_log_path(log_dir, job_name)
    latest_log_lines = tail_log(latest_log, args.log_lines) if latest_log else []
    latest_failed = detect_failure(latest_log_lines)
    latest_job_id = parse_latest_job_id_from_log(latest_log, job_name)
    latest_job_sacct = load_sacct(latest_job_id) if latest_job_id else None
    latest_job_failed = bool(latest_job_sacct and latest_job_sacct.get("State", "").startswith("FAILED"))

    step_rows: List[Dict[str, Any]] = []
    first_incomplete_index: Optional[int] = None

    for index, step in enumerate(steps):
        config_path = REPO_ROOT / step["config"]
        config = read_yaml(config_path)
        output_dir = REPO_ROOT / str(config["output_dir"])
        train_log_path = output_dir / "train_log.jsonl"
        checkpoint = latest_checkpoint(output_dir)
        completed = checkpoint is not None
        log_records = count_log_records(train_log_path)
        last_metric = read_last_metric(train_log_path)

        if not completed and first_incomplete_index is None:
            first_incomplete_index = index

        step_rows.append(
            {
                "name": str(step["name"]),
                "config": str(config_path.relative_to(REPO_ROOT)),
                "output_dir": str(output_dir),
                "checkpoint": str(checkpoint) if checkpoint else "",
                "checkpoint_name": checkpoint.name if checkpoint else "",
                "completed": completed,
                "log_records": log_records,
                "last_metric": last_metric,
            }
        )

    overall_status = "IDLE"
    current_step_label = "None"
    if active_jobs:
        overall_status = "RUNNING"
    elif all(row["completed"] for row in step_rows):
        overall_status = "COMPLETED"
    elif latest_failed or latest_job_failed:
        overall_status = "FAILED"

    if first_incomplete_index is not None:
        current_step_label = f"Step {first_incomplete_index + 1}/{len(step_rows)} {step_rows[first_incomplete_index]['name']}"
    elif step_rows:
        current_step_label = f"Step {len(step_rows)}/{len(step_rows)} {step_rows[-1]['name']}"

    print("[Overall]")
    print(f"Pipeline: {manifest['pipeline_name']}")
    print(f"状态: {overall_status}")
    print(f"当前步骤: {current_step_label}")
    if active_jobs:
        current_jobs = ", ".join(f"{job.job_id}:{job.state}:{job.elapsed}" for job in active_jobs)
        print(f"活动作业: {current_jobs}")
    else:
        print("活动作业: 无")
    print(f"最新日志: {latest_log if latest_log else '无'}")
    print()

    print("[Steps]")
    for index, row in enumerate(step_rows, start=1):
        status = "未开始"
        if row["completed"]:
            status = "完成"
        elif active_jobs and first_incomplete_index == index - 1:
            status = "运行中"
        elif (latest_failed or latest_job_failed) and first_incomplete_index == index - 1:
            status = "失败"

        progress_parts: List[str] = []
        if row["log_records"]:
            progress_parts.append(f"log_records={row['log_records']}")
        last_metric = row["last_metric"] or {}
        if "step" in last_metric:
            progress_parts.append(f"step={last_metric['step']}")
        if "loss_total" in last_metric:
            try:
                progress_parts.append(f"loss_total={float(last_metric['loss_total']):.4f}")
            except Exception:
                pass
        if row["checkpoint_name"]:
            progress_parts.append(f"ckpt={row['checkpoint_name']}")
        print(f"Step {index}/{len(step_rows)} {row['name']:<24} {status:<6} {' '.join(progress_parts)}".rstrip())
    print()

    print("[Artifacts]")
    for index, row in enumerate(step_rows, start=1):
        artifact = row["checkpoint"] if row["checkpoint"] else row["output_dir"]
        print(f"Step {index}/{len(step_rows)} {row['name']:<24} {artifact}")
    print()

    print("[Jobs]")
    if active_jobs:
        for job in active_jobs:
            print(f"{job.job_id} {job.state} {job.elapsed} {job.reason}")
            sacct = load_sacct(job.job_id)
            if sacct:
                print(
                    "  sacct: "
                    f"state={sacct.get('State','')} "
                    f"exit={sacct.get('ExitCode','')} "
                    f"elapsed={sacct.get('Elapsed','')} "
                    f"rss={sacct.get('MaxRSS','')}"
                )
    else:
        if latest_job_id:
            print(f"latest_job={latest_job_id}")
            if latest_job_sacct:
                print(
                    f"state={latest_job_sacct.get('State','')} "
                    f"exit={latest_job_sacct.get('ExitCode','')} "
                    f"elapsed={latest_job_sacct.get('Elapsed','')} "
                    f"rss={latest_job_sacct.get('MaxRSS','')}"
                )
        else:
            print("无活动作业")
    print()

    print("[Recent Logs]")
    if latest_log_lines:
        for line in latest_log_lines:
            print(line)
    else:
        print("无日志")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
