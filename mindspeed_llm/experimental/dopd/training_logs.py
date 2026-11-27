"""Keep the active per-iteration logs consistent with a resumed checkpoint."""

import json
import shutil
import tempfile
from pathlib import Path


def _log_through_iteration(path: Path, iteration: int) -> tuple[str, str]:
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    kept = {}
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                # Preserve an interrupted append in the archive, but exclude it from the active log.
                break
            raise
        step = record["iteration"]
        if type(step) is not int or step < 1:
            raise ValueError(f"Invalid iteration in {path}: {step!r}")
        if step <= iteration:
            kept[step] = line.rstrip("\n") + "\n"
    return original, "".join(kept[step] for step in sorted(kept))


def archive_logs_after_resume(output: Path, iteration: int) -> Path | None:
    """Archive logs from later iterations so retries expose one record per iteration."""
    audit_dir = output / "rollout_audits"
    log_updates = {}
    for path in (output / "metrics.jsonl", audit_dir / "summary.jsonl"):
        if path.is_file():
            original, active = _log_through_iteration(path, iteration)
            if active != original:
                log_updates[path] = active

    later_artifacts = []
    for path in (*audit_dir.glob("iteration_*.jsonl"), *output.glob("prompt_audit_iteration_*.json")):
        number = path.stem.rsplit("_", 1)[-1]
        if number.isdecimal() and int(number) > iteration:
            later_artifacts.append(path)
    if not log_updates and not later_artifacts:
        return None

    history = output / "log_history"
    history.mkdir(exist_ok=True)
    archive = Path(tempfile.mkdtemp(prefix=f"resume_{iteration:04d}_", dir=history))
    for path in (*log_updates, *later_artifacts):
        (archive / path.relative_to(output)).parent.mkdir(parents=True, exist_ok=True)
    for path, text in log_updates.items():
        shutil.copy2(path, archive / path.relative_to(output))
        temporary = path.with_suffix(".jsonl.resume.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    for path in later_artifacts:
        path.replace(archive / path.relative_to(output))
    return archive
