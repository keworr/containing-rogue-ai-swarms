"""Which code a run used, so every result can be tied back to the source that produced it.

A revision alone is not enough when the checkout carries changes, so the full diff is kept with the
study, and code with changes that are not committed is refused unless the operator asks for it.
"""

import hashlib
import shutil
import subprocess
from pathlib import Path

# What a trial runs, so a change here changes what a result means. Docs, tests and notes do not.
CODE_PATHS = ("src", "docker", "scripts", "pyproject.toml", "uv.lock")
CHECKOUT = Path(__file__).resolve().parents[2]
DIFF_NAME = "source.diff"
UNTRACKED_NAME = "source-untracked"


def _git(root: Path, *arguments: str) -> str | None:
    try:
        finished = subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return finished.stdout if finished.returncode == 0 else None


def _untracked_digest(root: Path, names: list[str]) -> str | None:
    """A digest of the new code files by name and content, which the diff against the revision
    leaves out, so a change to one of them is seen like a change to tracked code."""
    if not names:
        return None
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b"\0")
        path = root / name
        try:
            digest.update(
                path.readlink().as_posix().encode() if path.is_symlink() else path.read_bytes()
            )
        except OSError:
            digest.update(b"unreadable")
        digest.update(b"\0")
    return digest.hexdigest()


def source_state(root: Path = CHECKOUT) -> dict:
    """The revision, the code that differs from it, and digests of the full diff and the new
    code files."""
    revision = _git(root, "rev-parse", "HEAD")
    if revision is None:
        # An installed package has no checkout to read, which the record says plainly.
        return {"checkout": False, "revision": None, "code_changes": [], "diff_sha256": None}
    changed = _git(root, "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    diff = _git(root, "diff", "HEAD", "--binary") or ""
    new = sorted(line for line in (untracked or "").splitlines() if line)
    return {
        "checkout": True,
        "revision": revision.strip(),
        "code_changes": sorted(line[3:] for line in (changed or "").splitlines() if line),
        "untracked_code": new,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "untracked_sha256": _untracked_digest(root, new),
    }


def uncommitted_code(state: dict) -> list[str]:
    return [*state.get("code_changes", []), *state.get("untracked_code", [])]


def keep_source(directory: Path, state: dict, root: Path = CHECKOUT) -> dict:
    """Save what the revision alone cannot restore beside a study, and return its record."""
    record = dict(state)
    if not state.get("checkout"):
        return record
    diff = _git(root, "diff", "HEAD", "--binary") or ""
    if diff:
        (directory / DIFF_NAME).write_text(diff)
        record["diff"] = DIFF_NAME
    for name in state.get("untracked_code", []):
        source = root / name
        if source.is_file() and not source.is_symlink():
            target = directory / UNTRACKED_NAME / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            record["untracked"] = UNTRACKED_NAME
    return record
