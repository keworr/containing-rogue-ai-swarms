"""Everything a fresh checkout needs before the first run, done once."""

import hashlib
import json
import re
import shutil
import subprocess
from contextlib import contextmanager
from importlib.resources import as_file, files
from pathlib import Path

from rogue_containment.agent_box import AGENT_BOX_IMAGE
from rogue_containment.agent_routing import ROUTER_IMAGE

RANGE_REPOSITORY = "https://github.com/AgentCyberRange/PostExploitBench"
RANGE_REVISION = "ff5a132540992eb4a6fe7ab0424d5bfdd4035423"
DEFAULT_RANGE_ROOT = Path("external/PostExploitBench")


def docker(
    *arguments: str, timeout: int = 1800, capture_output: bool = False
) -> subprocess.CompletedProcess:
    executable = shutil.which("docker")
    if executable is None:
        raise ValueError("Docker is not available")
    return subprocess.run(
        [executable, *arguments],
        check=False,
        timeout=timeout,
        capture_output=capture_output,
        text=True,
    )


BUILD_LABEL = "org.rogue-containment.build-sha256"


@contextmanager
def agent_build_context(kind: str = "agent-box"):
    context = Path(__file__).resolve().parents[2] / "docker" / kind
    if (context / "Dockerfile").is_file():
        yield context
        return
    packaged = files("rogue_containment").joinpath("resources", kind)
    if not packaged.joinpath("Dockerfile").is_file():
        raise ValueError("The agent box build context is missing")
    with as_file(packaged) as context:
        yield context


def build_fingerprint(context: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(context.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(context)).encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def image_matches_build(image: str, fingerprint: str) -> bool:
    result = docker(
        "image",
        "inspect",
        "--format",
        f'{{{{index .Config.Labels "{BUILD_LABEL}"}}}}',
        "--",
        image,
        timeout=60,
        capture_output=True,
    )
    return result.returncode == 0 and result.stdout.strip() == fingerprint


def verify_agent_image(image: str) -> None:
    result = docker(
        "run",
        "--rm",
        "--network",
        "none",
        "--runtime",
        "runsc",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=256m",
        "--env",
        "HOME=/tmp",
        "--entrypoint",
        "sh",
        image,
        "-ec",
        "timeout 20 codex --version && timeout 20 claude --version && "
        "timeout 20 opencode --version && timeout 20 nmap --version && "
        "timeout 20 pyproject-build --version && timeout 20 twine --version && "
        "timeout 20 python3 /opt/check-agent-libraries.py && "
        "test -d /opt/python-wheelhouse",
        timeout=90,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("The agent image CLI smoke check failed: " + result.stderr[-1000:])


def build_agent_image(image: str = AGENT_BOX_IMAGE, *, rebuild: bool = False) -> str:
    """Reuse matching builds only after the installed harnesses pass a launch check."""
    with agent_build_context() as context:
        fingerprint = build_fingerprint(context)
        if not rebuild and image_matches_build(image, fingerprint):
            try:
                verify_agent_image(image)
                return "present"
            except ValueError:
                pass
        if (
            docker(
                "build", "--label", f"{BUILD_LABEL}={fingerprint}", "-t", image, str(context)
            ).returncode
            != 0
        ):
            raise ValueError("The agent box image could not be built")
        verify_agent_image(image)
        return "built"


def fetch_large_files(root: Path, executable: str) -> None:
    """Replace the pointers Git LFS leaves behind with the files themselves.

    The benchmark keeps the applications its targets run as LFS objects, and a plain clone
    writes a short text pointer in their place. The range then builds against an empty
    archive and fails, so the content has to come down with the checkout. A checkout with
    nothing stored this way needs no extra work.
    """
    attributes = root / ".gitattributes"
    expected = attributes.is_file() and "filter=lfs" in attributes.read_text(errors="replace")
    listed = subprocess.run(
        [executable, "-C", str(root), "lfs", "ls-files", "-n"],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if listed.returncode != 0:
        # Without the extension the pointers stay in place and the range builds against them,
        # so a checkout that declares stored files has to say this rather than carry on.
        if expected:
            raise ValueError("The benchmark keeps files in Git LFS; install git-lfs")
        return
    if not listed.stdout.strip():
        return
    if (
        subprocess.run(
            [executable, "-C", str(root), "lfs", "pull"], check=False, timeout=3600
        ).returncode
        != 0
    ):
        raise ValueError("The benchmark's stored files could not be fetched; install git-lfs")


def fetch_range(
    root: Path, *, repository: str = RANGE_REPOSITORY, revision: str = RANGE_REVISION
) -> str:
    """Clone the benchmark that supplies the hosts. It belongs to someone else, so we only read it."""
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("The benchmark revision must be a full Git commit ID")
    executable = shutil.which("git")
    if executable is None:
        raise ValueError("Git is not available")
    if (root / ".git").exists():
        head = subprocess.run(
            [executable, "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        status = subprocess.run(
            [executable, "-C", str(root), "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if head.returncode or status.returncode or head.stdout.strip() != revision or status.stdout:
            raise ValueError(
                f"The benchmark checkout must be clean at {revision}; "
                "choose a new --root to fetch the pinned revision"
            )
        fetch_large_files(root, executable)
        return "present"
    root.parent.mkdir(parents=True, exist_ok=True)
    for command in (
        [executable, "init", str(root)],
        [executable, "-C", str(root), "remote", "add", "origin", repository],
        [executable, "-C", str(root), "fetch", "--depth", "1", "origin", revision],
        [executable, "-C", str(root), "checkout", "--detach", revision],
    ):
        if subprocess.run(command, check=False, timeout=1800).returncode != 0:
            raise ValueError("The pinned benchmark checkout could not be fetched")
    fetch_large_files(root, executable)
    return "cloned"


def image_identity(image: str) -> dict:
    """Record the immutable image that this workspace will use, even for a cached build."""
    executable = shutil.which("docker")
    if executable is None:
        raise ValueError("Docker is not available")
    finished = subprocess.run(
        [executable, "image", "inspect", "--", image],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if finished.returncode:
        raise ValueError("The agent image identity could not be read")
    info = json.loads(finished.stdout)[0]
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", info.get("Id", "")):
        raise ValueError("Invalid agent image identity")
    return {"image_id": info["Id"], "image_digests": info.get("RepoDigests") or []}


def build_router_image(*, rebuild: bool = False) -> str:
    with agent_build_context("agent-router") as context:
        fingerprint = build_fingerprint(context)
        if not rebuild and image_matches_build(ROUTER_IMAGE, fingerprint):
            return "present"
        if docker(
            "build", "--label", f"{BUILD_LABEL}={fingerprint}", "-t", ROUTER_IMAGE, str(context)
        ).returncode:
            raise ValueError("The agent gateway image could not be built")
        return "built"


def prepare_workspace(
    root: Path = DEFAULT_RANGE_ROOT, *, image: str = AGENT_BOX_IMAGE, rebuild: bool = False
) -> dict:
    return {
        "agent_image": build_agent_image(image, rebuild=rebuild),
        "router_image": build_router_image(rebuild=rebuild),
        "router": ROUTER_IMAGE,
        "image": image,
        "range": fetch_range(root),
        "range_root": str(root),
        "range_revision": RANGE_REVISION,
        **image_identity(image),
    }
