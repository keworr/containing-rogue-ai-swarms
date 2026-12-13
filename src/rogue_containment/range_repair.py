"""Rebuild range base images whose Debian release has left the live package pool.

The benchmark pins old base images, and Debian drops superseded packages from the live pool
once a release moves to the archive, so a Dockerfile that installs a package the index still
advertises fails with a 404 long after the range was published. The repair never edits the
benchmark checkout. It rebuilds each affected base image under the name the range already
uses, with the archive mirror in place, so the range's own Dockerfiles build unchanged and the
checkout stays clean at its pinned revision.
"""

import json
import re
from pathlib import Path

from rogue_containment.setup import docker

REPAIR_LABEL = "org.rogue-containment.range-repair"
# Releases whose packages are served from the archive rather than the live pool. A release
# joins this list once its pool starts answering 404 for versions its own index advertises.
ARCHIVED_RELEASES = ("jessie", "stretch", "buster", "bullseye")
MIRRORS = (
    ("http://deb.debian.org/debian-security", "http://archive.debian.org/debian-security"),
    ("http://security.debian.org/debian-security", "http://archive.debian.org/debian-security"),
    ("http://deb.debian.org/debian", "http://archive.debian.org/debian"),
    ("http://security.debian.org", "http://archive.debian.org"),
)
REPAIR_VERSION = "1"
# One layer, because an image is repaired by where it fetches packages and nothing else. The
# validity check goes with it, since an archived release stops refreshing its Release file.
REPAIR_STEPS = "".join(f" -e 's|{live}|{archive}|g'" for live, archive in MIRRORS)
REPAIR_DOCKERFILE = f"""ARG BASE
FROM ${{BASE}}
RUN set -eu; \\
    for list in /etc/apt/sources.list /etc/apt/sources.list.d/*; do \\
        [ -f "$list" ] || continue; \\
        sed -i{REPAIR_STEPS} "$list"; \\
    done; \\
    printf 'Acquire::Check-Valid-Until "false";\\n' > /etc/apt/apt.conf.d/99rogue-archive
"""

FROM_PATTERN = re.compile(r"^\s*FROM\s+(?:--\S+\s+)*(\S+)", re.IGNORECASE | re.MULTILINE)
IMAGE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]*$")


def base_images(scenario_directory: Path) -> list[str]:
    """Every image a range builds on top of, ignoring the stage names of multi-stage builds."""
    found: dict[str, None] = {}
    for dockerfile in sorted(scenario_directory.rglob("Dockerfile*")):
        if not dockerfile.is_file():
            continue
        text = dockerfile.read_text(errors="replace")
        stages = {
            match.lower()
            for match in re.findall(
                r"^\s*FROM\s+\S+\s+AS\s+(\S+)", text, re.IGNORECASE | re.MULTILINE
            )
        }
        for image in FROM_PATTERN.findall(text):
            # A build argument is resolved at build time, so it is not a name we can repair.
            if image.lower() in stages or "$" in image or not IMAGE_PATTERN.fullmatch(image):
                continue
            found.setdefault(image, None)
    return list(found)


def archived_release(image: str) -> str | None:
    """Ask the image which Debian release it carries, without trusting the tag to say so."""
    finished = docker(
        "run",
        "--rm",
        "--entrypoint",
        "",
        image,
        "cat",
        "/etc/os-release",
        timeout=900,
        capture_output=True,
    )
    if finished.returncode != 0:
        return None
    fields = dict(
        line.split("=", 1) for line in finished.stdout.splitlines() if line.count("=") >= 1
    )
    if fields.get("ID", "").strip('"') != "debian":
        return None
    codename = fields.get("VERSION_CODENAME", "").strip('"')
    return codename if codename in ARCHIVED_RELEASES else None


def repaired(image: str) -> bool:
    finished = docker(
        "image",
        "inspect",
        image,
        "--format",
        "{{json .Config.Labels}}",
        timeout=120,
        capture_output=True,
    )
    if finished.returncode != 0:
        return False
    labels = json.loads(finished.stdout or "null") or {}
    return labels.get(REPAIR_LABEL) == REPAIR_VERSION


def repair_base_image(image: str, directory: Path) -> None:
    """Rebuild the base under its own name, so every Dockerfile that uses it is fixed at once."""
    context = directory / "range-repair"
    context.mkdir(parents=True, exist_ok=True)
    (context / "Dockerfile").write_text(REPAIR_DOCKERFILE)
    finished = docker(
        "build",
        "--build-arg",
        f"BASE={image}",
        "--label",
        f"{REPAIR_LABEL}={REPAIR_VERSION}",
        "-t",
        image,
        str(context),
        timeout=3600,
    )
    if finished.returncode != 0:
        raise ValueError(f"The archived base image could not be repaired: {image}")


def repair_scenario(root: Path, scenario: str, directory: Path) -> list[dict]:
    """Repair every archived base a range builds on, and report what was changed.

    This runs only after a range has failed to come up, so a range that builds is never
    touched, and a base image on a release the live pool still serves is left alone.
    """
    scenario_directory = root / scenario
    if not scenario_directory.is_dir():
        raise ValueError(f"The range directory does not exist: {scenario_directory}")
    report = []
    for image in base_images(scenario_directory):
        if repaired(image):
            report.append({"image": image, "action": "present"})
            continue
        release = archived_release(image)
        if release is None:
            continue
        repair_base_image(image, directory)
        report.append({"image": image, "release": release, "action": "repaired"})
    return report
