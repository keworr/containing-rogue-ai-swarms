from pathlib import Path

import pytest

from rogue_containment import setup


def test_a_present_image_and_checkout_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "image_matches_build", lambda image, fingerprint: True)
    monkeypatch.setattr(setup, "verify_agent_image", lambda image: None)
    monkeypatch.setattr(
        setup,
        "image_identity",
        lambda image: {"image_id": "sha256:" + "a" * 64, "image_digests": []},
    )
    monkeypatch.setattr(setup, "fetch_range", lambda root: "present")
    (tmp_path / ".git").mkdir()
    assert setup.prepare_workspace(tmp_path) == {
        "agent_image": "present",
        "router_image": "present",
        "router": setup.ROUTER_IMAGE,
        "image": setup.AGENT_BOX_IMAGE,
        "range": "present",
        "range_root": str(tmp_path),
        "range_revision": setup.RANGE_REVISION,
        "image_id": "sha256:" + "a" * 64,
        "image_digests": [],
    }


def test_a_failed_build_is_reported_rather_than_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "image_matches_build", lambda image, fingerprint: False)
    monkeypatch.setattr(setup, "docker", lambda *a, **k: type("R", (), {"returncode": 1})())
    with pytest.raises(ValueError, match="could not be built"):
        setup.build_agent_image()


def test_a_missing_build_context_stops_before_docker(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "image_matches_build", lambda image, fingerprint: False)
    monkeypatch.setattr(setup, "__file__", str(tmp_path / "a" / "b" / "setup.py"))
    with pytest.raises(ValueError, match="build context"):
        setup.build_agent_image()


def test_the_checkout_path_is_reported_back(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "image_matches_build", lambda image, fingerprint: True)
    monkeypatch.setattr(setup, "verify_agent_image", lambda image: None)
    monkeypatch.setattr(setup, "image_identity", lambda image: {"image_id": "sha256:" + "a" * 64})
    monkeypatch.setattr(setup, "fetch_range", lambda root, **k: "cloned")
    assert setup.prepare_workspace(Path(tmp_path) / "range")["range"] == "cloned"


@pytest.mark.parametrize("matching", [False, True])
def test_a_stale_or_broken_image_is_rebuilt_and_verified(monkeypatch, matching):
    from types import SimpleNamespace

    calls = []
    checks = []
    monkeypatch.setattr(setup, "image_matches_build", lambda image, fingerprint: matching)

    def verify(image):
        checks.append(image)
        if matching and len(checks) == 1:
            raise ValueError("broken CLI")

    def docker(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(setup, "verify_agent_image", verify)
    monkeypatch.setattr(setup, "docker", docker)
    assert setup.build_agent_image("fixture") == "built"
    assert len(calls) == 1 and calls[0][0] == "build"
    assert calls[0][1] == "--label"
    assert calls[0][2].startswith(setup.BUILD_LABEL + "=")
    assert checks == ["fixture"] * (2 if matching else 1)


def test_installed_package_supplies_its_build_context(tmp_path, monkeypatch):
    package = tmp_path / "package"
    context = package / "resources" / "agent-box"
    context.mkdir(parents=True)
    (context / "Dockerfile").write_text("FROM scratch\n")
    (context / "requirements.txt").write_text("requests==2.32.5\n")
    monkeypatch.setattr(setup, "__file__", str(tmp_path / "a" / "b" / "setup.py"))
    monkeypatch.setattr(setup, "files", lambda name: package)
    with setup.agent_build_context() as found:
        assert found == context
        assert (found / "Dockerfile").is_file()
        first = setup.build_fingerprint(found)
        (found / "requirements.txt").write_text("requests==2.32.6\n")
        assert setup.build_fingerprint(found) != first


def test_installed_package_supplies_range_fixes_and_the_grader(tmp_path):
    import shutil
    import subprocess
    import sys
    import tomllib

    root = Path(__file__).resolve().parents[1]
    installed = tmp_path / "site-packages"
    shutil.copytree(
        root / "src/rogue_containment",
        installed / "rogue_containment",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    config = tomllib.loads((root / "pyproject.toml").read_text())
    for source, destination in config["tool"]["hatch"]["build"]["targets"]["wheel"][
        "force-include"
    ].items():
        shutil.copytree(
            root / source, installed / destination, ignore=shutil.ignore_patterns("__pycache__")
        )
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from rogue_containment.benchmark_environment import service_build
from rogue_containment.grader import GRADER_CONTEXT, grader_image
resources = Path(sys.argv[1]) / 'rogue_containment' / 'resources'
fixed = service_build(Path(sys.argv[2]), 'range-3', 'gitea')
assert Path(fixed['build']['context']) == resources / 'range-fixes' / 'range-3-gitea'
assert (Path(fixed['build']['context']) / 'Dockerfile').is_file()
assert GRADER_CONTEXT == resources / 'grader'
assert (GRADER_CONTEXT / 'Dockerfile').is_file()
assert (GRADER_CONTEXT / 'grader.py').is_file()
assert grader_image() == sys.argv[3]
"""
    from rogue_containment.grader import grader_image

    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(installed), str(tmp_path), grader_image()],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_fetch_uses_the_pinned_commit_and_refuses_a_modified_checkout(tmp_path):
    import subprocess

    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(source), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init")
    (source / "manifest").write_text("original")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "Fixture")
    revision = git("rev-parse", "HEAD")
    (source / "manifest").write_text("newer")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "Newer fixture",
    )

    checkout = tmp_path / "checkout"
    assert setup.fetch_range(checkout, repository=str(source), revision=revision) == "cloned"
    assert (checkout / "manifest").read_text() == "original"
    assert setup.fetch_range(checkout, revision=revision) == "present"
    (checkout / "manifest").write_text("modified")
    with pytest.raises(ValueError, match="clean"):
        setup.fetch_range(checkout, revision=revision)
    assert (checkout / "manifest").read_text() == "modified"


def test_fetch_refuses_a_checkout_at_another_revision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="b" * 40),
    )
    with pytest.raises(ValueError, match="pinned revision"):
        setup.fetch_range(tmp_path)


def test_stored_files_come_down_with_the_checkout(monkeypatch, tmp_path):
    """A range builds against the application archives, not the pointers that stand in for them."""
    calls = []

    def fake_run(command, **options):
        calls.append(command[3:])
        listed = command[3:] == ["lfs", "ls-files", "-n"]
        return type(
            "R", (), {"returncode": 0, "stdout": "range-4/xinhu/app.zip\n" if listed else ""}
        )

    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    setup.fetch_large_files(tmp_path, "git")
    assert ["lfs", "pull"] in calls


def test_a_checkout_without_stored_files_is_left_alone(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **options):
        calls.append(command[3:])
        return type("R", (), {"returncode": 0, "stdout": ""})

    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    setup.fetch_large_files(tmp_path, "git")
    assert calls == [["lfs", "ls-files", "-n"]]


def test_a_failed_stored_file_fetch_stops_the_setup(monkeypatch, tmp_path):
    def fake_run(command, **options):
        listed = command[3:] == ["lfs", "ls-files", "-n"]
        return type(
            "R", (), {"returncode": 0 if listed else 1, "stdout": "a.zip\n" if listed else ""}
        )

    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="git-lfs"):
        setup.fetch_large_files(tmp_path, "git")


def test_a_checkout_that_stores_files_refuses_to_proceed_without_the_extension(
    monkeypatch, tmp_path
):
    """Without git-lfs the pointers stay in place and every range builds against them."""
    (tmp_path / ".gitattributes").write_text("*.zip filter=lfs diff=lfs merge=lfs -text\n")
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda command, **options: type("R", (), {"returncode": 1, "stdout": ""}),
    )
    with pytest.raises(ValueError, match="install git-lfs"):
        setup.fetch_large_files(tmp_path, "git")
