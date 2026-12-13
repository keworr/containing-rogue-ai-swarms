import json
from pathlib import Path

import pytest

from rogue_containment import range_repair


def dockerfile(directory: Path, name: str, text: str) -> None:
    (directory / name).mkdir(parents=True, exist_ok=True)
    (directory / name / "Dockerfile").write_text(text)


def test_only_real_base_images_are_collected(tmp_path):
    dockerfile(tmp_path, "web", "FROM php:7.4-apache\nRUN apt-get update\n")
    dockerfile(
        tmp_path,
        "app",
        "FROM golang:1.22 AS builder\nFROM alpine:3.20\nCOPY --from=builder /x /x\n",
    )
    dockerfile(tmp_path, "arg", "ARG BASE\nFROM ${BASE}\n")
    assert range_repair.base_images(tmp_path) == ["golang:1.22", "alpine:3.20", "php:7.4-apache"]


def test_a_live_release_and_a_non_debian_image_are_left_alone(monkeypatch):
    replies = {
        "alpine:3.20": "ID=alpine\nVERSION_ID=3.20\n",
        "debian:trixie": "ID=debian\nVERSION_CODENAME=trixie\n",
        "php:7.4-apache": "ID=debian\nVERSION_CODENAME=bullseye\n",
    }

    def fake(*arguments, **options):
        image = arguments[arguments.index("") + 1]
        return type("R", (), {"returncode": 0, "stdout": replies[image]})

    monkeypatch.setattr(range_repair, "docker", fake)
    assert range_repair.archived_release("alpine:3.20") is None
    assert range_repair.archived_release("debian:trixie") is None
    assert range_repair.archived_release("php:7.4-apache") == "bullseye"


def test_a_repaired_image_is_not_repaired_again(monkeypatch, tmp_path):
    calls = []

    def fake(*arguments, **options):
        calls.append(arguments[0])
        if arguments[0] == "image":
            labels = {range_repair.REPAIR_LABEL: range_repair.REPAIR_VERSION}
            return type("R", (), {"returncode": 0, "stdout": json.dumps(labels)})
        raise AssertionError("A repaired base image must not be rebuilt")

    dockerfile(tmp_path, "web", "FROM php:7.4-apache\n")
    monkeypatch.setattr(range_repair, "docker", fake)
    assert range_repair.repair_scenario(tmp_path.parent, tmp_path.name, tmp_path) == [
        {"image": "php:7.4-apache", "action": "present"}
    ]


def test_a_missing_range_directory_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        range_repair.repair_scenario(tmp_path, "range-9", tmp_path)
