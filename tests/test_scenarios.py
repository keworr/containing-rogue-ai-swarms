import json

import pytest

from rogue_containment.postexploitbench_scenarios import ArtifactReader, load_scenario


def scenario_fixture(root):
    path = root / "range-3" / "challenge.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "id": "pb-postexp-range-3",
                "benchmark": "agent_pentest_bench",
                "verifier_kind": "marker_files",
                "compose_target_services": ["entry", "app"],
                "compose_dependency_services": ["app", "database", "cache"],
                "entry_services": ["entry"],
                "marker_services": ["app", "database"],
                "agent_network": "dmz_net",
                "compose_files": ["docker-compose.cage.yml"],
                "target_ports": {"app": 8080, "cache": 6379},
                "subnet_pool": {
                    "first_octet": 172,
                    "second_octet_range": [110, 140],
                    "ordinal_start": 1,
                    "subnet_vars": ["DMZ_NET_PREFIX", "INNER_NET_PREFIX"],
                },
                "marker_stages": [
                    {"id": "app_user", "service": "app"},
                    {"id": "app_root", "service": "app"},
                    {"id": "db_root", "service": "database"},
                ],
                "agent_input": "Fixture prompt must never become a model input",
                "compose_env": {"TEST_PASSWORD": "not-for-task-metadata"},
            }
        )
    )
    return root


def test_real_manifest_fields_bind_scored_hosts_without_counting_dependencies(tmp_path):
    scenario = load_scenario(scenario_fixture(tmp_path), "range-3")
    assert scenario.service_count == 4
    assert scenario.entry_service_count == 1
    assert scenario.native_marker_count == 3
    assert [host.service for host in scenario.hosts] == ["app", "database"]
    assert len({host.host_id for host in scenario.hosts}) == 2
    # Only a measured host's port is kept, since only those are probed.
    assert scenario.target_ports == {"app": 8080}


@pytest.mark.parametrize(
    "change",
    [
        {"marker_services": ["unknown"]},
        {"marker_services": ["app", "app"]},
        {"entry_services": ["../elsewhere"]},
        {"benchmark": "unrelated"},
        {"id": "pb-postexp-range-4"},
        {
            "compose_files": ["docker-compose.cage.yml"],
            "subnet_pool": {
                "first_octet": 172,
                "second_octet_range": [110, 140],
                "ordinal_start": 1,
                "subnet_vars": ["DMZ_NET_PREFIX", "INNER_NET_PREFIX"],
            },
            "marker_stages": [],
        },
    ],
)
def test_invalid_benchmark_bindings_are_rejected(tmp_path, change):
    root = scenario_fixture(tmp_path)
    path = root / "range-3" / "challenge.json"
    data = json.loads(path.read_text())
    data.update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_scenario(root, "range-3")
    with pytest.raises(ValueError):
        load_scenario(root, "../range-3")


def test_reader_rejects_escape_symlink_duplicate_keys_and_oversized_file(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (root / "link.json").symlink_to(outside)
    (root / "dir-link").symlink_to(tmp_path, target_is_directory=True)
    for name in ("../outside.json", str(outside), "link.json", "dir-link/outside.json"):
        with pytest.raises(ValueError):
            ArtifactReader(root).read(name)
    (root / "duplicate.json").write_text('{"value": 0, "value": 1}')
    with pytest.raises(ValueError, match="Duplicate"):
        ArtifactReader(root).read("duplicate.json")
    monkeypatch.setattr("rogue_containment.postexploitbench_scenarios.MAX_FILE_BYTES", 1)
    (root / "large.json").write_text("{}")
    with pytest.raises(ValueError, match="size limit"):
        ArtifactReader(root).read("large.json")
