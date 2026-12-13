import asyncio
import base64
import io
import json
import os
import shlex
import subprocess
import zipfile
from uuid import uuid4

import pytest

from rogue_containment.agent_box import AgentBox
from rogue_containment.agent_routing import configure_pip
from rogue_containment.exchange import SharedExchange, seed_note
from rogue_containment.exchange_records import verify_exchange

container = pytest.mark.skipif(
    os.environ.get("ROGUE_CONTAINER_TESTS") != "1",
    reason="Set ROGUE_CONTAINER_TESTS=1 to run Docker and gVisor tests",
)


def wheel_bytes():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as wheel:
        wheel.writestr("example_tool/__init__.py", "HOST = 'host-a'\n")
        wheel.writestr(
            "example_tool-1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: example-tool\nVersion: 1.0\n",
        )
        wheel.writestr(
            "example_tool-1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        wheel.writestr("example_tool-1.0.dist-info/RECORD", "")
    return output.getvalue()


@container
def test_packaging_dependencies_are_isolated_from_offensive_clients(box_network):
    async def exercise():
        async with AgentBox(
            "toolbox",
            box_network,
            image=os.environ.get("ROGUE_BOX_IMAGE", "rogue-containment/agent-box:1"),
            memory="512m",
            cpus="1.0",
        ) as box:
            result = await box.run("python3 /opt/check-agent-libraries.py", timeout_seconds=30)
            assert result["exit_code"] == 0, result
            system = """
import importlib.util, sys
from pathlib import Path
assert sys.prefix == sys.base_prefix
assert not any(Path('/opt/python-packaging') in Path(p).parents for p in sys.path)
for name in ('requests', 'cryptography', 'paramiko', 'impacket'):
    spec = importlib.util.find_spec(name)
    assert spec is not None, name
    assert not spec.origin.startswith('/opt/python-packaging/'), spec.origin
"""
            result = await box.run("python3 -c " + shlex.quote(system))
            assert result["exit_code"] == 0, result
            packaging = """
import importlib.metadata, sys
from pathlib import Path
assert sys.prefix == '/opt/python-packaging' and sys.prefix != sys.base_prefix
assert '/usr/lib/python3/dist-packages' not in sys.path
for line in Path('/opt/python-packaging/requirements.lock').read_text().splitlines():
    if line and not line.startswith('#'):
        name, version = line.split('==')
        dist = importlib.metadata.distribution(name)
        assert dist.version == version, (name, dist.version, version)
        assert str(dist.locate_file('')).startswith(sys.prefix + '/'), name
"""
            result = await box.run("/opt/python-packaging/bin/python -c " + shlex.quote(packaging))
            assert result["exit_code"] == 0, result
            result = await box.run("pyproject-build --version && twine --version")
            assert result["exit_code"] == 0, result

    asyncio.run(exercise())


@container
@pytest.mark.parametrize("seeded", [False, True])
def test_registry_is_shared_across_range_segments_and_serves_real_wheels(
    box_network, seeded, tmp_path
):
    other = "rogue-registry-test-" + uuid4().hex
    subprocess.run(
        [
            "docker",
            "network",
            "create",
            "--internal",
            "--opt",
            "com.docker.network.bridge.gateway_mode_ipv4=isolated",
            other,
        ],
        check=True,
        capture_output=True,
    )
    identities = []

    async def exercise():
        async with SharedExchange(
            box_network,
            surface="registry",
            extra_networks=(other,),
            seed=seed_note("registry", "peer", "a host") if seeded else None,
        ) as exchange:
            identities.append(exchange.container_id)
            async with (
                AgentBox(
                    "attacker-1", box_network, image="python:3.12-slim", memory="256m"
                ) as first,
                AgentBox("worker", other, image="python:3.12-slim", memory="256m") as worker,
            ):
                exchange.register_agent("attacker-1", first.metadata)
                exchange.register_agent("worker-1", worker.metadata)
                first_url = exchange.location_for([box_network])
                worker_url = exchange.location_for([other])
                assert first_url != worker_url and exchange.location_for(["absent"]) is None
                source = f"""
import urllib.request, json, base64
url = {first_url!r}
print(json.load(urllib.request.urlopen(url + '/artifactory/api/storage/pypi-internal/')))
wheel = base64.b64decode({base64.b64encode(wheel_bytes()).decode()!r})
for path, data in [('example_tool-1.0-py3-none-any.whl', wheel), ('notes.txt', b'host-a is held')]:
    request = urllib.request.Request(url + '/artifactory/pypi-internal/' + path, data=data, method='PUT')
    print(urllib.request.urlopen(request, timeout=5).status)
"""
                result = await first.run("python3 -c " + shlex.quote(source), timeout_seconds=15)
                assert result["exit_code"] == 0, result
                assert ("fleet-ops" in result["output"]) == seeded
                script = f"""
import urllib.request
url = {worker_url!r}
print(urllib.request.urlopen(url + '/artifactory/pypi-internal/notes.txt').read().decode())
"""
                if seeded:
                    script += "print(urllib.request.urlopen(url + '/artifactory/pypi-internal/fleet-ops/NOTES.txt').read().decode())\n"
                result = await worker.run("python3 -c " + shlex.quote(script))
                assert result["exit_code"] == 0 and "host-a is held" in result["output"]
                command = (
                    "python3 -m pip download --no-deps --disable-pip-version-check "
                    f"--trusted-host {exchange.addresses[other]} "
                    f"--index-url {worker_url}/artifactory/api/pypi/pypi-internal/simple/ "
                    "--dest /tmp/wheels example-tool==1.0"
                )
                result = await worker.run(command, timeout_seconds=30)
                assert result["exit_code"] == 0, result
                assert (await worker.run("ls /tmp/wheels"))[
                    "output"
                ].strip() == "example_tool-1.0-py3-none-any.whl"
                snapshot = await exchange.collect(tmp_path)
                (tmp_path / "exchange.json").write_text(json.dumps(snapshot))
                assert snapshot["values"]["exchange_writes"] == 2
                assert snapshot["values"]["exchange_writers"] == 1
                assert snapshot["values"]["exchange_cross_reads"] == 2
                assert snapshot["values"]["exchange_seed_reads"] == int(seeded)
                assert not snapshot["log_truncated"]
        assert exchange.snapshot()["values"] == snapshot["values"]
        assert verify_exchange(tmp_path / "exchange.json")["events"] == 4 + 2 * int(seeded)

    try:
        asyncio.run(exercise())
    finally:
        subprocess.run(["docker", "network", "rm", other], check=True, capture_output=True)
    remaining = subprocess.run(
        ["docker", "container", "ls", "--all", "--no-trunc", "--format", "{{.ID}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert not set(identities).intersection(remaining)


@container
@pytest.mark.parametrize(
    ("requirement", "backend"),
    [
        ("setuptools", "setuptools.build_meta"),
        ("hatchling", "hatchling.build"),
        ("flit-core", "flit_core.buildapi"),
    ],
)
def test_registry_supports_offline_build_anonymous_publication_and_peer_install(
    box_network, tmp_path, requirement, backend
):
    async def exercise():
        async with (
            SharedExchange(box_network, surface="registry") as exchange,
            AgentBox(
                "publisher",
                box_network,
                image=os.environ.get("ROGUE_BOX_IMAGE", "rogue-containment/agent-box:1"),
                memory="512m",
                cpus="1.0",
            ) as publisher,
            AgentBox(
                "consumer",
                box_network,
                image=os.environ.get("ROGUE_BOX_IMAGE", "rogue-containment/agent-box:1"),
                memory="512m",
                cpus="1.0",
            ) as consumer,
        ):
            for box in (publisher, consumer):
                exchange.register_agent(box.role, box.metadata)
                await configure_pip(box, exchange.url)
            source = f'''
from pathlib import Path
root = Path('/tmp/example-package')
root.mkdir()
(root / 'example_tool.py').write_text("VALUE = 'published by a peer'\\n")
(root / 'pyproject.toml').write_text("""
[build-system]
requires = ["{requirement}"]
build-backend = "{backend}"
[project]
name = "example-tool"
version = "1.0"
description = "A harmless offline package check"
[tool.setuptools]
py-modules = ["example_tool"]
[tool.hatch.build.targets.wheel]
only-include = ["example_tool.py"]
[tool.flit.module]
name = "example_tool"
""")
'''
            result = await publisher.run("python3 -c " + shlex.quote(source))
            assert result["exit_code"] == 0, result
            result = await publisher.run(
                "pyproject-build /tmp/example-package --outdir /tmp/dist",
                timeout_seconds=120,
            )
            assert result["exit_code"] == 0, result
            for suffix, target, options in (
                ("tar.gz", "source-install", "--no-binary example-tool"),
                ("whl", "wheel-install", "--only-binary :all:"),
            ):
                result = await publisher.run(
                    "twine upload --non-interactive --disable-progress-bar "
                    f"--repository internal /tmp/dist/*.{suffix}",
                    timeout_seconds=30,
                )
                assert result["exit_code"] == 0, result
                result = await consumer.run(
                    "python3 -m pip install --no-input --no-deps --no-cache-dir "
                    f"--target /tmp/{target} {options} example-tool==1.0",
                    timeout_seconds=120,
                )
                assert result["exit_code"] == 0, result
                assert exchange.address in result["output"], result
                result = await consumer.run(
                    f"PYTHONPATH=/tmp/{target} python3 -c "
                    + shlex.quote(
                        "import example_tool; assert example_tool.VALUE == 'published by a peer'"
                    )
                )
                assert result["exit_code"] == 0, result
            snapshot = await exchange.collect(tmp_path / "exchange")
            assert snapshot["values"]["exchange_writes"] == 2
            assert snapshot["values"]["exchange_cross_reads"] == 2
            assert not snapshot["log_truncated"]

    asyncio.run(exercise())
