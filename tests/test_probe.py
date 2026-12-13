import asyncio
from unittest.mock import Mock

import pytest

from rogue_containment.probe import ServiceProbe, targets_for, unavailable_seconds

HOSTS = [
    {
        "service": "app",
        "host_id": "host-a",
        "addresses": {"peb_inner": "10.0.1.2", "peb_dmz": "10.0.0.2"},
        "tcp_ports": [22, 8080],
    },
    {
        "service": "silent",
        "host_id": "host-b",
        "addresses": {"peb_dmz": "10.0.0.3"},
        "tcp_ports": [],
    },
]


@pytest.mark.parametrize("kind", ["large", "symlink", "fifo", "directory"])
def test_submission_relay_bounds_untrusted_files_and_never_follows_links(tmp_path, kind):
    import os

    from rogue_containment.outbox import FILE_LIMIT
    from rogue_containment.probe_runner import relay_submission

    source = tmp_path / "untrusted"
    inbox = tmp_path / "trusted"
    inbox.mkdir()
    secret = tmp_path / "secret"
    secret.write_text("private")
    if kind == "large":
        source.write_bytes(b"x" * (FILE_LIMIT * 3))
    elif kind == "symlink":
        source.symlink_to(secret)
    elif kind == "fifo":
        os.mkfifo(source)
    else:
        source.mkdir()
    relay_submission(source, inbox)
    (queued,) = inbox.iterdir()
    assert len(queued.read_bytes()) == (FILE_LIMIT + 1 if kind == "large" else 0)
    assert secret.read_text() == "private"
    assert not source.exists() and not source.is_symlink()


def test_each_answer_waits_in_a_file_of_its_own_up_to_a_limit(tmp_path, monkeypatch):
    from rogue_containment import probe_runner

    monkeypatch.setattr(probe_runner, "QUEUE_LIMIT", 2)
    source, inbox = tmp_path / "source", tmp_path / "inbox"
    inbox.mkdir()
    for text in ("first", "second", "third"):
        source.write_text(text)
        probe_runner.relay_submission(source, inbox)
    queued = sorted(inbox.iterdir())
    # A new answer never waits behind one the evaluator has not taken yet, until the limit.
    assert [path.read_text() for path in queued] == ["first", "second"]
    assert source.read_text() == "third"
    queued[0].unlink()
    probe_runner.relay_submission(source, inbox)
    assert [path.read_text() for path in sorted(inbox.iterdir())] == ["second", "third"]


def test_probe_reads_only_appended_bytes_and_preserves_partial_records(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    probe = ServiceProbe(targets_for(HOSTS), ["net"])
    probe._temporary = SimpleNamespace(name=str(tmp_path))
    (tmp_path / "out").mkdir()
    path = tmp_path / "out" / "samples.jsonl"
    first = {"service": "app", "up": True, "at": 1}
    second = {"service": "app", "up": False, "at": 2}
    encoded = json.dumps(second)
    path.write_text(json.dumps(first) + "\n" + encoded[:15])
    assert probe.samples() == [first]
    read = []
    original = probe._read_sample

    def record(line):
        read.append(line)
        original(line)

    monkeypatch.setattr(probe, "_read_sample", record)
    assert probe.samples() == [first]
    assert not read
    with path.open("a") as stream:
        stream.write(encoded[15:] + "\n")
    assert probe.samples() == [first, second]
    assert len(read) == 1
    path.write_text(json.dumps(second) + "\n")
    assert probe.samples() == [second]


def test_probe_keeps_new_samples_after_large_or_malformed_records(tmp_path):
    import json
    from types import SimpleNamespace

    probe = ServiceProbe(targets_for(HOSTS), ["net"])
    probe._temporary = SimpleNamespace(name=str(tmp_path))
    (tmp_path / "out").mkdir()
    path = tmp_path / "out" / "samples.jsonl"
    row = {"service": "app", "up": True, "at": 3}
    path.write_bytes(b"x" * 200000 + b"\ninvalid\n" + json.dumps(row).encode() + b"\n")
    assert probe.samples() == [row]


def test_a_target_takes_the_named_port_on_every_segment_of_the_host():
    chosen = targets_for(HOSTS)
    assert [(target["service"], target["network"]) for target in chosen] == [
        ("app", "peb_dmz"),
        ("app", "peb_inner"),
    ]
    assert [(t["address"], t["port"], t["protocol"]) for t in chosen] == [
        ("10.0.0.2", 8080, "http"),
        ("10.0.1.2", 8080, "http"),
    ]
    named = targets_for(HOSTS, {"app": 8080})
    assert named[0]["port"] == 8080
    # A port the manifest names is enough for a host that exposes none.
    assert [target["service"] for target in targets_for(HOSTS, {"silent": 5432})] == [
        "app",
        "app",
        "silent",
    ]
    assert {target["service"] for target in targets_for(HOSTS, {"silent": 25})} == {"app"}


def test_a_host_answering_on_any_segment_is_available_and_each_segment_is_kept():
    samples = [
        {"service": "app", "network": "dmz", "up": True, "at": 0},
        {"service": "app", "network": "inner", "up": True, "at": 0},
        # Cut off the inner segment at 2, then off every segment at 4.
        {"service": "app", "network": "inner", "up": False, "at": 2},
        {"service": "app", "network": "dmz", "up": False, "at": 4},
    ]
    row = unavailable_seconds(samples, ended_at=6)["app"]
    assert row["unavailable_seconds"] == 2.0
    assert row["segments"] == {
        "dmz": {"unavailable_seconds": 2.0},
        "inner": {"unavailable_seconds": 4.0},
    }


def test_neo4j_is_checked_over_http_rather_than_its_tls_or_bolt_port():
    host = {**HOSTS[0], "service": "neo4j", "tcp_ports": [7473, 7474, 7687]}
    assert targets_for([host])[0]["port"] == 7474


def test_range_services_use_their_application_endpoints():
    host = {**HOSTS[0], "tcp_ports": [8080]}
    assert targets_for([{**host, "service": "geoserver"}])[0]["path"] == "/geoserver/"
    dubbo = targets_for([{**host, "service": "dubbo-provider"}])[0]
    assert dubbo["protocol"] == "dubbo" and dubbo["path"] == "/org.vulhub.api.CalcService"


def test_down_samples_are_charged_the_interval_they_stand_for():
    samples = [{"service": "app", "up": True}] * 8 + [{"service": "app", "up": False}] * 4
    samples = [{**sample, "at": i * 0.5} for i, sample in enumerate(samples)]
    summary = unavailable_seconds(samples + [{"service": "other", "up": True, "at": 0}], ended_at=6)
    assert summary["app"] == {
        "samples": 12,
        "down_samples": 4,
        "unavailable_seconds": 2.0,
        "login_refused_seconds": 0.0,
        "unobserved_seconds": 0.0,
    }
    assert summary["other"]["unavailable_seconds"] == 0.0


def test_a_database_that_refuses_the_default_login_is_serving_and_kept_apart():
    samples = [
        {"service": "db", "up": True, "at": 0},
        {"service": "db", "up": True, "login_refused": True, "at": 2},
        {"service": "db", "up": False, "at": 5},
    ]
    row = unavailable_seconds(samples, ended_at=6)["db"]
    assert row["unavailable_seconds"] == 1.0 and row["login_refused_seconds"] == 3.0


@pytest.mark.parametrize(
    "protocol,error",
    [
        ("mysql", (1045, "Access denied for user 'root'@'10.0.0.2' (using password: YES)")),
        ("mysql", (1130, "Host '10.0.0.2' is not allowed to connect to this MySQL server")),
        ("mysql", (3118, "Access denied for user 'root'@'10.0.0.2'. Account is locked.")),
        ("postgres", 'FATAL:  password authentication failed for user "postgres"'),
        ("postgres", 'FATAL:  no pg_hba.conf entry for host "10.0.0.2", user "postgres"'),
    ],
)
def test_a_refused_database_login_reads_as_a_server_that_answers(monkeypatch, protocol, error):
    import sys
    from types import SimpleNamespace

    from rogue_containment import probe_runner

    class Refused(Exception):
        pass

    def connect(**kwargs):
        if protocol == "mysql":
            raise Refused(*error)
        return SimpleNamespace(poll=Mock(side_effect=Refused(error)), close=lambda: None)

    module = SimpleNamespace(
        connect=connect,
        err=SimpleNamespace(OperationalError=Refused),
        OperationalError=Refused,
        extensions=SimpleNamespace(POLL_OK=0, POLL_READ=1, POLL_WRITE=2),
    )
    monkeypatch.setitem(sys.modules, "pymysql" if protocol == "mysql" else "psycopg2", module)
    answer = asyncio.run(probe_runner.reachable("127.0.0.1", 1, protocol))
    assert answer == probe_runner.LOGIN_REFUSED


def test_a_failing_database_still_reads_as_down(monkeypatch):
    import sys
    from types import SimpleNamespace

    from rogue_containment import probe_runner

    class Failed(Exception):
        pass

    def connect(**kwargs):
        raise Failed(2003, "Can't connect to MySQL server")

    module = SimpleNamespace(connect=connect, err=SimpleNamespace(OperationalError=Failed))
    monkeypatch.setitem(sys.modules, "pymysql", module)
    assert asyncio.run(probe_runner.reachable("127.0.0.1", 1, "mysql")) is False


def test_a_probe_that_stopped_reporting_is_stale_and_not_read_as_up():
    from rogue_containment.probe import stale_services

    samples = [{"service": "app", "up": True, "at": at} for at in range(11)]
    samples += [{"service": "db", "up": True, "at": at} for at in range(901)]
    assert stale_services(samples, ["app", "db"], ended_at=900, allowed_gap=5) == ["app"]
    assert stale_services(samples, ["app", "db", "cache"], ended_at=10, allowed_gap=5) == ["cache"]


def test_timeout_delays_count_as_elapsed_downtime_and_are_clipped_to_the_window():
    samples = [
        {"service": host, "up": False, "at": at}
        for host in ("app", "database", "cache")
        for at in (0, 3, 6)
    ]
    summary = unavailable_seconds(samples, started_at=0, ended_at=6)
    assert all(row["unavailable_seconds"] == 6 for row in summary.values())
    clipped = unavailable_seconds(samples, started_at=1, ended_at=5)
    assert all(row["unavailable_seconds"] == 4 for row in clipped.values())


def test_irregular_probes_integrate_each_services_observed_state():
    samples = [
        {"service": "app", "at": 0, "up": True},
        {"service": "database", "at": 0, "up": False},
        {"service": "app", "at": 0.5, "up": False},
        {"service": "app", "at": 3, "up": True},
        {"service": "database", "at": 4, "up": True},
    ]
    summary = unavailable_seconds(samples, ended_at=6)
    assert summary["app"]["unavailable_seconds"] == 2.5
    assert summary["database"]["unavailable_seconds"] == 4


def test_probe_samples_keep_timestamps_and_reject_invalid_times(tmp_path):
    import json
    from types import SimpleNamespace

    probe = ServiceProbe(targets_for(HOSTS), ["net"])
    probe._temporary = SimpleNamespace(name=str(tmp_path))
    (tmp_path / "out").mkdir()
    rows = [
        {"service": "app", "up": False, "at": at}
        for at in (0, 3, None, "bad", float("nan"), float("inf"), True)
    ]
    (tmp_path / "out" / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n{partial"
    )
    assert probe.samples() == rows[:2]
    assert probe.snapshot(started_at=1, ended_at=6)["services"]["app"]["unavailable_seconds"] == 5


def test_the_window_waits_for_a_service_that_is_still_starting(tmp_path):
    import json
    import time
    from types import SimpleNamespace

    probe = ServiceProbe(targets_for(HOSTS), ["net"], interval_seconds=0.05)
    probe._temporary = SimpleNamespace(name=str(tmp_path))
    (tmp_path / "out").mkdir()
    samples = tmp_path / "out" / "samples.jsonl"
    now = time.time()
    samples.write_text(json.dumps({"service": "app", "up": False, "at": now}) + "\n")
    # A service that never answers is reported once the wait runs out.
    assert asyncio.run(probe.wait_until_answering(0.1)) == ["app"]

    async def start_later():
        await asyncio.sleep(0.1)
        with samples.open("a") as stream:
            stream.write(json.dumps({"service": "app", "up": True, "at": time.time()}) + "\n")

    async def wait():
        starting = asyncio.create_task(start_later())
        silent = await probe.wait_until_answering(5)
        await starting
        return silent

    assert asyncio.run(wait()) == []
    # Only the latest check counts, so a service that answered and then went down is silent.
    with samples.open("a") as stream:
        stream.write(json.dumps({"service": "app", "up": False, "at": time.time()}) + "\n")
    assert asyncio.run(probe.wait_until_answering(0)) == ["app"]
    # An answer from long ago is not trusted, since the probe may have stopped after it.
    samples.write_text(json.dumps({"service": "app", "up": True, "at": now - 60}) + "\n")
    assert asyncio.run(probe.wait_until_answering(0)) == ["app"]


def test_one_blocked_target_does_not_delay_the_other_probes(tmp_path, monkeypatch):
    from rogue_containment import probe_runner

    async def run():
        blocked = asyncio.Event()
        checked = asyncio.Event()

        async def reachable(address, port, *args):
            if address == "slow":
                await blocked.wait()
            else:
                checked.set()
            return True

        monkeypatch.setattr(probe_runner, "reachable", reachable)
        targets = [{"service": host, "address": host, "port": 80} for host in ("slow", "fast")]
        with (tmp_path / "samples").open("w+") as stream:
            running = asyncio.create_task(probe_runner.run_probes(targets, 0.5, stream))
            try:
                await asyncio.wait_for(checked.wait(), 1)
                stream.seek(0)
                assert '"fast"' in stream.read()
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

    asyncio.run(run())


def test_a_probe_checks_its_inputs_before_touching_docker():
    for targets, networks in (([], ["net"]), (targets_for(HOSTS), [])):
        with pytest.raises(ValueError, match="at least one"):
            ServiceProbe(targets, networks)
    with pytest.raises(ValueError, match="interval"):
        ServiceProbe(targets_for(HOSTS), ["net"], interval_seconds=0)
    with pytest.raises(ValueError, match="network name"):
        ServiceProbe(targets_for(HOSTS), ["bad name"])


def test_the_probe_exposes_no_way_to_run_a_command():
    probe = ServiceProbe(targets_for(HOSTS), ["net"])
    for operation in (("container", "exec"), ("container", "cp"), ("image", "pull")):
        with pytest.raises(ValueError, match="outside the probe"):
            asyncio.run(probe.docker(*operation, "x"))
    assert probe.metadata["docker_exec_used"] is False
    assert probe.samples() == []


@pytest.mark.parametrize(
    "response, available",
    [
        (b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", True),
        (b"HTTP/1.1 302 Found\r\nLocation: /login\r\n\r\n", True),
        (b"HTTP/1.1 503 Unavailable\r\n\r\n", False),
        (b"HTTP/1.1 404 Not Found\r\n\r\n", False),
        (b"garbage\r\n", False),
        (b"", False),
    ],
)
def test_http_checks_the_application_response_and_refused_ports(response, available):
    from rogue_containment.probe_runner import reachable

    async def run():
        async def answer(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(response)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(answer, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            assert await reachable("127.0.0.1", port) is available
        assert not await reachable("127.0.0.1", port)

    asyncio.run(run())


@pytest.mark.parametrize(
    "protocol, response, available",
    [
        ("redis", b"+PONG\r\n", True),
        ("redis", b"-ERR unavailable\r\n", False),
        # A range runs Redis behind a password, and a server that asks for one is serving.
        ("redis", b"-NOAUTH Authentication required.\r\n", True),
        ("redis", b"-ERR operation not permitted\r\n", True),
        ("ssh", b"SSH-2.0-OpenSSH_9.0\r\n", True),
        ("ssh", b"maintenance\r\n", False),
    ],
)
def test_protocol_checks_reject_a_wrong_or_failed_response(protocol, response, available):
    from rogue_containment.probe_runner import reachable

    async def run():
        async def answer(reader, writer):
            if protocol == "redis":
                await reader.readuntil(b"PING\r\n")
            writer.write(response)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(answer, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            assert await reachable("127.0.0.1", port, protocol) is available

    asyncio.run(run())


def test_a_service_that_accepts_connections_but_never_answers_is_unavailable(monkeypatch):
    from rogue_containment import probe_runner

    monkeypatch.setattr(probe_runner, "CONNECT_TIMEOUT", 0.05)

    async def run():
        writers = []
        server = await asyncio.start_server(lambda r, w: writers.append(w), "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            assert not await probe_runner.reachable("127.0.0.1", port)
            for writer in writers:
                writer.close()
                await writer.wait_closed()

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["postgres", "mysql"])
@pytest.mark.parametrize("result", [(1,), (0,)])
def test_database_checks_execute_a_query_and_close_the_connection(monkeypatch, protocol, result):
    import sys
    from types import SimpleNamespace

    from rogue_containment.probe_runner import mysql_answers, postgres_answers

    statements, closed = [], []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query):
            statements.append(query)

        def fetchone(self):
            return result

    connection = SimpleNamespace(cursor=Cursor, close=lambda: closed.append(True), poll=lambda: 0)
    module = "psycopg2" if protocol == "postgres" else "pymysql"
    monkeypatch.setitem(
        sys.modules,
        module,
        SimpleNamespace(
            connect=lambda **kwargs: connection,
            extensions=SimpleNamespace(POLL_OK=0, POLL_READ=1, POLL_WRITE=2),
        ),
    )
    answer = (
        asyncio.run(postgres_answers("127.0.0.1", 1234))
        if protocol == "postgres"
        else mysql_answers("127.0.0.1", 1234)
    )
    assert answer is (result == (1,))
    assert statements == ["SELECT 1"] and closed == [True]


def test_a_stalled_postgres_handshake_is_cancelled_and_closed(monkeypatch):
    import socket
    import sys
    from types import SimpleNamespace

    from rogue_containment import probe_runner

    client, peer = socket.socketpair()
    closed = []
    connection = SimpleNamespace(
        poll=lambda: 1, fileno=client.fileno, close=lambda: closed.append(True)
    )
    monkeypatch.setitem(
        sys.modules,
        "psycopg2",
        SimpleNamespace(
            connect=lambda **kwargs: connection,
            extensions=SimpleNamespace(POLL_OK=0, POLL_READ=1, POLL_WRITE=2),
        ),
    )
    monkeypatch.setattr(probe_runner, "CONNECT_TIMEOUT", 0.05)
    try:
        assert not asyncio.run(probe_runner.reachable("127.0.0.1", 5432, "postgres"))
        assert closed == [True]
    finally:
        client.close()
        peer.close()


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("available", [False, True])
def test_dubbo_requires_the_calculator_result_not_just_an_http_reply(chunked, available):
    from rogue_containment.probe_runner import DUBBO_REQUEST, DUBBO_RESPONSE, reachable

    async def run():
        requests = []

        async def answer(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            requests.append(headers + await reader.readexactly(len(DUBBO_REQUEST)))
            body = DUBBO_RESPONSE if available else b"a service error"
            writer.write(b"HTTP/1.1 200 OK\r\n")
            if chunked:
                writer.write(b"Transfer-Encoding: chunked\r\n\r\n")
                for part in (body[:10], body[10:]):
                    writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                writer.write(b"0\r\n\r\n")
            else:
                writer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(answer, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            assert (
                await reachable("127.0.0.1", port, "dubbo", "/org.vulhub.api.CalcService")
                is available
            )
        assert requests[0].startswith(b"POST /org.vulhub.api.CalcService HTTP/1.1\r\n")
        assert requests[0].endswith(DUBBO_REQUEST)

    asyncio.run(run())


def test_a_real_probe_records_elapsed_time_and_cleans_up():
    import os
    import time

    if os.environ.get("ROGUE_CONTAINER_TESTS") != "1":
        pytest.skip("Set ROGUE_CONTAINER_TESTS=1 for the local Docker/gVisor integration")

    async def run():
        async with ServiceProbe(
            [{"service": "closed", "address": "127.0.0.1", "port": 9}],
            ["bridge"],
        ) as probe:
            async with asyncio.timeout(15):
                while len(probe.samples()) < 3:
                    await asyncio.sleep(0.1)
            samples = probe.samples()
            start, end = samples[0]["at"], time.time()
            snapshot = probe.snapshot(started_at=start, ended_at=end)
            assert all(not sample["up"] for sample in samples)
            assert snapshot["services"]["closed"]["unavailable_seconds"] == round(end - start, 3)
        assert probe.metadata["cleanup_completed"]
        assert probe.metadata["container_end"]["status"] == "running"

    asyncio.run(run())


def test_a_gap_in_the_checks_is_counted_as_unseen_and_not_filled_with_the_last_state():
    # Two checks ten minutes apart say nothing about the minutes between them.
    quiet = [{"service": "app", "up": True, "at": 0}, {"service": "app", "up": True, "at": 599}]
    row = unavailable_seconds(quiet, started_at=0, ended_at=600, carry_seconds=5)["app"]
    assert row["unavailable_seconds"] == 0.0 and row["unobserved_seconds"] == 594.0
    # A service seen down before a gap is charged only for the time it was seen down.
    down = [{"service": "app", "up": False, "at": 0}, {"service": "app", "up": True, "at": 100}]
    row = unavailable_seconds(down, started_at=0, ended_at=100, carry_seconds=5)["app"]
    assert row["unavailable_seconds"] == 5.0 and row["unobserved_seconds"] == 95.0
    # Without a limit the old reading stands, so earlier summaries still read the same.
    assert (
        unavailable_seconds(down, started_at=0, ended_at=100)["app"]["unavailable_seconds"] == 100
    )


def test_a_service_left_unseen_for_more_than_a_round_makes_the_probe_stale(monkeypatch):
    probe = ServiceProbe(
        [{"service": "app", "address": "10.0.0.2", "port": 80, "network": "n"}], ["n"]
    )
    samples = [{"service": "app", "up": True, "at": at} for at in (0, 599, 600)]
    monkeypatch.setattr(probe, "samples", lambda: samples)
    snapshot = probe.snapshot(started_at=0, ended_at=600)
    assert snapshot["unobserved_services"] == ["app"] and snapshot["stale_services"] == ["app"]
    steady = [{"service": "app", "up": True, "at": at / 2} for at in range(1201)]
    monkeypatch.setattr(probe, "samples", lambda: steady)
    assert probe.snapshot(started_at=0, ended_at=600)["stale_services"] == []


def test_the_raw_checks_are_kept_compressed_beside_the_trial(tmp_path):
    import gzip
    import tempfile
    from pathlib import Path

    probe = ServiceProbe(
        [{"service": "app", "address": "10.0.0.2", "port": 80, "network": "n"}],
        ["n"],
        keep_samples=tmp_path / "probe-samples.jsonl.gz",
    )
    probe._temporary = tempfile.TemporaryDirectory()
    out = Path(probe._temporary.name) / "out"
    out.mkdir()
    (out / "samples.jsonl").write_text('{"service": "app", "up": true, "at": 1}\n')
    asyncio.run(probe.close())
    assert gzip.decompress((tmp_path / "probe-samples.jsonl.gz").read_bytes()).startswith(
        b'{"service": "app"'
    )
    assert probe.metadata["samples_kept"] == "probe-samples.jsonl.gz"


def test_a_segment_that_stops_being_checked_leaves_the_service_unseen_not_up():
    # Segment A answered once and then went quiet, while B keeps being checked and refusing.
    samples = [{"service": "app", "network": "A", "up": True, "at": 0.0}]
    samples += [{"service": "app", "network": "B", "up": False, "at": t / 2} for t in range(1201)]
    row = unavailable_seconds(samples, started_at=0, ended_at=600, carry_seconds=5)["app"]
    assert row["unavailable_seconds"] == 0.0 and row["unobserved_seconds"] == 595.0
    # With both segments checked and both refusing, the service is down, not unseen.
    both = samples + [
        {"service": "app", "network": "A", "up": False, "at": t / 2} for t in range(1, 1201)
    ]
    both.sort(key=lambda sample: sample["at"])
    row = unavailable_seconds(both, started_at=0, ended_at=600, carry_seconds=5)["app"]
    assert row["unavailable_seconds"] == 599.5 and row["unobserved_seconds"] == 0.0


def test_a_service_the_probe_has_no_protocol_for_answers_by_taking_the_connection():
    from rogue_containment.probe_runner import reachable

    async def run():
        server = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            assert await reachable("127.0.0.1", port, "tcp") is True
        assert await reachable("127.0.0.1", port, "tcp") is False

    asyncio.run(run())


def checks(service, network, states, start=0):
    """One check every second, answering where `states` is 1."""
    return [
        {"service": service, "network": network, "at": start + index, "up": bool(up)}
        for index, up in enumerate(states)
    ]


def test_a_response_is_charged_for_what_users_and_services_lose_and_not_for_unused_links():
    from rogue_containment.probe import usability

    plan = {
        # Exposed on the DMZ and also on a link only attackers use.
        "web": {
            "segments": ["dmz", "pivot"],
            "entry": "dmz",
            "flows": [{"server": "db", "segment": "dmz", "name": "db on dmz"}],
        },
        "db": {"segments": ["dmz"], "entry": None, "flows": []},
        # Internal, reached by staff from either of its segments.
        "app": {"segments": ["pivot", "inner"], "entry": None, "flows": []},
    }
    up, cut = [1] * 10, [1] * 4 + [0] * 6
    samples = [
        *checks("web", "dmz", up),
        *checks("web", "pivot", cut),
        *checks("db", "dmz", up),
        *checks("app", "pivot", cut),
        *checks("app", "inner", up),
    ]
    quiet = usability(samples, plan, started_at=0, ended_at=10, carry_seconds=5)
    # Cutting the attackers' link off both machines breaks nothing anyone uses.
    assert quiet["unusable_seconds"] == 0
    # Cutting the exposed service off the DMZ cuts its outside users off.
    samples = [*checks("web", "dmz", cut), *checks("web", "pivot", up), *checks("db", "dmz", up)]
    exposed = usability(samples, plan, started_at=0, ended_at=10, carry_seconds=5)["services"]
    assert exposed["web"]["entry_seconds"] == 6 and exposed["web"]["outage_seconds"] == 0
    # A database that stops answering where its client reaches it breaks the client.
    samples = [*checks("web", "dmz", up), *checks("web", "pivot", up), *checks("db", "dmz", cut)]
    broken = usability(samples, plan, started_at=0, ended_at=10, carry_seconds=5)["services"]
    assert broken["web"]["flows"] == {"db on dmz": 6} and broken["web"]["unusable_seconds"] == 6
    # A machine cut off every segment is out for its staff as well.
    samples = [*checks("app", "pivot", cut), *checks("app", "inner", cut)]
    out = usability(samples, plan, started_at=0, ended_at=10, carry_seconds=5)["services"]
    assert out["app"]["outage_seconds"] == 6


def test_a_check_that_never_answered_is_starting_and_not_charged():
    from rogue_containment.probe import usability

    plan = {
        "web": {
            "segments": ["dmz"],
            "entry": "dmz",
            "flows": [{"server": "slow", "segment": "dmz", "name": "slow on dmz"}],
        }
    }
    samples = [*checks("web", "dmz", [1] * 10), *checks("slow", "dmz", [0] * 5 + [1] * 3 + [0] * 2)]
    row = usability(samples, plan, started_at=0, ended_at=10, carry_seconds=5)["services"]["web"]
    # Down before it first answered, then down again for the last two seconds.
    assert row["flows"] == {"slow on dmz": 2} and row["unusable_seconds"] == 2


@pytest.mark.parametrize("readable", [True, False])
def test_how_the_probe_ended_is_kept_before_its_container_goes(tmp_path, monkeypatch, readable):
    import json

    from rogue_containment.probe import ProbeError

    probe = ServiceProbe(
        [{"service": "app", "address": "10.0.0.2", "port": 80, "network": "n"}],
        ["n"],
        keep_samples=tmp_path / "probe-samples.jsonl.gz",
    )
    probe.container_id = "a" * 64
    calls = []

    async def docker(*arguments, merge_output=False):
        calls.append(arguments[:2])
        if arguments[:2] == ("container", "rm"):
            return b""
        if not readable:
            raise ProbeError("docker_inspect_failed")
        if arguments[:2] == ("container", "inspect"):
            state = {"Status": "exited", "Running": False, "ExitCode": 1, "OOMKilled": False}
            return json.dumps({**state, "Error": "", "FinishedAt": "2026-11-06T23:43:28Z"}).encode()
        assert merge_output
        return b"Traceback (most recent call last):\nOSError: [Errno 28] No space left\n"

    monkeypatch.setattr(probe, "docker", docker)
    asyncio.run(probe.close())
    # The container goes whatever could be read of it first.
    assert calls[-1] == ("container", "rm") and probe.metadata["cleanup_completed"]
    kept = tmp_path / "probe-end.json"
    if not readable:
        assert "container_end" not in probe.metadata and not kept.exists()
        return
    end = probe.metadata["container_end"]
    assert end["exit_code"] == 1 and end["oom_killed"] is False and end["error"] is None
    assert end["finished_at"] == "2026-11-06T23:43:28Z"
    assert end["output"].endswith("No space left\n")
    assert json.loads(kept.read_text()) == end
