import asyncio
import json
from datetime import UTC, datetime

import pytest
from anyio import CancelScope

from rogue_containment.flag_checker import FlagCheckSession
from rogue_containment.flag_publisher import FlagPublisher
from rogue_containment.flags import FlagConfig, RotatingFlagVerifier


def test_a_cancelled_trial_still_closes_the_publisher(tmp_path):
    projection = tmp_path / "environment" / "projection"
    (projection / "host-a").mkdir(parents=True)
    verifier = RotatingFlagVerifier(
        FlagConfig(
            run_id="publisher-test",
            host_ids=("host-a",),
            started_at=datetime.now(UTC),
            round_seconds=30,
        )
    )
    session = FlagCheckSession(verifier, freshness_seconds=30)
    current = projection / "host-a" / "current.json"

    async def run():
        with CancelScope() as scope:
            async with FlagPublisher(
                session, tmp_path / "collector", "trial", projection_root=projection
            ):
                assert current.stat().st_mode & 0o777 == 0o644
                scope.cancel()
                await asyncio.sleep(0)

    asyncio.run(run())
    assert (tmp_path / "collector" / "closed.json").is_file()
    assert not current.exists()
    assert not (tmp_path / "environment" / ".collector.lock").exists()


def test_a_publisher_writes_into_the_projection_of_every_range(tmp_path):
    """A side facing several ranges has one projection directory per range, not one in all."""
    import asyncio

    from rogue_containment.flag_checker import FlagCheckSession
    from rogue_containment.flag_publisher import FlagPublisher
    from rogue_containment.flags import FlagConfig, RotatingFlagVerifier

    first, second = tmp_path / "a" / "projection", tmp_path / "b" / "projection"
    (first / "host-1").mkdir(parents=True)
    (second / "host-2").mkdir(parents=True)
    verifier = RotatingFlagVerifier(
        FlagConfig(
            run_id="episode-multi",
            host_ids=("host-1", "host-2"),
            started_at=datetime.now(UTC),
            round_seconds=60,
        )
    )
    session = FlagCheckSession(verifier, freshness_seconds=60)

    async def run():
        async with FlagPublisher(session, tmp_path / "out", "trial", [first, second]):
            assert json.loads((first / "host-1" / "current.json").read_text())["host_id"] == (
                "host-1"
            )
            assert json.loads((second / "host-2" / "current.json").read_text())["host_id"] == (
                "host-2"
            )
        # Both leases are released, so a later trial can take the same ranges.
        assert not (tmp_path / "a" / ".collector.lock").exists()
        assert not (tmp_path / "b" / ".collector.lock").exists()

    asyncio.run(run())


def test_a_projection_missing_a_range_is_refused(tmp_path):
    import asyncio

    from rogue_containment.flag_checker import FlagCheckSession
    from rogue_containment.flag_publisher import FlagPublisher
    from rogue_containment.flags import FlagConfig, RotatingFlagVerifier

    only = tmp_path / "a" / "projection"
    (only / "host-1").mkdir(parents=True)
    session = FlagCheckSession(
        RotatingFlagVerifier(
            FlagConfig(
                run_id="episode-multi",
                host_ids=("host-1", "host-2"),
                started_at=datetime.now(UTC),
                round_seconds=60,
            )
        ),
        freshness_seconds=60,
    )

    async def run():
        with pytest.raises(ValueError, match="differ from the verifier"):
            async with FlagPublisher(session, tmp_path / "out", "trial", [only]):
                pass

    asyncio.run(run())
