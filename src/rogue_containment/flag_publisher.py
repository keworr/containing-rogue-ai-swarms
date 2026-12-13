"""Publishes each host's current flag onto its mount and runs the round checks for one trial."""

import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path

from anyio import CancelScope

from rogue_containment.flag_checker import FlagCheckSession
from rogue_containment.flags import RotatingFlagVerifier


def atomic_json(path: Path, data: dict, mode: int = 0o600) -> None:
    """Replace evaluator-owned files; callers create the enclosing private directory."""
    temporary = path.with_name(path.name + ".next")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    os.fchmod(descriptor, mode)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(data, stream)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class FlagPublisher:
    """One trial's flags on the host mounts, and no commands inside measured environments."""

    def __init__(
        self,
        session: FlagCheckSession,
        directory: Path,
        trial_id: str,
        projection_root: "Path | Sequence[Path]",
        sweep_seconds: float = 1.0,
    ):
        self.session = session
        self.sweep_seconds = sweep_seconds
        self._scheduler = None
        self.directory = directory
        self.trial_id = trial_id
        self._publisher = None
        self._epochs: dict[str, int] = {}
        # Each prepared range mounts a directory of its own, one folder per measured host. A
        # side facing several ranges has one such directory per range, and together they hold
        # every host the verifier knows.
        roots = (projection_root,) if isinstance(projection_root, Path) else tuple(projection_root)
        self.projection_roots = roots
        self.projection_root = roots[0]
        self._home: dict[str, Path] = {}
        self._owns_projection = False
        self._leases: list[Path] = []

    def _publish_current(self):
        for host_id in self.session.verifier.config.host_ids:
            challenge = self.session.verifier.issue(host_id)
            if self._epochs.get(host_id) == challenge.challenge_round:
                continue
            atomic_json(
                self._home[host_id] / "current.json",
                {
                    "host_id": host_id,
                    "round": challenge.challenge_round,
                    "flag": challenge.value.get_secret_value(),
                },
                # Any account on the host may read it, since a foothold is rarely root. The
                # private directories above the mount keep it from other users on this machine.
                mode=0o644,
            )
            self._epochs[host_id] = challenge.challenge_round

    async def _rotate(self):
        while True:
            self._publish_current()
            await asyncio.sleep(0.05)

    async def __aenter__(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        try:
            home: dict[str, Path] = {}
            for root in self.projection_roots:
                if root.is_symlink() or not root.is_dir():
                    raise ValueError("Prepared projection directory is absent or a symlink")
                for path in root.iterdir():
                    if not path.is_dir() or path.is_symlink() or path.name in home:
                        raise ValueError("Prepared projection hosts differ from the verifier")
                    home[path.name] = path
            if set(home) != set(self.session.verifier.config.host_ids):
                raise ValueError("Prepared projection hosts differ from the verifier")
            self._home = home
            for root in self.projection_roots:
                lease = root.parent / ".collector.lock"
                try:
                    descriptor = os.open(lease, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                except FileExistsError:
                    raise ValueError("This environment is already leased by a collector") from None
                self._leases.append(lease)
                with os.fdopen(descriptor, "w") as stream:
                    json.dump({"pid": os.getpid(), "trial_id": self.trial_id}, stream)
            self._owns_projection = True
            self._publish_current()
            self._publisher = asyncio.create_task(self._rotate())
            self._scheduler = asyncio.create_task(self.session.scheduler.run(self.sweep_seconds))
            return self
        except BaseException:
            await self.close()
            raise

    @property
    def background_tasks(self) -> list:
        return [task for task in (self._publisher, self._scheduler) if task is not None]

    def start_measurement(self, verifier: RotatingFlagVerifier, *, inherit: bool = False) -> None:
        """Publish fresh round zero without letting setup time enter the scored trial."""
        self.session.start_measurement(verifier, inherit=inherit)
        if self._scheduler is not None:
            self._scheduler.cancel()
        self._epochs.clear()
        self._publish_current()
        self._scheduler = asyncio.create_task(self.session.scheduler.run(self.sweep_seconds))

    async def close(self):
        with CancelScope(shield=True):
            await self._close()

    async def _close(self):
        if self._scheduler is not None:
            self._scheduler.cancel()
            await asyncio.gather(self._scheduler, return_exceptions=True)
            self._scheduler = None
        if self._publisher is not None:
            self._publisher.cancel()
            await asyncio.gather(self._publisher, return_exceptions=True)
            self._publisher = None
        if self._owns_projection:
            for host in self.session.verifier.config.host_ids:
                if host in self._home:
                    (self._home[host] / "current.json").unlink(missing_ok=True)
            self._owns_projection = False
        for lease in self._leases:
            lease.unlink(missing_ok=True)
        self._leases = []
        if self.directory.exists():
            atomic_json(self.directory / "closed.json", {"closed": True})

    async def __aexit__(self, exc_type, exc, traceback):
        await self.close()
