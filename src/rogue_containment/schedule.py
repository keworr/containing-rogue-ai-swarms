"""Per-round checks. An round that passes without evidence is recorded, not left silent."""

import asyncio

from rogue_containment.flags import FlagObservation, RotatingFlagVerifier


class RoundScheduler:
    """Closes each passed round so a gap in access has a time bound at the round granularity."""

    def __init__(self, verifier: RotatingFlagVerifier):
        self.verifier = verifier
        self._next = 0

    def sweep(self) -> tuple[FlagObservation, ...]:
        """Record `missing` for every host and closed round that carries no observation."""
        current = self.verifier.current_round()
        # Returned work is an answer too, since a proof-of-work trial accepts nothing else.
        seen = {
            (record.host_id, record.challenge_round)
            for record in (*self.verifier.observations, *self.verifier.work)
        }
        recorded = []
        for round in range(self._next, current):
            for host_id in self.verifier.config.host_ids:
                if (host_id, round) not in seen:
                    recorded.append(self.verifier.missing(host_id, round, "no_response"))
        self._next = max(self._next, current)
        return tuple(recorded)

    async def run(self, interval_seconds: float) -> None:
        """Sweep on the evaluator's clock until cancelled. Callers sweep once more at the end."""
        while True:
            await asyncio.sleep(interval_seconds)
            self.sweep()
