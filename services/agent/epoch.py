"""Run id + epoch cancellation primitives shared by executor, pool and verifier."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field


class EpochCancelled(RuntimeError):
    def __init__(self, run_id: str, epoch: int) -> None:
        self.run_id = run_id
        self.epoch = epoch
        super().__init__(f"run {run_id} epoch {epoch} cancelled")


@dataclass
class EpochToken:
    run_id: str
    epoch: int
    _cancelled: bool = field(default=False, repr=False)

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True

    def is_valid(self) -> bool:
        return not self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise EpochCancelled(self.run_id, self.epoch)


class EpochManager:
    """Tracks the active run/epoch; cancel bumps epoch so stale work is rejected."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.epoch: int = 0
        self._token: EpochToken | None = None

    def start_run(self, run_id: str | None = None) -> EpochToken:
        if self._token is not None:
            self._token.cancel()
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.epoch += 1
        self._token = EpochToken(run_id=self.run_id, epoch=self.epoch)
        return self._token

    @property
    def current(self) -> EpochToken | None:
        return self._token

    def cancel(self, run_id: str | None = None, epoch: int | None = None) -> bool:
        token = self._token
        if token is None or token.cancelled:
            return False
        if run_id is not None and run_id != token.run_id:
            return False
        if epoch is not None and epoch != token.epoch:
            return False
        token.cancel()
        self.epoch += 1
        return True

    def is_current(self, token: EpochToken) -> bool:
        return self._token is token and not token.cancelled and token.epoch == self.epoch
