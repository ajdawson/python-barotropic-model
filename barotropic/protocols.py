from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol


class AnyModelProtocol(Protocol):
    @property
    def dt(self) -> int: ...

    @property
    def time(self) -> int: ...

    @property
    def datetime(self) -> datetime: ...

    @property
    def state(self) -> Any: ...


class ForwardModel(AnyModelProtocol, Protocol):
    def step(self) -> None: ...


class AdjointModel(AnyModelProtocol, Protocol):
    def adjoint_step(self) -> None: ...
