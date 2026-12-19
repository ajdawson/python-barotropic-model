from __future__ import annotations

from datetime import datetime as builtin_datetime
from datetime import timedelta
from typing import Any, Protocol


class AnyModelProtocol(Protocol):
    @property
    def dt(self) -> timedelta: ...

    @property
    def datetime(self) -> builtin_datetime: ...

    @property
    def state(self) -> Any: ...


class ForwardModel(AnyModelProtocol, Protocol):
    def step(self) -> None: ...


class AdjointModel(AnyModelProtocol, Protocol):
    def adjoint_step(self) -> None: ...
