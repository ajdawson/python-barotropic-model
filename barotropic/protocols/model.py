from __future__ import annotations

from typing import Any, Protocol

from ..io import IOProvider, IState


class ForwardModel(Protocol):
    @property
    def dt(self) -> int: ...

    @property
    def time(self) -> int: ...

    @property
    def state(self) -> Any: ...

    @property
    def istate(self) -> IState: ...

    @property
    def io_interface(self) -> IOProvider: ...

    def step(self) -> None: ...
