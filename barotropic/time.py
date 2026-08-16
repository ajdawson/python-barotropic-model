"""Tools relating to time."""

from __future__ import annotations

from typing import Self

from datetime import datetime, timedelta


class Window:
    """Represent a time window with a start and a length."""

    def __init__(self, start: datetime, length: timedelta):
        self.start = start
        self.length = length
        self.end = start + length

    def extend(self, buffer: timedelta) -> Self:
        """
        Create a new window by adding a buffer at the start and end of
        this window. The new window will be twice the buffer size longer
        than the original.

        """
        start = self.start - buffer
        length = self.length + 2 * buffer
        return self.__class__(start, length)
