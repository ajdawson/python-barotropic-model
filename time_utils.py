"""
Tools relating to time, used in the example notebooks.

When experimenting with the notebooks on your own, you can make use of
any of these functions to simplify handling of times.

"""


def days(n: int) -> int:
    """Convert a time interval in days to seconds."""
    return n * 86400


def hours(n: int) -> int:
    """Convert a time interval in hours to seconds."""
    return n * 3600


def as_days(seconds: int) -> int:
    """Convert a time interval in seconds to days."""
    return seconds // 86400


def as_hours(seconds: int) -> int:
    """Convert a time interval in seconds to hours."""
    return seconds // 3600


def hms(seconds: int) -> tuple[int, int, int]:
    """
    Convert a time interval in seconds to hours, minutes and seconds.

    """
    hours, seconds = _take_hours(seconds)
    minutes, seconds = _take_minutes(seconds)
    return hours, minutes, seconds


def dhms(seconds: int) -> tuple[int, int, int, int]:
    """
    Convert a time interval in seconds to days, hours, minutes and
    seconds.

    """
    days, seconds = _take_days(seconds)
    hours, seconds = _take_hours(seconds)
    minutes, seconds = _take_minutes(seconds)
    return days, hours, minutes, seconds


def _take_days(s: int) -> tuple[int, int]:
    days = s // 86400
    remaining = s % 86400
    return days, remaining


def _take_hours(s: int) -> tuple[int, int]:
    hours = s // 3600
    remaining = s % 3600
    return hours, remaining


def _take_minutes(s: int) -> tuple[int, int]:
    minutes = s // 60
    remaining = s % 60
    return minutes, remaining
