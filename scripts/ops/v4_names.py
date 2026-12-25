"""The archive order is A through Z, then AA, AB, ... in collection order."""
import re
from string import ascii_lowercase


TRANCHES = tuple(
    "round4" + first + second
    for first in ("", *ascii_lowercase)
    for second in ascii_lowercase
)


def position(name):
    """Return the zero-based collection position of an exact, undated name."""
    if not isinstance(name, str) or name not in TRANCHES:
        raise ValueError("unknown tranche")
    return TRANCHES.index(name)


def dated_name(slug):
    """Accept only the lowercase storage key with an eight-digit date."""
    if not isinstance(slug, str) or not re.fullmatch(r"round4[a-z]{1,2}-[0-9]{8}", slug):
        raise ValueError("unknown tranche")
    return slug.split("-")[0]
