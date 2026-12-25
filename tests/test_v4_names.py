"""A campaign can need more than 26 small, independently archived batches."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from v4_names import TRANCHES, dated_name, position


def test_order_is_chronological_and_unambiguous():
    assert TRANCHES[:3] == ("round4a", "round4b", "round4c")
    assert TRANCHES[24:28] == ("round4y", "round4z", "round4aa", "round4ab")
    assert TRANCHES[51:53] == ("round4az", "round4ba")
    assert TRANCHES[-1] == "round4zz"
    assert len(set(TRANCHES)) == len(TRANCHES)
    for i, name in enumerate(TRANCHES):
        assert position(dated_name(name + "-20261215")) == i


@pytest.mark.parametrize("value", ["round4", "round4aaa", "round4AA", "round4a0", "round40", "../round4aa",
                                  "round4a\n", "round4a/../round4b", "round4á", "round4a-20261212"])
def test_no_path_aliases(value):
    with pytest.raises(ValueError):
        position(value)
    with pytest.raises(ValueError):
        dated_name(value + "-20261212")


@pytest.mark.parametrize("slug", [None, 23, "round4ab", "round4aa-123", "round4aa-20261212\n",
                                   "round4aa-２０２６１２１２", "round4aa-20261212/file"])
def test_date_and_directory(slug):
    with pytest.raises(ValueError):
        dated_name(slug)
