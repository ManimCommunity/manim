import pytest

from manim.utils.simple_functions import binary_search


@pytest.mark.parametrize("upper_bound", [0, 1e-5, 1e-4])
@pytest.mark.parametrize("slope", [-1, 1])
def test_binary_search_unreachable_target_in_short_interval(upper_bound, slope):
    assert binary_search(lambda x: slope * x, 1, 0, upper_bound) is None


def test_binary_search_reachable_target_in_short_interval():
    assert binary_search(lambda x: -x, -5e-6, 0, 1e-5) == pytest.approx(5e-6)
