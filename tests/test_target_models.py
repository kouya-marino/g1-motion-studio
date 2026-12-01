"""The Build tab's target models: scaled to the target's size and centred like the simple shapes they replace."""
import numpy as np
import pytest

from studio import target_models as tm


@pytest.mark.parametrize("kind, size", [("bottle", (0.065, 0.065, 0.21)), ("bottle", (0.08, 0.08, 0.30)),
                                        ("chips", (0.15, 0.22, 0.05)), ("chips", (0.10, 0.18, 0.08))])
def test_model_fills_the_target_box(kind, size):
    if not tm.available(kind):
        pytest.skip("model file not present")
    m = tm.fitted(kind, size)
    np.testing.assert_allclose(m.extents, size, atol=1e-6)
    np.testing.assert_allclose(m.bounds.mean(axis=0), 0.0, atol=1e-6)      # centred on the gizmo


def test_chips_long_side_along_the_targets_width():
    if not tm.available("chips"):
        pytest.skip("model file not present")
    ext = tm._base("chips").extents
    assert ext[1] > ext[0] > ext[2]                                         # long along y, flat in z


def test_unknown_or_missing_model_draws_the_simple_shape(monkeypatch, tmp_path):
    assert tm.fitted("ball", (0.05, 0.05, 0.05)) is None
    monkeypatch.setattr(tm, "DIR", str(tmp_path))
    tm._base.cache_clear()
    tm.fitted.cache_clear()
    try:
        assert tm.fitted("bottle", (0.065, 0.065, 0.21)) is None
    finally:
        tm._base.cache_clear()
        tm.fitted.cache_clear()
