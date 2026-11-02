import numpy as np
import pytest

from core.embedder import l2_normalize


def test_single_vector_has_unit_norm():
    v = l2_normalize(np.array([3.0, 4.0]))
    assert np.allclose(v, [0.6, 0.8])
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_batch_rows_normalized_independently():
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(5, 768)) * rng.uniform(0.1, 100, size=(5, 1))
    out = l2_normalize(batch)
    assert out.shape == batch.shape
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_zero_vector_stays_zero_without_nan():
    out = l2_normalize(np.zeros((2, 4)))
    assert not np.isnan(out).any()
    assert np.allclose(out, 0.0)


def test_dot_product_equals_cosine_after_normalization():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=512), rng.normal(size=512)
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert l2_normalize(a) @ l2_normalize(b) == pytest.approx(cosine, abs=1e-5)


def test_normalization_is_idempotent():
    v = l2_normalize(np.array([[1.0, 2.0, 3.0]]))
    assert np.allclose(l2_normalize(v), v)
