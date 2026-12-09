"""Tests of the C++ module _hnswcpp. Step 1: CPU detection, kernel dispatch, the three dot kernels.
(Step 2 adds C++ vs Numba search equality to this file.)  Build first: see README / SPEC section 10."""
import numpy as np
import pytest

_hnswcpp = pytest.importorskip("_hnswcpp")


def test_cpu_info_on_this_host():
    info = _hnswcpp.cpu_info()
    assert set(info) == {"avx2", "fma", "avx512f", "avxvnniint8", "kernel"}
    # Core Ultra 9 285K: AVX2 + AVX-VNNI-INT8, no AVX-512 (CPUID leaf 7 EBX bit 16 = 0). Other hosts: skip.
    if not info["avx2"]:
        pytest.skip("host without AVX2")
    assert info["fma"] and not info["avx512f"]


def test_set_kernel_and_dispatch():
    _hnswcpp.set_kernel("scalar")
    assert _hnswcpp.cpu_info()["kernel"] == "scalar"
    _hnswcpp.set_kernel("auto")
    info = _hnswcpp.cpu_info()
    assert info["kernel"] == ("avx2" if info["avx2"] and info["fma"] else "scalar")
    with pytest.raises(ValueError):
        _hnswcpp.set_kernel("avx512")  # never offered: there is no AVX-512 kernel
    if not _hnswcpp.cpu_info()["avx2"]:
        with pytest.raises(RuntimeError):
            _hnswcpp.set_kernel("avx2")  # must refuse instead of dying with SIGILL


@pytest.mark.parametrize("kernel", ["scalar", "avx2"])
@pytest.mark.parametrize("d", [1, 7, 8, 31, 32, 33, 100, 384, 768])
def test_dots_match_numpy(kernel, d):
    if kernel == "avx2" and not _hnswcpp.cpu_info()["avx2"]:
        pytest.skip("host without AVX2")
    _hnswcpp.set_kernel(kernel)
    try:
        rng = np.random.default_rng(d)
        a, b = rng.standard_normal(d).astype(np.float32), rng.standard_normal(d).astype(np.float32)
        c = rng.integers(-127, 128, d).astype(np.int8)
        e = rng.integers(-127, 128, d).astype(np.int8)
        tol = 1e-5 * np.abs(a.astype(np.float64) * b).sum()
        assert abs(_hnswcpp.dot_f32(a, b) - float(a.astype(np.float64) @ b)) <= tol
        tol = 1e-5 * np.abs(c.astype(np.float64) * b).sum()
        assert abs(_hnswcpp.dot_i8f32(c, b) - float(c.astype(np.float64) @ b)) <= tol
        assert _hnswcpp.dot_i8i8(c, e) == int(c.astype(np.int64) @ e)  # exact
        with pytest.raises(ValueError):
            _hnswcpp.dot_f32(a, b[:-1] if d > 1 else np.zeros(2, np.float32))
    finally:
        _hnswcpp.set_kernel("auto")
