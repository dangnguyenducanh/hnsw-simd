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


# =============================================================================================
# Step 2: the C++ query path against the Numba oracle.
# =============================================================================================
import hnsw  # noqa: E402  (after the importorskip above, so a missing module skips instead of failing)
from hnsw import HNSWIndex  # noqa: E402

HAS_AVX2 = _hnswcpp.cpu_info()["avx2"] and _hnswcpp.cpu_info()["fma"]
KERNELS = ["scalar"] + (["avx2"] if HAS_AVX2 else [])
RUNGS = ["naive", "heaps", "visited16", "simd", "prefetch4_vis64", "prefetch1", "prefetch2", "prefetch3", "prefetch4", "prefetch5", "prefetch6", "best"]


def exact_data(n, rng, dim=32):
    """Vectors with 4 non-zero entries of +-1 (norm 2, so normalized entries are +-0.5). Every dot product
    of two such vectors is a multiple of 0.25, so float32 sums are exact in ANY order: C++ and Numba must agree
    bit for bit, and the many equal scores make this a test of tie handling in the heaps and the stop rule."""
    X = np.zeros((n, dim), np.float32)
    for i in range(n):
        X[i, rng.choice(dim, 4, replace=False)] = rng.choice([-1.0, 1.0], 4)
    return X


@pytest.fixture(scope="module", params=[False, True], ids=["f32", "int8"])
def exact_index(request):
    rng = np.random.default_rng(7)
    X = exact_data(1500, rng)
    X = np.vstack([X, X[:40]])  # exact duplicates: equal scores AND equal vectors, only the id differs
    idx = HNSWIndex(32, M=8, ef_construction=40, seed=1, int8=request.param, backend="numba")
    idx.add(X)
    return idx, exact_data(300, rng)


def search_with(idx, backend, Q, k, ef):
    idx.backend = backend
    try:
        return [idx.search(q, k, ef) for q in Q]
    finally:
        idx.backend = "numba"


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("ef", [1, 10, 50, 200])
def test_strict_equality_with_numba(exact_index, kernel, ef):
    idx, Q = exact_index
    want = search_with(idx, "numba", Q, 10, ef)
    _hnswcpp.set_kernel(kernel)
    try:
        got = search_with(idx, "cpp", Q, 10, ef)
    finally:
        _hnswcpp.set_kernel("auto")
    assert got == want  # ids, order and float32 scores, exactly


@pytest.mark.parametrize("rung", RUNGS)
def test_every_rung_equals_numba(exact_index, rung):
    """The ladder rungs differ in speed only. 'naive' and 'heaps' are scalar-only, the rest also run avx2."""
    idx, Q = exact_index
    want = search_with(idx, "numba", Q[:100], 10, 50)
    g = idx._cpp_graph()
    for q, w in zip(Q[:100], want):
        ids, sc = g.search(idx._query(q), 10, 50, rung)
        assert list(zip(ids.tolist(), sc.tolist())) == w


def test_rung_errors():
    idx = HNSWIndex(8, M=4, ef_construction=16, seed=0, backend="numba")
    idx.add(np.random.default_rng(0).standard_normal((50, 8)).astype(np.float32))
    g = _hnswcpp.Graph(idx.vecs, idx.scale, idx.l0, idx.c0, idx.up, idx.cu, idx.slot, idx.levels, idx.entry)
    q = np.ones(8, np.float32)
    for bad in ["nope", "avx2:naive", "scalar:simd:x", "sse:best"]:
        with pytest.raises(ValueError):
            g.search(q, 5, 10, bad)
    with pytest.raises(ValueError):
        g.search(q, 0, 10)
    with pytest.raises(ValueError):
        g.search(np.ones(7, np.float32), 5, 10)  # wrong dimension must raise, not read out of bounds


def test_graph_rejects_bad_arrays():
    idx = HNSWIndex(8, M=4, ef_construction=16, seed=0, backend="numba")
    idx.add(np.random.default_rng(0).standard_normal((50, 8)).astype(np.float32))
    a = (idx.vecs, idx.scale, idx.l0, idx.c0, idx.up, idx.cu, idx.slot, idx.levels)
    _hnswcpp.Graph(*a, idx.entry)  # the good case works
    with pytest.raises(ValueError):
        _hnswcpp.Graph(*a, len(idx.vecs))  # entry out of range
    with pytest.raises(ValueError):
        _hnswcpp.Graph(idx.vecs.astype(np.float64), *a[1:], idx.entry)  # wrong dtype
    with pytest.raises(ValueError):
        _hnswcpp.Graph(np.asfortranarray(idx.vecs), *a[1:], idx.entry)  # not C-contiguous
    with pytest.raises(ValueError):
        _hnswcpp.Graph(a[0], a[1], a[2][:-1], *a[3:], idx.entry)  # shapes disagree


@pytest.fixture(scope="module", params=[False, True], ids=["f32", "int8"])
def random_index(request):
    rng = np.random.default_rng(3)
    idx = HNSWIndex(24, M=8, ef_construction=40, seed=0, int8=request.param, backend="numba")
    idx.add(rng.standard_normal((2500, 24)).astype(np.float32))
    return idx, rng.standard_normal((120, 24)).astype(np.float32)


def same_hits(a, b):
    """Real-valued data: summation order differs between kernels, so scores agree to float32 rounding."""
    assert [i for i, _ in a] == [i for i, _ in b]
    np.testing.assert_allclose([s for _, s in a], [s for _, s in b], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kernel", KERNELS)
def test_random_data_same_neighbors(random_index, kernel):
    idx, Q = random_index
    _hnswcpp.set_kernel(kernel)
    try:
        for ef in (10, 64):
            for a, b in zip(search_with(idx, "numba", Q, 10, ef), search_with(idx, "cpp", Q, 10, ef)):
                same_hits(a, b)
    finally:
        _hnswcpp.set_kernel("auto")


@pytest.mark.parametrize("backend", ["numba", "cpp"])
def test_search_batch_equals_per_query(random_index, backend):
    idx, Q = random_index
    idx.backend = backend
    try:
        one = [idx.search(q, 10, 40) for q in Q]
        for threads in (1, 4):
            ids, sc = idx.search_batch(Q, 10, 40, threads=threads)
            assert ids.shape == sc.shape == (len(Q), 10) and ids.dtype == np.int32 and sc.dtype == np.float32
            for i, s, w in zip(ids, sc, one):
                same_hits(list(zip(i.tolist(), s.tolist())), w)
        i1, s1 = idx.search_batch(Q, 10, 40, threads=1)
        i4, s4 = idx.search_batch(Q, 10, 40, threads=4)
        assert np.array_equal(i1, i4) and np.array_equal(s1, s4)  # thread count never changes an answer
    finally:
        idx.backend = "numba"


def test_search_batch_edges():
    for backend in ("numba", "cpp"):
        idx = HNSWIndex(6, M=4, ef_construction=16, backend=backend)
        ids, sc = idx.search_batch(np.ones((3, 6), np.float32), 5)  # empty index
        assert ids.shape == (3, 5) and (ids == -1).all() and np.isneginf(sc).all()
        idx.add(np.random.default_rng(0).standard_normal((4, 6)).astype(np.float32))
        ids, sc = idx.search_batch(np.ones((2, 6), np.float32), 10, threads=3)  # fewer live vectors than k
        assert sorted(ids[0, :4].tolist()) == [0, 1, 2, 3] and (ids[0, 4:] == -1).all() and np.isneginf(sc[0, 4:]).all()
        with pytest.raises(ValueError):
            idx.search_batch(np.ones((2, 5), np.float32))
        with pytest.raises(ValueError):
            idx.search_batch(np.ones((2, 6), np.float32), threads=0)


def test_backend_selection(monkeypatch):
    monkeypatch.setenv("HNSW_BACKEND", "numba")
    assert HNSWIndex(4).backend == "numba"
    monkeypatch.setenv("HNSW_BACKEND", "cpp")
    assert HNSWIndex(4).backend == "cpp"
    monkeypatch.delenv("HNSW_BACKEND")
    assert HNSWIndex(4).backend == "cpp"  # the module is built, so it is the default
    assert HNSWIndex(4, backend="numba").backend == "numba"
    with pytest.raises(ValueError):
        HNSWIndex(4, backend="gpu")


def test_search_sees_add_delete_load(tmp_path):
    """The C++ view points into the index's arrays; add() replaces them (np.pad) and delete() rewires links.
    A stale view would return old answers or read freed memory (ASan run checks the latter)."""
    rng = np.random.default_rng(11)
    idx = HNSWIndex(16, M=6, ef_construction=32, seed=2, backend="cpp")
    idx.add(rng.standard_normal((300, 16)).astype(np.float32))
    q = rng.standard_normal(16).astype(np.float32)
    before = idx.search(q, 5, 30)
    same_hits(before, search_with(idx, "numba", [q], 5, 30)[0])
    new = idx.add(np.vstack([q, rng.standard_normal((2000, 16)).astype(np.float32)]))  # grows every array
    top = idx.search(q, 5, 30)
    assert top[0][0] == new[0] and top[0][1] == pytest.approx(1.0, abs=1e-5)  # the new vector is found
    same_hits(top, search_with(idx, "numba", [q], 5, 30)[0])
    idx.delete([new[0], top[1][0]])
    after = idx.search(q, 5, 30)
    assert new[0] not in [i for i, _ in after] and top[1][0] not in [i for i, _ in after]
    same_hits(after, search_with(idx, "numba", [q], 5, 30)[0])
    path = str(tmp_path / "i.npz")
    idx.save(path)
    loaded = HNSWIndex.load(path)
    loaded.backend = "cpp"
    same_hits(loaded.search(q, 5, 30), after)
    re_added = idx.add(q[None])  # reuses a deleted row
    assert idx.search(q, 1, 30)[0][0] == re_added[0]


def test_filtered_search_stays_on_numba():
    rng = np.random.default_rng(5)
    idx = HNSWIndex(8, M=4, ef_construction=16, backend="cpp")
    idx.add(rng.standard_normal((400, 8)).astype(np.float32))
    mask = np.arange(400) % 2 == 0
    q = rng.standard_normal(8).astype(np.float32)
    hits = idx.search(q, 10, 50, filter=mask)
    assert hits and all(mask[i] for i, _ in hits)


def test_no_buffer_growth_after_warmup(random_index):
    idx, Q = random_index
    idx.backend = "cpp"
    try:
        g = idx._cpp_graph()
        for q in Q[:100]:
            idx.search(q, 10, 50)
        grown = g.stats()["buffer_growths"]
        for q in np.tile(Q, (4, 1))[:400]:
            idx.search(q, 10, 50)
        assert g.stats()["buffer_growths"] == grown
        assert g.stats()["queries"] >= 500
        idx.search(Q[0], 10, 400)  # a bigger ef is a real growth, and is counted
        assert g.stats()["buffer_growths"] == grown + 1
    finally:
        idx.backend = "numba"


def test_visited_tag_wraparound():
    """uint16 tags wrap every 65,535 queries; the array is then cleared. Results must not change across it."""
    rng = np.random.default_rng(9)
    idx = HNSWIndex(8, M=4, ef_construction=16, backend="cpp")
    idx.add(rng.standard_normal((200, 8)).astype(np.float32))
    q = idx._query(rng.standard_normal(8).astype(np.float32))
    g = idx._cpp_graph()
    first = g.search(q, 5, 20, "avx2:prefetch1" if HAS_AVX2 else "scalar:prefetch1")
    Q = np.tile(q, (3000, 1))
    for _ in range(23):  # 69,000 queries in batches
        g.search_batch(Q, 5, 20, 1, "scalar:prefetch1")
    again = g.search(q, 5, 20, "scalar:prefetch1")
    assert np.array_equal(first[0], again[0])
