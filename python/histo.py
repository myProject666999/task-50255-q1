#!/usr/bin/env python3
"""
histo — thin ctypes binding for the histo C ABI (build/libhisto.so).

The engine itself is C++17, dependency-free and deterministic; this module
only marshals arrays.  It is stdlib-only and works with python3 -I.

Example
-------
>>> import sys; sys.path.insert(0, "python")
>>> import histo
>>> r = histo.histogram([0.3, 0.7], lo=0.0, hi=1.0, bins=10, threads=1)
>>> r.counts[3], r.counts[7]
(1, 1)

Dtypes: data may be a list/tuple of floats, an ``array.array('f'|'d')``,
or raw bytes/bytearray together with ``dtype="f32"|"f64"``.  For large
columns prefer ``array.array`` or bytes (zero-copy pointer where possible).
"""
from __future__ import annotations

import array as _array
import ctypes as _ct
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DEFAULT_LIB = _os.path.join(_HERE, "..", "build", "libhisto.so")

HISTO_F32 = 0
HISTO_F64 = 1
HISTO_EQUAL = 0
HISTO_EDGES = 1

MAX_BINS = 65536
MAX_THREADS = 64

_CODES = {
    0: "OK",
    1: "generic argument error",
    2: "invalid bin count",
    3: "invalid equal-width lo/hi",
    4: "invalid explicit boundaries",
    5: "non-finite weight",
    6: "thread count out of range",
    7: "out of memory / scratch budget",
}


class HistoError(RuntimeError):
    def __init__(self, code: int, index: int, message: str):
        self.code = code
        self.code_name = _CODES.get(code, "UNKNOWN")
        self.index = index
        self.message = message
        super().__init__(f"[histo {self.code_name} code={code} index={index}] {message}")


class _Config(_ct.Structure):
    _fields_ = [
        ("mode", _ct.c_int),
        ("dtype", _ct.c_int),
        ("threads", _ct.c_int),
        ("n", _ct.c_int64),
        ("data", _ct.c_void_p),
        ("weights", _ct.c_void_p),
        ("lo", _ct.c_double),
        ("hi", _ct.c_double),
        ("nbins", _ct.c_uint32),
        ("edges", _ct.c_void_p),
        ("nedges", _ct.c_uint32),
        ("counts", _ct.POINTER(_ct.c_uint64)),
        ("wsum", _ct.POINTER(_ct.c_double)),
        ("below", _ct.POINTER(_ct.c_uint64)),
        ("above", _ct.POINTER(_ct.c_uint64)),
        ("nan_count", _ct.POINTER(_ct.c_uint64)),
    ]


class _Batch(_ct.Structure):
    _fields_ = [
        ("dtype", _ct.c_int),
        ("threads", _ct.c_int),
        ("ncols", _ct.c_int32),
        ("rows", _ct.c_int64),
        ("columns", _ct.POINTER(_ct.c_void_p)),
        ("col_lo", _ct.POINTER(_ct.c_double)),
        ("col_hi", _ct.POINTER(_ct.c_double)),
        ("col_bins", _ct.POINTER(_ct.c_uint32)),
        ("col_weights", _ct.POINTER(_ct.c_void_p)),
        ("out_stride", _ct.c_uint32),
        ("counts", _ct.POINTER(_ct.c_uint64)),
        ("wsum", _ct.POINTER(_ct.c_double)),
        ("below", _ct.POINTER(_ct.c_uint64)),
        ("above", _ct.POINTER(_ct.c_uint64)),
        ("nan_count", _ct.POINTER(_ct.c_uint64)),
    ]


_lib = None


def load_lib(path: str | None = None):
    global _lib
    if _lib is not None:
        return _lib
    p = path or _os.environ.get("HISTO_LIB") or _DEFAULT_LIB
    lib = _ct.CDLL(p)
    lib.histo_run.argtypes = [_ct.POINTER(_Config)]
    lib.histo_run.restype = _ct.c_int
    lib.histo_batch_equal.argtypes = [_ct.POINTER(_Batch)]
    lib.histo_batch_equal.restype = _ct.c_int
    lib.histo_last_code.argtypes = []
    lib.histo_last_code.restype = _ct.c_int
    lib.histo_last_index.argtypes = []
    lib.histo_last_index.restype = _ct.c_int64
    lib.histo_last_message.argtypes = []
    lib.histo_last_message.restype = _ct.c_char_p
    lib.histo_version.argtypes = []
    lib.histo_version.restype = _ct.c_char_p
    _lib = lib
    return lib


def version() -> str:
    return load_lib().histo_version().decode()


def _error(lib) -> HistoError:
    code = lib.histo_last_code()
    index = lib.histo_last_index()
    msg = lib.histo_last_message().decode("utf-8", "replace")
    return HistoError(code, index, msg)


def _data_buffer(data, dtype: str):
    """Return (keepalive, c_void_p address, n)."""
    f32 = dtype == "f32"
    if isinstance(data, _array.array):
        expected = "f" if f32 else "d"
        if data.typecode != expected:
            raise ValueError(f"array.array typecode {data.typecode!r} != {expected!r}")
        return data, _ct.c_void_p(data.buffer_info()[0]), len(data)
    if isinstance(data, (bytes, bytearray)):
        size = 4 if f32 else 8
        n = len(data) // size
        if f32:
            buf = (_ct.c_float * n).from_buffer_copy(bytes(data[: n * 4]))
        else:
            buf = (_ct.c_double * n).from_buffer_copy(bytes(data[: n * 8]))
        return buf, _ct.cast(buf, _ct.c_void_p), n
    if isinstance(data, (_ct.Array,)):
        n = len(data)
        return data, _ct.cast(data, _ct.c_void_p), n
    if isinstance(data, (list, tuple)):
        n = len(data)
        if f32:
            buf = (_ct.c_float * n)(*data)
        else:
            buf = (_ct.c_double * n)(*data)
        return buf, _ct.cast(buf, _ct.c_void_p), n
    raise TypeError("data must be list/tuple, array.array, bytes or ctypes array")


def _double_buffer(values):
    """Marshal a sequence/array/bytes of float64 to a kept-alive buffer."""
    if values is None:
        return None, None
    if isinstance(values, _array.array):
        if values.typecode != "d":
            raise ValueError("float64 buffer must be array.array('d')")
        return values, _ct.c_void_p(values.buffer_info()[0])
    if isinstance(values, (bytes, bytearray)):
        n = len(values) // 8
        buf = (_ct.c_double * n).from_buffer_copy(bytes(values[: n * 8]))
        return buf, _ct.cast(buf, _ct.c_void_p)
    if isinstance(values, _ct.Array):
        return values, _ct.cast(values, _ct.c_void_p)
    if isinstance(values, (list, tuple)):
        buf = (_ct.c_double * len(values))(*values)
        return buf, _ct.cast(buf, _ct.c_void_p)
    raise TypeError("expected list/tuple, array.array('d'), bytes or ctypes array")


# Backwards-compatible name used internally.
_weights_buffer = _double_buffer


class HistoResult:
    __slots__ = ("counts", "weights", "below", "above", "nan", "nbins", "n")

    def __init__(self, counts, weights, below, above, nan, nbins, n):
        self.counts = counts
        self.weights = weights
        self.below = below
        self.above = above
        self.nan = nan
        self.nbins = nbins
        self.n = n

    @property
    def total(self) -> int:
        return sum(self.counts) + self.below + self.above + self.nan

    def __repr__(self):
        return (f"HistoResult(nbins={self.nbins}, n={self.n}, "
                f"below={self.below}, above={self.above}, nan={self.nan}, "
                f"counts[:8]={self.counts[:8]}"
                f"{', weights' if self.weights is not None else ''})")


def histogram(data, *, lo: float | None = None, hi: float | None = None,
             bins: int | None = None, edges=None, weights=None,
             threads: int = 1, dtype: str | None = None,
             lib=None) -> HistoResult:
    """Compute a histogram.

    Equal-width: pass ``lo``, ``hi``, ``bins``.  Explicit: pass ``edges``
    (strictly increasing finite doubles including both endpoints; the number
    of buckets is len(edges)-1).  ``dtype`` defaults to ``"f64"`` for
    list/tuple input and is required for raw bytes; ``array.array`` infers it.
    """
    lib = lib or load_lib()

    ebuf = None
    eptr = None
    if edges is not None:
        mode = HISTO_EDGES
        ebuf, eptr = _double_buffer(edges)
        nedges = len(edges)
        nbins = nedges - 1
        if dtype is None:
            dtype = "f64"
        lo = hi = 0.0
    else:
        mode = HISTO_EQUAL
        if lo is None or hi is None or bins is None:
            raise ValueError("equal-width mode requires lo, hi and bins")
        nbins = int(bins)
        nedges = 0
        if dtype is None:
            dtype = "f32" if (isinstance(data, _array.array) and data.typecode == "f") else "f64"

    dbuf, dptr, n = _data_buffer(data, dtype)
    wbuf, wptr = _double_buffer(weights)

    counts = (_ct.c_uint64 * nbins)()
    wsum = (_ct.c_double * nbins)() if weights is not None else None
    below = _ct.c_uint64(0)
    above = _ct.c_uint64(0)
    nan_count = _ct.c_uint64(0)

    cfg = _Config()
    cfg.mode = mode
    cfg.dtype = HISTO_F32 if dtype == "f32" else HISTO_F64
    cfg.threads = int(threads)
    cfg.n = n
    cfg.data = dptr
    cfg.weights = wptr
    cfg.lo = float(lo) if lo is not None else 0.0
    cfg.hi = float(hi) if hi is not None else 0.0
    cfg.nbins = nbins
    cfg.edges = eptr
    cfg.nedges = nedges
    cfg.counts = _ct.cast(counts, _ct.POINTER(_ct.c_uint64))
    cfg.wsum = _ct.cast(wsum, _ct.POINTER(_ct.c_double)) if wsum is not None else None
    cfg.below = _ct.pointer(below)
    cfg.above = _ct.pointer(above)
    cfg.nan_count = _ct.pointer(nan_count)

    rc = lib.histo_run(_ct.byref(cfg))
    # dbuf/wbuf/ebuf locals keep the marshalled buffers alive until here.
    if rc != 0:
        raise _error(lib)

    return HistoResult(
        list(counts),
        list(wsum) if wsum is not None else None,
        below.value, above.value, nan_count.value, nbins, n)


class BatchResult:
    def __init__(self, counts, wsum, below, above, nan, ncols, stride, bins):
        self.counts = counts  # flat ncols*stride
        self.weights = wsum
        self.below = below
        self.above = above
        self.nan = nan
        self.ncols = ncols
        self.stride = stride
        self.bins = bins

    def column(self, c: int) -> HistoResult:
        b = self.bins[c]
        off = c * self.stride
        return HistoResult(
            list(self.counts[off:off + b]),
            list(self.weights[off:off + b]) if self.weights is not None else None,
            self.below[c], self.above[c], self.nan[c], b, 0)


def batch_equal(columns, col_lo, col_hi, col_bins, *, threads: int = 1,
                out_stride: int | None = None, col_weights=None,
                dtype: str | None = None, lib=None) -> BatchResult:
    """Batch equal-width histograms, one spec per column.

    ``columns`` is a sequence of array.array('f'/'d') (or bytes).  All
    columns share one dtype; inferred from the first array.array.
    ``col_weights`` is None or a sequence of array.array('d')/None.
    """
    lib = lib or load_lib()
    ncols = len(columns)
    if ncols == 0:
        raise ValueError("ncols must be > 0")
    if dtype is None:
        first = columns[0]
        if isinstance(first, _array.array):
            dtype = "f32" if first.typecode == "f" else "f64"
        else:
            dtype = "f64"
    f32 = dtype == "f32"

    d_bufs, d_ptrs, rows = [], [], None
    for c in columns:
        buf, ptr, n = _data_buffer(c, dtype)
        if rows is None:
            rows = n
        elif n != rows:
            raise ValueError("all columns must have the same row count")
        d_bufs.append(buf)
        d_ptrs.append(_ct.c_void_p(ptr.value if hasattr(ptr, "value") else ptr))
    lo_arr = (_ct.c_double * ncols)(*[float(x) for x in col_lo])
    hi_arr = (_ct.c_double * ncols)(*[float(x) for x in col_hi])
    bins_list = [int(x) for x in col_bins]
    bins_arr = (_ct.c_uint32 * ncols)(*bins_list)
    stride = out_stride or max(bins_list)

    w_bufs, w_ptrs = [], []
    w_ptr_arr = (_ct.c_void_p * ncols)()
    weighted = col_weights is not None
    if weighted:
        for c, cw in enumerate(col_weights):
            if cw is None:
                w_ptrs.append(None)
                w_ptr_arr[c] = None
            else:
                buf, ptr = _weights_buffer(cw)
                w_bufs.append(buf)
                p = ptr.value if hasattr(ptr, "value") else ptr
                w_ptrs.append(p)
                w_ptr_arr[c] = p

    counts = (_ct.c_uint64 * (ncols * stride))()
    wsum = (_ct.c_double * (ncols * stride))() if weighted else None
    below = (_ct.c_uint64 * ncols)()
    above = (_ct.c_uint64 * ncols)()
    nan_count = (_ct.c_uint64 * ncols)()
    col_ptr_arr = (_ct.c_void_p * ncols)(*[p.value if hasattr(p, "value") else p
                                           for p in d_ptrs])

    b = _Batch()
    b.dtype = HISTO_F32 if f32 else HISTO_F64
    b.threads = int(threads)
    b.ncols = ncols
    b.rows = rows
    b.columns = _ct.cast(col_ptr_arr, _ct.POINTER(_ct.c_void_p))
    b.col_lo = _ct.cast(lo_arr, _ct.POINTER(_ct.c_double))
    b.col_hi = _ct.cast(hi_arr, _ct.POINTER(_ct.c_double))
    b.col_bins = _ct.cast(bins_arr, _ct.POINTER(_ct.c_uint32))
    b.col_weights = _ct.cast(w_ptr_arr, _ct.POINTER(_ct.c_void_p)) if weighted else None
    b.out_stride = stride
    b.counts = _ct.cast(counts, _ct.POINTER(_ct.c_uint64))
    b.wsum = _ct.cast(wsum, _ct.POINTER(_ct.c_double)) if wsum is not None else None
    b.below = _ct.cast(below, _ct.POINTER(_ct.c_uint64))
    b.above = _ct.cast(above, _ct.POINTER(_ct.c_uint64))
    b.nan_count = _ct.cast(nan_count, _ct.POINTER(_ct.c_uint64))

    rc = lib.histo_batch_equal(_ct.byref(b))
    _keep = (d_bufs, lo_arr, hi_arr, bins_arr, col_ptr_arr, w_bufs, w_ptr_arr,
              counts, wsum, below, above, nan_count)
    if rc != 0:
        raise _error(lib)

    return BatchResult(
        list(counts), list(wsum) if wsum is not None else None,
        list(below), list(above), list(nan_count), ncols, stride, bins_list)


if __name__ == "__main__":
    # Minimal self-check: python3 -I python/histo.py
    r = histogram([0.3, 0.7, 0.0, 1.0], lo=0.0, hi=1.0, bins=10, threads=1)
    print(r)
    # 0.3->3, 0.7->7, 0.0->0, 1.0 (upper endpoint)->last bucket 9
    assert r.counts[3] == 1 and r.counts[7] == 1 and r.counts[0] == 1 and r.counts[9] == 1
    edges = [i / 10 for i in range(11)]
    r2 = histogram([0.3, 0.7, 0.0, 1.0], edges=edges, threads=16)
    assert r2.counts == r.counts
    r3 = histogram([0.3, 0.7, 0.0, 1.0], lo=0.0, hi=1.0, bins=10,
                   weights=[1.0, 2.0, 3.0, 4.0], threads=4)
    assert r3.weights is not None and r3.weights[0] == 3.0 and r3.weights[3] == 1.0 \
        and r3.weights[7] == 2.0 and r3.weights[9] == 4.0
    try:
        histogram([1.0], lo=2.0, hi=1.0, bins=4)
        raise AssertionError("expected HistoError")
    except HistoError as e:
        assert e.code == 3
    print("histo ctypes binding self-check OK;", version())
