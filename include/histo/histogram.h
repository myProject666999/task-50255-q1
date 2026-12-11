/*
 * histo — exact, deterministic, high-throughput column histogram /
 * weighted histogram engine.
 *
 * Contract (see README.md for the full specification):
 *
 *  - Input column is contiguous float32 or float64.  Float32 values are
 *    promoted to float64 EXACTLY and compared against float64 boundaries;
 *    boundaries are never rounded to float32.
 *  - Equal-width mode: given finite lo < hi and B in [1,65536], the B+1
 *    edge doubles are e[0]=lo, e[B]=hi and
 *        e[i] = lo + ((hi - lo) * i) / B      (i = 1..B-1)
 *    evaluated in float64 left-to-right (each operation rounds to nearest,
 *    ties to even).  Classification is always performed against these very
 *    edge doubles through the same exact comparator used by explicit mode,
 *    so equal-width assignment is identical to feeding the generated edges
 *    as an explicit boundary list.
 *  - Explicit mode: `edges[0..nedges-1]` is a strictly increasing list of
 *    finite doubles that INCLUDES the domain endpoints: edges[0] is the
 *    lower bound, edges[nedges-1] the upper bound.  The number of buckets
 *    is B = nedges - 1, constrained to [1,65536] (so nedges in [2,65537]).
 *  - Bucket k covers [e[k], e[k+1]) for k < B-1; the last bucket covers
 *    [e[B-1], e[B]] (both endpoints included).  A value exactly equal to a
 *    left edge belongs to that edge's bucket.  +0 and -0 compare equal.
 *  - v < e[0] (including -Inf) -> *below; v > e[B] (including +Inf) ->
 *    *above; NaN (any bit pattern) -> *nan_count.  Every input element is
 *    counted exactly once: sum(counts) + below + above + nan == n.
 *  - Optional f64 weights (one per element).  A non-finite weight
 *    (NaN/+Inf/-Inf) aborts the call with HISTO_ERR_WEIGHT and
 *    histo_last_index() = the zero-based position of the FIRST bad weight.
 *    Weights of below/above/NaN data points are never added to any bucket.
 *  - Weighted sums are computed with deterministic compensated reduction:
 *    the bit pattern of every output weight is identical for every thread
 *    count in [1,64] (and across repeated runs).  Accuracy vs exact sum is
 *    far inside 1e-12 * sum_i |w_i| per bucket.
 *
 * The library is thread-safe for concurrent calls on distinct configs; a
 * config (and the caller-owned data/edges/weights arrays) must stay alive
 * and unmodified for the duration of histo_run().  There is no global
 * mutable state and no background thread pool.
 *
 * This is a C ABI; the implementation is C++17 and dependency-free.
 */
#ifndef HISTO_HISTO_H
#define HISTO_HISTO_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HISTO_MAX_BINS 65536u
#define HISTO_MAX_EDGES (HISTO_MAX_BINS + 1u) /* explicit boundary count max */
#define HISTO_MAX_THREADS 64

typedef enum histo_dtype {
    HISTO_F32 = 0, /* data points are IEEE-754 binary32 */
    HISTO_F64 = 1  /* data points are IEEE-754 binary64 */
} histo_dtype;

typedef enum histo_mode {
    HISTO_EQUAL = 0, /* lo/hi/nbins equal-width specification */
    HISTO_EDGES = 1  /* explicit strictly increasing edge list */
} histo_mode;

typedef enum histo_code {
    HISTO_OK = 0,
    HISTO_ERR_ARG = 1,     /* generic invalid argument (null pointer, n<0...) */
    HISTO_ERR_BINS = 2,    /* nbins == 0 or > 65536 */
    HISTO_ERR_LOHI = 3,    /* equal-width lo/hi non-finite or lo >= hi */
    HISTO_ERR_EDGE = 4,    /* explicit edges non-finite / not strict / bad count */
    HISTO_ERR_WEIGHT = 5,  /* a weight is NaN or infinite; see last_index */
    HISTO_ERR_THREADS = 6,/* threads outside [1,64] */
    HISTO_ERR_NOMEM = 7    /* allocation failure / scratch budget exceeded */
} histo_code;

/*
 * All output pointers are caller-provided and must be non-NULL for the
 * arrays/scalars that apply:
 *   counts : nbins uint64_t (always required)
 *   wsum   : nbins double, or NULL when weights == NULL
 *   below/above/nan_count : scalar uint64_t (always required)
 * The library zeroes the outputs it writes before computing.
 */
typedef struct histo_config {
    int           mode;      /* histo_mode */
    int           dtype;     /* histo_dtype */
    int           threads;   /* 1..64 */
    int64_t       n;         /* number of data points (>= 0) */
    const void   *data;      /* n values of `dtype` */
    const double *weights;   /* NULL, or n float64 weights */

    /* HISTO_EQUAL: */
    double        lo;        /* finite lower bound */
    double        hi;        /* finite upper bound, must be > lo */
    uint32_t      nbins;     /* 1..65536 */

    /* HISTO_EDGES: edges[0..nedges-1], strictly increasing finite;
       nbins = nedges - 1 is taken from nedges. */
    const double *edges;
    uint32_t      nedges;    /* 2..65537 */

    /* outputs: */
    uint64_t     *counts;
    double       *wsum;
    uint64_t     *below;
    uint64_t     *above;
    uint64_t     *nan_count;
} histo_config;

/* Run one histogram. Returns HISTO_OK or a histo_code error.
 * On error the thread-local diagnostics below describe the problem;
 * output contents are undefined after an error. */
int histo_run(const histo_config *cfg);

/* Thread-local error diagnostics for the calling thread. */
int64_t     histo_last_index(void);  /* bad element / boundary index; -1 if none */
const char *histo_last_message(void);/* NUL-terminated, static thread-local storage */
int         histo_last_code(void);

const char *histo_version(void);

/*
 * Columnar batch: ncols independent columns, each with `rows` values and
 * its OWN equal-width (lo, hi, nbins).  `columns[c]` points at `rows`
 * contiguous values of `dtype`.  Outputs are packed with caller stride
 * `out_stride` (must be >= max col_bins[c]):
 *   counts[c*out_stride + k]
 *   wsum  [c*out_stride + k]  (only when col_weights != NULL)
 * and per-column scalars below[c], above[c], nan_count[c].
 *
 * `col_weights` may be NULL (counts only) or an array of ncols pointers,
 * each NULL or pointing at `rows` f64 weights.  Results are independent of
 * the thread count and of column scheduling order (each column's weighted
 * sum is a deterministic ordered reduction).
 */
typedef struct histo_batch {
    int                dtype;
    int                threads;     /* 1..64 */
    int32_t            ncols;       /* > 0 */
    int64_t            rows;        /* rows per column, >= 0 */
    const void *const *columns;     /* ncols pointers */
    const double      *col_lo;      /* ncols */
    const double      *col_hi;      /* ncols */
    const uint32_t    *col_bins;    /* ncols, each 1..65536 */
    const double *const *col_weights; /* NULL or ncols pointers */
    uint32_t           out_stride;  /* >= max col_bins */
    uint64_t          *counts;      /* ncols*out_stride */
    double            *wsum;        /* NULL or ncols*out_stride */
    uint64_t          *below;       /* ncols */
    uint64_t          *above;       /* ncols */
    uint64_t          *nan_count;   /* ncols */
} histo_batch;

int histo_batch_equal(const histo_batch *b);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HISTO_HISTO_H */
