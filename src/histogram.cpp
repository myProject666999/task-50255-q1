/*
 * histo core engine — dependency-free C++17 implementation of the
 * exact column histogram / weighted histogram contract.
 *
 * See include/histo/histogram.h for the full semantics and README.md for
 * design notes.  Built without -ffast-math and with -ffp-contract=off so
 * every floating operation follows the specified round-to-nearest-even
 * behaviour and weighted reductions are reproducible bit-for-bit.
 */
#include "histo/histogram.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

/* ------------------------------------------------------------------ */
/* Thread-local diagnostics                                            */
/* ------------------------------------------------------------------ */
thread_local int         t_code = HISTO_OK;
thread_local int64_t     t_index = -1;
thread_local std::string t_msg;

void set_error(int code, int64_t index, std::string msg) {
    t_code = code;
    t_index = index;
    t_msg = std::move(msg);
}

void reset_error() {
    t_code = HISTO_OK;
    t_index = -1;
    t_msg.clear();
}

std::string fmt_double(double d) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    return std::string(buf);
}

/* ------------------------------------------------------------------ */
/* IEEE bit helpers / order-preserving keys                            */
/* ------------------------------------------------------------------ */
inline uint64_t bits_of(double d) {
    uint64_t b;
    std::memcpy(&b, &d, sizeof(b));
    return b;
}

/*
 * Map a finite double to a monotone unsigned key: for ordinary IEEE
 * comparisons (d1 < d2  <=>  key(d1) < key(d2)).  Signed zero is the one
 * exception in IEEE ordering (-0 == +0): both map to the same boundary
 * key so a radix range can never exclude the zero edge for a zero query.
 * The key is only used to narrow a search range; the final bucket is always
 * decided with exact double comparisons (plus an anchor check/fallback).
 */
inline uint64_t order_key(double d) {
    if (d == 0.0) return 0x8000000000000000ULL; /* +0 and -0 canonical */
    uint64_t b = bits_of(d);
    return (b & 0x8000000000000000ULL) ? ~b : (b | 0x8000000000000000ULL);
}

/* ------------------------------------------------------------------ */
/* Classification                                                      */
/* ------------------------------------------------------------------ */
constexpr uint32_t CODE_UNDER = 0;  /* added to B when encoding code space */
constexpr uint32_t CODE_OVER  = 1;
constexpr uint32_t CODE_NAN   = 2;

/* Canonical edge-defined bucket for a finite v known to lie in [e0, eB].
 * Returns k in [0, B-1] with [e[k], e[k+1]) rule and inclusive last edge.
 * Pure branchless binary upper_bound over the edge array. */
inline uint32_t canonical_bucket(double v, const double *e, uint32_t B) {
    uint32_t l = 0, r = B + 1; /* e has B+1 entries */
    while (l < r) {
        uint32_t m = l + ((r - l) >> 1);
        bool gt = v < e[m]; /* first edge > v */
        r = gt ? m : r;
        l = gt ? l : m + 1;
    }
    uint32_t jq = l;            /* first edge index with e[jq] > v */
    uint32_t k = (jq == 0) ? 0u : jq - 1;
    if (k >= B) k = B - 1;      /* v == e[B] (upper endpoint) */
    return k;
}

/* Equal-width fast path: reciprocal-scale candidate, then exact anchor
 * correction against the generated edge doubles.  Any doubt falls back to
 * the canonical search, so the result is always identical to classifying
 * against the edges one by one. */
inline uint32_t classify_equal_inrange(double v, const double *e,
                                      uint32_t B, double scale) {
    long k;
    if (B == 1) {
        k = 0;
    } else {
        double kb = (v - e[0]) * scale; /* scale = B / (e[B]-e[0]) */
        k = static_cast<long>(kb);      /* truncation; kb >= 0 here */
        if (k < 0) k = 0;
        else if (k > static_cast<long>(B) - 1) k = static_cast<long>(B) - 1;
    }

    if (k < static_cast<long>(B) - 1) {
        if (v >= e[static_cast<uint32_t>(k) + 1]) {
            int guard = 0;
            while (k < static_cast<long>(B) - 1 &&
                   v >= e[static_cast<uint32_t>(k) + 1]) {
                ++k;
                if (++guard > 4) return canonical_bucket(v, e, B);
            }
        } else if (v < e[static_cast<uint32_t>(k)]) {
            int guard = 0;
            while (k > 0 && v < e[static_cast<uint32_t>(k)]) {
                --k;
                if (++guard > 4) return canonical_bucket(v, e, B);
            }
        }
    } else {
        int guard = 0;
        while (k > 0 && v < e[static_cast<uint32_t>(k)]) {
            --k;
            if (++guard > 4) return canonical_bucket(v, e, B);
        }
    }
    return static_cast<uint32_t>(k);
}

/* Radix-prefix accelerated explicit-edge search. */
struct EdgeIndex {
    const double *e = nullptr;
    uint32_t B = 0;
    uint32_t M = 0;
    uint32_t R = 0;          /* prefix bits used for the table (0 = plain) */
    uint32_t P = 0;          /* 1 << R */
    std::vector<uint32_t> tab; /* P+1 entries: tab[p] = first edge index
                                whose order key has top R bits >= p */
    /* Per-prefix interpolation scale for wide ranges:
     * iscale[p] = (w-1) / (e[hi-1] - e[lo]), w = tab[p+1]-tab[p]. */
    std::vector<double> iscale;
    /* Near-uniform value spacing -> use the O(1) global-interpolation kernel
     * (same as equal-width) instead of the radix chain.  Purely a speed
     * heuristic: the classifier still anchor-verifies and falls back to a
     * canonical search, so correctness is independent of this flag. */
    bool regular = false;
    double gscale = 1.0;    /* B / (e[B] - e[0]) for the regular kernel */
};

/* Branchless upper_bound of v over e[lo..hi); returns the first index with
 * e[idx] > v (== hi when none). */
inline uint32_t upper_bound_range(double v, const double *e,
                                  uint32_t lo, uint32_t hi) {
    uint32_t l = lo, r = hi;
    while (l < r) {
        uint32_t m = l + ((r - l) >> 1);
        bool gt = v < e[m];
        r = gt ? m : r;
        l = gt ? l : m + 1;
    }
    return l;
}

inline uint32_t classify_edges_inrange(double v, const EdgeIndex &ix) {
    const double *e = ix.e;
    uint32_t B = ix.B;
    if (ix.R == 0) return canonical_bucket(v, e, B);

    /* Near-uniform grids: the equal-width-style candidate + exact
     * correction is O(1) and avoids the radix table dependency chain. */
    if (ix.regular)
        return classify_equal_inrange(v, e, B, ix.gscale);

    uint64_t key = order_key(v);
    uint32_t p = static_cast<uint32_t>(key >> (64 - ix.R));
    uint32_t lo = ix.tab[p];
    uint32_t hi = ix.tab[p + 1];
    uint32_t w = hi - lo;

    uint32_t k;
    if (w <= 8) {
        /* Narrow range: a few dependent comparisons, still exact. */
        uint32_t jq = upper_bound_range(v, e, lo, hi);
        k = (jq == 0) ? 0u : jq - 1;
    } else {
        /* Wide range (typically a smooth/linear dense segment): O(1)
         * interpolation candidate with a precomputed reciprocal scale,
         * then exact edge-comparison correction.  The anchor check below
         * guarantees the result is the canonical bucket; a pathological
         * nonlinear segment falls back to a full search. */
        double kb = (v - e[lo]) * ix.iscale[p];
        long c = static_cast<long>(kb); /* kb >= 0 for in-range queries */
        uint32_t cand;
        if (c <= 0) cand = lo;
        else if (static_cast<uint64_t>(c) >= w - 1) cand = hi - 1;
        else cand = lo + static_cast<uint32_t>(c);

        k = cand;
        int guard = 0;
        while (k < B - 1 && v >= e[k + 1]) {
            ++k;
            if (++guard > 4) return canonical_bucket(v, e, B);
        }
        while (k > 0 && v < e[k]) {
            --k;
            if (++guard > 4) return canonical_bucket(v, e, B);
        }
    }

    /* The seed may be the final edge index e[B] (the inclusive upper
     * endpoint); it belongs to the last bucket B-1.  Clamp before the
     * anchor so e[k+1] can never be read out of bounds. */
    if (k >= B) k = B - 1;

    /* Anchor verification against the exact bucket predicate; fall back to
     * a full canonical search if the heuristic ever misses. */
    if (v >= e[k] && (k == B - 1 || v < e[k + 1])) return k;
    return canonical_bucket(v, e, B);
}

template <class T>
inline uint32_t classify_value(T raw, const std::vector<double> &edges,
                                const EdgeIndex &ix, int mode,
                                double scale) {
    double v = static_cast<double>(raw); /* exact for float32 */
    uint32_t B = static_cast<uint32_t>(edges.size()) - 1;
    if (std::isnan(v)) return B + CODE_NAN;
    if (v < edges[0]) return B + CODE_UNDER;
    if (v > edges[B]) return B + CODE_OVER;
    if (mode == HISTO_EQUAL)
        return classify_equal_inrange(v, edges.data(), B, scale);
    return classify_edges_inrange(v, ix);
}

/* ------------------------------------------------------------------ */
/* Prepared specification + validation                                  */
/* ------------------------------------------------------------------ */
struct Prepared {
    int mode = HISTO_EQUAL;
    int dtype = HISTO_F32;
    int threads = 1;
    int64_t n = 0;
    const void *data = nullptr;
    const double *weights = nullptr;
    uint32_t B = 0;
    double scale = 1.0;
    std::vector<double> edges;
    EdgeIndex ix;
    bool weighted = false;
};

int fail(int code, int64_t index, std::string msg) {
    set_error(code, index, std::move(msg));
    return code;
}

/* Equal-width edge generation: natural float64 left-to-right division,
 * each position rounded to nearest double.  See header contract. */
void build_equal_edges(double lo, double hi, uint32_t B,
                       std::vector<double> &edges, double &scale) {
    edges.resize(static_cast<size_t>(B) + 1);
    edges[0] = lo;
    edges[B] = hi;
    double span = hi - lo; /* finite and > 0 by validation */
    for (uint32_t i = 1; i < B; ++i) {
        double pos = (span * static_cast<double>(i)) / static_cast<double>(B);
        edges[i] = lo + pos;
    }
    scale = static_cast<double>(B) / span;
}

/* Build the adaptive radix narrowing table for an explicit edge list.
 * Small lists use plain binary search (setup must stay cheap). */
void build_edge_index(Prepared &p) {
    EdgeIndex &ix = p.ix;
    ix.e = p.edges.data();
    ix.B = p.B;
    ix.M = p.B + 1;

    uint32_t M = ix.M;
    if (M <= 256) {
        ix.R = 0;
        ix.P = 0;
        ix.tab.clear();
        ix.iscale.clear();
        return;
    }
    /* For medium lists use a prefix just wide enough for ~M table entries;
     * for large lists use the full 16-bit prefix (256 KiB table) so smooth
     * grids (where the leading bits are dominated by exponent) still narrow
     * to a short refinement.  Clustered edge sets refine inside a wider
     * range and stay exactly correct. */
    uint32_t R = 1;
    while ((1u << R) < M && R < 16) ++R;
    if (M > 1024) R = 16;
    ix.R = R;
    ix.P = 1u << R;
    ix.tab.assign(static_cast<size_t>(ix.P) + 1, 0);

    const uint64_t shift = 64 - R;
    uint32_t j = 0;
    for (uint32_t pp = 0; pp < ix.P; ++pp) {
        uint64_t threshold = static_cast<uint64_t>(pp) << shift;
        while (j < M && order_key(p.edges[j]) < threshold) ++j;
        ix.tab[pp] = j;
    }
    ix.tab[ix.P] = M;

    /* Precompute the interpolation reciprocal for each prefix range. */
    ix.iscale.assign(static_cast<size_t>(ix.P) + 1, 0.0);
    for (uint32_t pp = 0; pp < ix.P; ++pp) {
        uint32_t lo = ix.tab[pp];
        uint32_t hi = ix.tab[pp + 1];
        uint32_t w = hi - lo;
        if (w >= 2 && hi > lo) {
            double denom = p.edges[hi - 1] - p.edges[lo];
            if (denom > 0.0 && std::isfinite(denom))
                ix.iscale[pp] = static_cast<double>(w - 1) / denom;
        }
    }

    /* Geometry heuristic for the O(1) regular-grid fast path: a grid whose
     * consecutive value gaps vary by at most 64x is well approximated by
     * global linear interpolation.  Wild spacing (1e-30..1e30) fails this
     * and stays on the radix path.  Only a speed choice; correctness is
     * always re-checked against the edges. */
    double gmin = std::numeric_limits<double>::infinity();
    double gmax = 0.0;
    for (uint32_t i = 0; i + 1 < M; ++i) {
        double g = p.edges[i + 1] - p.edges[i]; /* strictly increasing */
        if (g > 0.0) {
            if (g < gmin) gmin = g;
            if (g > gmax) gmax = g;
        }
    }
    ix.gscale = static_cast<double>(ix.B) /
                (p.edges[ix.B] - p.edges[0]);
    ix.regular = std::isfinite(gmin) && gmax <= 64.0 * gmin;
}

int prepare(const histo_config &cfg, Prepared &p) {
    reset_error();

    if (cfg.threads < 1 || cfg.threads > HISTO_MAX_THREADS)
        return fail(HISTO_ERR_THREADS, -1,
                    "线程数 threads 必须在 1..64 之间，收到 " +
                        std::to_string(cfg.threads));
    if (cfg.n < 0)
        return fail(HISTO_ERR_ARG, -1, "输入个数 n 不能为负");
    if (cfg.dtype != HISTO_F32 && cfg.dtype != HISTO_F64)
        return fail(HISTO_ERR_ARG, -1, "dtype 必须是 HISTO_F32(0) 或 HISTO_F64(1)");
    if (cfg.counts == nullptr || cfg.below == nullptr || cfg.above == nullptr ||
        cfg.nan_count == nullptr)
        return fail(HISTO_ERR_ARG, -1, "输出计数数组/标量指针不能为空");
    if (cfg.weights != nullptr && cfg.wsum == nullptr)
        return fail(HISTO_ERR_ARG, -1, "提供了权重数组时 wsum 输出不能为 NULL");
    if (cfg.n > 0 && cfg.data == nullptr)
        return fail(HISTO_ERR_ARG, -1, "n>0 但 data 为空指针");

    p.mode = cfg.mode;
    p.dtype = cfg.dtype;
    p.threads = cfg.threads;
    p.n = cfg.n;
    p.data = cfg.data;
    p.weights = cfg.weights;
    p.weighted = (cfg.weights != nullptr);

    if (cfg.mode == HISTO_EQUAL) {
        if (cfg.nbins == 0 || cfg.nbins > HISTO_MAX_BINS)
            return fail(HISTO_ERR_BINS, -1,
                        "等宽桶数 nbins（参数：桶数）必须在 1..65536 之间，收到 " +
                            std::to_string(cfg.nbins));
        if (!std::isfinite(cfg.lo))
            return fail(HISTO_ERR_LOHI, -1,
                        "等宽下界 lo（参数：下界）必须是有限数，收到 " +
                            fmt_double(cfg.lo));
        if (!std::isfinite(cfg.hi))
            return fail(HISTO_ERR_LOHI, -1,
                        "等宽上界 hi（参数：上界）必须是有限数，收到 " +
                            fmt_double(cfg.hi));
        if (!(cfg.lo < cfg.hi))
            return fail(HISTO_ERR_LOHI, -1,
                        "等宽桶要求下界严格小于上界（参数：lo/hi）：lo=" +
                            fmt_double(cfg.lo) + "，hi=" + fmt_double(cfg.hi));
        p.B = cfg.nbins;
        build_equal_edges(cfg.lo, cfg.hi, p.B, p.edges, p.scale);
        p.ix.e = p.edges.data();
        p.ix.B = p.B;
        p.ix.M = p.B + 1;
        p.ix.R = 0; /* equal path uses its own candidate+anchor */
    } else if (cfg.mode == HISTO_EDGES) {
        uint32_t M = cfg.nedges;
        if (M < 2 || M > HISTO_MAX_EDGES)
            return fail(HISTO_ERR_EDGE, -1,
                        "显式分界值数量 nedges 必须在 2..65537 之间"
                        "（桶数 = 分界值数 - 1，且桶数 ≤ 65536），收到 " +
                            std::to_string(M));
        if (cfg.edges == nullptr)
            return fail(HISTO_ERR_EDGE, -1, "显式模式下 edges 指针为空");
        for (uint32_t i = 0; i < M; ++i) {
            double e = cfg.edges[i];
            if (!std::isfinite(e))
                return fail(HISTO_ERR_EDGE, static_cast<int64_t>(i),
                            "第 " + std::to_string(i) + " 个分界值（索引从 0 起）"
                            "不是有限数：" + fmt_double(e));
            if (i > 0 && !(e > cfg.edges[i - 1])) {
                if (e == cfg.edges[i - 1])
                    return fail(HISTO_ERR_EDGE, static_cast<int64_t>(i),
                                "分界值重复：第 " + std::to_string(i - 1) +
                                    " 与第 " + std::to_string(i) +
                                    " 个分界值相等（" + fmt_double(e) + "），"
                                    "分界值必须严格递增");
                return fail(HISTO_ERR_EDGE, static_cast<int64_t>(i),
                            "分界值逆序：第 " + std::to_string(i) +
                                " 个分界值 " + fmt_double(e) +
                                " 不大于第 " + std::to_string(i - 1) +
                                " 个 " + fmt_double(cfg.edges[i - 1]) +
                                "，分界值必须严格递增");
            }
        }
        p.B = M - 1;
        p.edges.assign(cfg.edges, cfg.edges + M);
        p.scale = static_cast<double>(p.B);
        build_edge_index(p);
    } else {
        return fail(HISTO_ERR_ARG, -1,
                    "mode 必须是 HISTO_EQUAL(0) 或 HISTO_EDGES(1)");
    }
    return HISTO_OK;
}

/* ------------------------------------------------------------------ */
/* Parallel chunk execution + deterministic weighted reduction         */
/* ------------------------------------------------------------------ */

/* Scratch memory accounting is bounded by construction:
 *  - worker count rows:  nt * (B+3) * u64          (counts)
 *  - block weight rows: K * B * f64               (per fixed block)
 *  - Kahan compensation: nt * B * f64
 * K is a pure function of (n, B, weighted) and the fixed budget, never of
 * the requested thread count, which is what makes weighted bits invariant
 * across thread counts. */
struct Engine {
    const Prepared &p;
    uint32_t nt;
    uint32_t K;
    uint32_t count_stride = 0; /* padded so worker count rows never share a cache line */
    std::vector<uint64_t> tc;  /* nt*count_stride */
    std::vector<double> wb;    /* K*B */
    std::vector<double> kc;    /* nt*B */
    std::vector<int64_t> bad;  /* K, first bad weight index per chunk */

    explicit Engine(const Prepared &pp) : p(pp) {}

    /* Choose actual worker count: tiny calls run inline so the 1000/32
     * p99 path pays no thread-creation cost.  This never changes results. */
    uint32_t choose_workers(int requested, int64_t n) const {
        constexpr int64_t PARALLEL_MIN_N = 1 << 14; /* 16384 */
        if (requested <= 1 || n < PARALLEL_MIN_N) return 1;
        return static_cast<uint32_t>(requested);
    }

    /* Fixed chunk count for the deterministic block reduction.
     *
     * K must be a pure function of (n, B, weighted) and NEVER of the
     * requested thread count: the weighted result is the ordered reduction
     * over these fixed blocks, so changing T must not move block
     * boundaries.  Memory is reserved for the worst case (64 worker rows)
     * so K is the same for every T. */
    uint32_t choose_K(bool weighted) {
        constexpr int64_t BLOCK_TARGET = 1 << 18; /* 262144 elements */
        uint32_t k_nom = static_cast<uint32_t>(
            (p.n + BLOCK_TARGET - 1) / BLOCK_TARGET);
        if (k_nom == 0) k_nom = 1;

        if (!weighted) {
            /* Chunks are only scheduling units for exact integer counts. */
            uint32_t k = std::max<uint32_t>(p.threads * 4u, k_nom);
            return std::min<uint32_t>(k, 4096u);
        }

        /* Weighted: bound the K*B block table against the 128 MiB temp
         * memory budget (internal cap 112 MiB, 8 MiB headroom).  Reserve
         * worker count/Kahan rows for HISTO_MAX_THREADS so K is T-invariant
         * and the T=64 peak still fits. */
        const size_t CAP = 112ull * 1024 * 1024;
        size_t bytes = p.edges.size() * sizeof(double);
        bytes += p.ix.tab.size() * sizeof(uint32_t);
        bytes += p.ix.iscale.size() * sizeof(double);
        bytes += static_cast<size_t>(HISTO_MAX_THREADS) * (p.B + 3) *
                 sizeof(uint64_t);
        bytes += static_cast<size_t>(HISTO_MAX_THREADS) * p.B * sizeof(double);
        bytes += 8ull * 1024 * 1024;
        size_t budget = (CAP > bytes) ? CAP - bytes : 0;
        size_t per_k = static_cast<size_t>(p.B) * sizeof(double);
        uint32_t k_max = static_cast<uint32_t>(budget / per_k);
        if (k_max < 1) k_max = 1;
        return std::min(k_nom, k_max);
    }

    template <class DT>
    void process_chunk(uint32_t b, uint32_t tid, int64_t begin, int64_t end) {
        const DT *d = static_cast<const DT *>(p.data);
        const uint32_t stride = count_stride;
        uint64_t *cnt = tc.data() + static_cast<size_t>(tid) * stride;
        double *comp = p.weighted ? kc.data() + static_cast<size_t>(tid) * p.B
                                  : nullptr;
        double *wrow = p.weighted ? wb.data() + static_cast<size_t>(b) * p.B
                                  : nullptr;
        if (p.weighted) std::memset(comp, 0, p.B * sizeof(double));
        const double *w = p.weights;

        for (int64_t i = begin; i < end; ++i) {
            uint32_t code = classify_value<DT>(d[i], p.edges, p.ix,
                                               p.mode, p.scale);
            ++cnt[code];

            if (p.weighted) {
                double wi = w[i];
                if (!std::isfinite(wi)) {
                    bad[b] = i; /* each chunk has exactly one owner */
                    return;
                }
                if (code < p.B) {
                    /* Kahan compensated summation, deterministic order. */
                    double y = wi - comp[code];
                    double t = wrow[code] + y;
                    comp[code] = (t - wrow[code]) - y;
                    wrow[code] = t;
                }
            }
        }
    }

    template <class DT>
    int run() {
        nt = choose_workers(p.threads, p.n);
        K = choose_K(p.weighted);

        /* Round the per-worker row up to a multiple of 8 u64 (64 bytes) so
         * adjacent workers' hot counter rows cannot share a cache line. */
        count_stride = (p.B + 3 + 7u) & ~7u;
        tc.assign(static_cast<size_t>(nt) * count_stride, 0);
        if (p.weighted) bad.assign(K, -1);
        if (p.weighted) {
            wb.assign(static_cast<size_t>(K) * p.B, 0.0);
            kc.assign(static_cast<size_t>(nt) * p.B, 0.0);
        }

        std::atomic<uint32_t> next{0};
        auto worker = [&](uint32_t tid) {
            /* Balanced contiguous partition with no multiplication overflow:
             * chunk b covers [b*q + min(b,r), (b+1)*q + min(b+1,r)). */
            int64_t q = p.n / K;
            int64_t r = p.n % K;
            for (;;) {
                uint32_t b = next.fetch_add(1, std::memory_order_relaxed);
                if (b >= K) break;
                int64_t begin = static_cast<int64_t>(b) * q +
                                std::min<int64_t>(b, r);
                int64_t end = static_cast<int64_t>(b + 1) * q +
                              std::min<int64_t>(b + 1, r);
                process_chunk<DT>(b, tid, begin, end);
            }
        };

        if (nt == 1) {
            worker(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t t = 0; t < nt; ++t)
                pool.emplace_back(worker, t);
            for (auto &th : pool) th.join();
        }

        /* First bad weight position = minimum over fixed contiguous chunks. */
        if (p.weighted) {
            int64_t first = p.n;
            for (uint32_t b = 0; b < K; ++b)
                if (bad[b] >= 0 && bad[b] < first) first = bad[b];
            if (first < p.n)
                return fail(HISTO_ERR_WEIGHT, first,
                            "第 " + std::to_string(first) +
                                " 个权重不是有限数（NaN 或无穷），"
                                "权重必须全部为有限 double");
        }

        return HISTO_OK;
    }
};

/* Lean single-pass kernel for small columns (the 1000/32 p99 path): no chunk
 * tables, no threads, no per-worker rows; writes caller outputs directly.
 * The arithmetic order is the same deterministic Kahan sequence used by the
 * block pipeline for K=1, so weighted bits agree across thread counts. */
constexpr int64_t DIRECT_MAX_N = 8192;

template <class DT>
int run_direct_small(const Prepared &p, uint64_t *counts, double *wsum,
                     uint64_t &below, uint64_t &above, uint64_t &nan_count) {
    const DT *d = static_cast<const DT *>(p.data);
    const uint32_t B = p.B;
    std::vector<double> kc;
    if (p.weighted) kc.assign(B, 0.0);
    const double *w = p.weights;

    for (int64_t i = 0; i < p.n; ++i) {
        uint32_t code = classify_value<DT>(d[i], p.edges, p.ix, p.mode, p.scale);
        if (code < B) ++counts[code];
        else if (code == B + CODE_UNDER) ++below;
        else if (code == B + CODE_OVER) ++above;
        else ++nan_count;

        if (p.weighted) {
            double wi = w[i];
            if (!std::isfinite(wi))
                return fail(HISTO_ERR_WEIGHT, i,
                            "第 " + std::to_string(i) +
                                " 个权重不是有限数（NaN 或无穷），"
                                "权重必须全部为有限 double");
            if (code < B) {
                double y = wi - kc[code];
                double t = wsum[code] + y;
                kc[code] = (t - wsum[code]) - y;
                wsum[code] = t;
            }
        }
    }
    return HISTO_OK;
}

} /* namespace */

/* ------------------------------------------------------------------ */
/* Public C API                                                         */
/* ------------------------------------------------------------------ */

extern "C" int histo_run(const histo_config *cfg) {
    if (cfg == nullptr) {
        set_error(HISTO_ERR_ARG, -1, "histo_run: 空配置指针");
        return HISTO_ERR_ARG;
    }
    Prepared p;
    int rc = prepare(*cfg, p);
    if (rc != HISTO_OK) return rc;

    /* Zero caller outputs. */
    std::memset(cfg->counts, 0, static_cast<size_t>(p.B) * sizeof(uint64_t));
    *cfg->below = 0;
    *cfg->above = 0;
    *cfg->nan_count = 0;
    if (p.weighted)
        std::memset(cfg->wsum, 0, static_cast<size_t>(p.B) * sizeof(double));

    /* Small columns take the allocation-free-of-chunk-tables direct path,
     * regardless of the requested thread count (results are identical). */
    if (p.n <= DIRECT_MAX_N) {
        if (p.dtype == HISTO_F32)
            return run_direct_small<float>(p, cfg->counts, cfg->wsum,
                                           *cfg->below, *cfg->above,
                                           *cfg->nan_count);
        return run_direct_small<double>(p, cfg->counts, cfg->wsum,
                                        *cfg->below, *cfg->above,
                                        *cfg->nan_count);
    }

    Engine eng(p);
    int rc2;
    if (p.dtype == HISTO_F32) rc2 = eng.run<float>();
    else rc2 = eng.run<double>();
    if (rc2 != HISTO_OK) return rc2;

    /* Merge worker count rows into caller outputs. */
    for (uint32_t t = 0; t < eng.nt; ++t) {
        const uint64_t *row =
            eng.tc.data() + static_cast<size_t>(t) * eng.count_stride;
        for (uint32_t k = 0; k < p.B; ++k) cfg->counts[k] += row[k];
        *cfg->below += row[p.B + CODE_UNDER];
        *cfg->above += row[p.B + CODE_OVER];
        *cfg->nan_count += row[p.B + CODE_NAN];
    }

    /* Deterministic ordered Kahan merge of fixed block weight rows.
     * Parallelised over buckets only; each bucket keeps block order. */
    if (p.weighted) {
        const uint32_t B = p.B;
        const uint32_t K = eng.K;
        double *out = cfg->wsum;
        const double *wb = eng.wb.data();

        auto merge_range = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t k = lo; k < hi; ++k) {
                double sum = 0.0, comp = 0.0;
                for (uint32_t b = 0; b < K; ++b) {
                    double x = wb[static_cast<size_t>(b) * B + k];
                    double y = x - comp;
                    double t = sum + y;
                    comp = (t - sum) - y;
                    sum = t;
                }
                out[k] = sum;
            }
        };

        uint32_t nt = eng.nt;
        if (nt <= 1 || B < 256) {
            merge_range(0, B);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            uint32_t per = (B + nt - 1) / nt;
            for (uint32_t t = 0; t < nt; ++t) {
                uint32_t lo = t * per;
                uint32_t hi = std::min(B, lo + per);
                if (lo >= B) break;
                pool.emplace_back(merge_range, lo, hi);
            }
            for (auto &th : pool) th.join();
        }
    }
    return HISTO_OK;
}

extern "C" const char *histo_last_message(void) { return t_msg.c_str(); }
extern "C" int histo_last_code(void) { return t_code; }
extern "C" int64_t histo_last_index(void) { return t_index; }
extern "C" const char *histo_version(void) { return "histo 1.0.0"; }

/* ------------------------------------------------------------------ */
/* Columnar batch (equal-width per column, parallel over columns)      */
/* ------------------------------------------------------------------ */
extern "C" int histo_batch_equal(const histo_batch *b) {
    reset_error();
    if (b == nullptr)
        return fail(HISTO_ERR_ARG, -1, "histo_batch_equal: 空配置");
    if (b->ncols <= 0)
        return fail(HISTO_ERR_ARG, -1, "批量列数 ncols 必须 > 0");
    if (b->rows < 0)
        return fail(HISTO_ERR_ARG, -1, "每列行数 rows 不能为负");
    if (b->threads < 1 || b->threads > HISTO_MAX_THREADS)
        return fail(HISTO_ERR_THREADS, -1,
                    "线程数 threads 必须在 1..64 之间，收到 " +
                        std::to_string(b->threads));
    if (b->dtype != HISTO_F32 && b->dtype != HISTO_F64)
        return fail(HISTO_ERR_ARG, -1, "dtype 必须是 0 或 1");
    if (b->columns == nullptr || b->col_lo == nullptr || b->col_hi == nullptr ||
        b->col_bins == nullptr || b->counts == nullptr || b->below == nullptr ||
        b->above == nullptr || b->nan_count == nullptr)
        return fail(HISTO_ERR_ARG, -1, "批量输入/输出指针不能为空");

    uint32_t max_bins = 0;
    for (int32_t c = 0; c < b->ncols; ++c) {
        uint32_t B = b->col_bins[c];
        if (B == 0 || B > HISTO_MAX_BINS)
            return fail(HISTO_ERR_BINS, static_cast<int64_t>(c),
                        "第 " + std::to_string(c) +
                            " 列的桶数 col_bins 必须在 1..65536，收到 " +
                            std::to_string(B));
        if (!std::isfinite(b->col_lo[c]))
            return fail(HISTO_ERR_LOHI, static_cast<int64_t>(c),
                        "第 " + std::to_string(c) + " 列下界不是有限数");
        if (!std::isfinite(b->col_hi[c]))
            return fail(HISTO_ERR_LOHI, static_cast<int64_t>(c),
                        "第 " + std::to_string(c) + " 列上界不是有限数");
        if (!(b->col_lo[c] < b->col_hi[c]))
            return fail(HISTO_ERR_LOHI, static_cast<int64_t>(c),
                        "第 " + std::to_string(c) + " 列下界必须严格小于上界");
        if (b->columns[c] == nullptr)
            return fail(HISTO_ERR_ARG, static_cast<int64_t>(c),
                        "第 " + std::to_string(c) + " 列数据指针为空");
        if (B > max_bins) max_bins = B;
    }
    if (b->out_stride < max_bins)
        return fail(HISTO_ERR_ARG, -1,
                    "out_stride 必须 >= 所有列桶数的最大值 " +
                        std::to_string(max_bins));
    if (b->col_weights != nullptr && b->wsum == nullptr)
        return fail(HISTO_ERR_ARG, -1, "提供列权重时 wsum 输出不能为空");

    /* Zero outputs. */
    std::memset(b->counts, 0,
                static_cast<size_t>(b->ncols) * b->out_stride * sizeof(uint64_t));
    std::memset(b->below, 0, static_cast<size_t>(b->ncols) * sizeof(uint64_t));
    std::memset(b->above, 0, static_cast<size_t>(b->ncols) * sizeof(uint64_t));
    std::memset(b->nan_count, 0, static_cast<size_t>(b->ncols) * sizeof(uint64_t));
    if (b->wsum != nullptr)
        std::memset(b->wsum, 0,
                    static_cast<size_t>(b->ncols) * b->out_stride * sizeof(double));

    const int32_t ncols = b->ncols;
    const int64_t rows = b->rows;
    const bool weighted = (b->col_weights != nullptr);
    std::vector<int> col_err(ncols, HISTO_OK);
    std::vector<int64_t> col_badpos(ncols, -1);

    uint32_t nt = (b->threads > 1 && ncols >= 4)
                      ? static_cast<uint32_t>(b->threads)
                      : 1u;
    if (nt > static_cast<uint32_t>(ncols)) nt = static_cast<uint32_t>(ncols);

    auto process_column = [&](int32_t c, uint32_t /*tid*/,
                              std::vector<double> &edges,
                              std::vector<double> &kcomp) {
        uint32_t B = b->col_bins[c];
        double scale = 1.0;
        build_equal_edges(b->col_lo[c], b->col_hi[c], B, edges, scale);

        uint64_t *out_cnt = b->counts + static_cast<size_t>(c) * b->out_stride;
        double *out_w = b->wsum ? b->wsum + static_cast<size_t>(c) * b->out_stride
                                : nullptr;
        const double *cw = weighted ? b->col_weights[c] : nullptr;
        if (weighted && cw == nullptr) {
            /* A NULL entry in col_weights means this column has no weights
             * only if the whole array semantics allow it; the header says
             * each entry is NULL or a valid array, so treat NULL as
             * count-only for that column. */
        }
        bool col_weighted = weighted && (cw != nullptr);
        if (col_weighted) kcomp.assign(B, 0.0);

        uint64_t under = 0, over = 0, nan = 0;

        if (b->dtype == HISTO_F32) {
            const float *d = static_cast<const float *>(b->columns[c]);
            for (int64_t i = 0; i < rows; ++i) {
                uint32_t code = classify_value<float>(d[i], edges,
                                                      EdgeIndex{}, /*unused*/
                                                      HISTO_EQUAL, scale);
                if (code < B) ++out_cnt[code];
                else if (code == B + CODE_UNDER) ++under;
                else if (code == B + CODE_OVER) ++over;
                else ++nan;

                if (col_weighted) {
                    double wi = cw[i];
                    if (!std::isfinite(wi)) {
                        col_err[c] = HISTO_ERR_WEIGHT;
                        col_badpos[c] = i;
                        return;
                    }
                    if (code < B) {
                        double y = wi - kcomp[code];
                        double t = out_w[code] + y;
                        kcomp[code] = (t - out_w[code]) - y;
                        out_w[code] = t;
                    }
                }
            }
        } else {
            const double *d = static_cast<const double *>(b->columns[c]);
            for (int64_t i = 0; i < rows; ++i) {
                uint32_t code = classify_value<double>(d[i], edges,
                                                      EdgeIndex{},
                                                      HISTO_EQUAL, scale);
                if (code < B) ++out_cnt[code];
                else if (code == B + CODE_UNDER) ++under;
                else if (code == B + CODE_OVER) ++over;
                else ++nan;

                if (col_weighted) {
                    double wi = cw[i];
                    if (!std::isfinite(wi)) {
                        col_err[c] = HISTO_ERR_WEIGHT;
                        col_badpos[c] = i;
                        return;
                    }
                    if (code < B) {
                        double y = wi - kcomp[code];
                        double t = out_w[code] + y;
                        kcomp[code] = (t - out_w[code]) - y;
                        out_w[code] = t;
                    }
                }
            }
        }
        b->below[c] = under;
        b->above[c] = over;
        b->nan_count[c] = nan;
    };

    std::atomic<int32_t> next_col{0};
    auto worker = [&](uint32_t tid) {
        std::vector<double> edges;
        std::vector<double> kcomp;
        for (;;) {
            int32_t c = next_col.fetch_add(1, std::memory_order_relaxed);
            if (c >= ncols) break;
            process_column(c, tid, edges, kcomp);
        }
    };

    if (nt == 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto &th : pool) th.join();
    }

    for (int32_t c = 0; c < ncols; ++c) {
        if (col_err[c] != HISTO_OK)
            return fail(col_err[c], static_cast<int64_t>(c),
                        "第 " + std::to_string(c) + " 列第 " +
                            std::to_string(col_badpos[c]) +
                            " 个权重不是有限数");
    }
    return HISTO_OK;
}
