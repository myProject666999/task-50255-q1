/*
 * test_histogram.cpp — dependency-free unit/contract tests for the histo
 * C ABI.  Covers the prompt's semantics, validation diagnostics, weighted
 * accuracy, bit-exact thread-count invariance, columnar batch, concurrent
 * same-column calls and the small-call latency budget.
 *
 * Build: make test
 */
#include "histo/histogram.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

#define CHECK_EQ(a, b)                                                       \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!((a) == (b))) {                                                 \
            ++g_failures;                                                    \
            std::printf("  FAIL %s:%d: %s == %s\n", __FILE__, __LINE__,     \
                        #a, #b);                                             \
        }                                                                    \
    } while (0)

struct Result {
    std::vector<uint64_t> counts;
    std::vector<double> weights;
    uint64_t below = 0, above = 0, nan = 0;
    int rc = -999;
};

template <class T>
Result run_equal(const T *data, int64_t n, double lo, double hi,
                 uint32_t B, int threads, const double *w = nullptr) {
    Result r;
    r.counts.assign(B, 0);
    if (w) r.weights.assign(B, 0.0);
    histo_config cfg{};
    cfg.mode = HISTO_EQUAL;
    cfg.dtype = sizeof(T) == 4 ? HISTO_F32 : HISTO_F64;
    cfg.threads = threads;
    cfg.n = n;
    cfg.data = data;
    cfg.weights = w;
    cfg.lo = lo;
    cfg.hi = hi;
    cfg.nbins = B;
    cfg.counts = r.counts.data();
    cfg.wsum = w ? r.weights.data() : nullptr;
    cfg.below = &r.below;
    cfg.above = &r.above;
    cfg.nan_count = &r.nan;
    r.rc = histo_run(&cfg);
    return r;
}

Result run_edges(const double *data64, int64_t n, const std::vector<double> &e,
                int threads, const double *w = nullptr,
                const float *data32 = nullptr) {
    Result r;
    uint32_t B = static_cast<uint32_t>(e.size() - 1);
    r.counts.assign(B, 0);
    if (w) r.weights.assign(B, 0.0);
    histo_config cfg{};
    cfg.mode = HISTO_EDGES;
    cfg.dtype = data32 ? HISTO_F32 : HISTO_F64;
    cfg.threads = threads;
    cfg.n = n;
    cfg.data = data32 ? static_cast<const void *>(data32)
                      : static_cast<const void *>(data64);
    cfg.weights = w;
    cfg.edges = e.data();
    cfg.nedges = static_cast<uint32_t>(e.size());
    cfg.counts = r.counts.data();
    cfg.wsum = w ? r.weights.data() : nullptr;
    cfg.below = &r.below;
    cfg.above = &r.above;
    cfg.nan_count = &r.nan;
    r.rc = histo_run(&cfg);
    return r;
}

std::vector<double> equal_edges(double lo, double hi, uint32_t B) {
    std::vector<double> e(B + 1);
    e[0] = lo;
    e[B] = hi;
    double span = hi - lo;
    for (uint32_t i = 1; i < B; ++i)
        e[i] = lo + (span * static_cast<double>(i)) / static_cast<double>(B);
    return e;
}

uint32_t bits_f(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
double from_bits_d(uint64_t b) {
    double d;
    std::memcpy(&d, &b, 8);
    return d;
}
float from_bits_f(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

void check_conservation(const Result &r, int64_t n, const char *tag) {
    uint64_t sum = r.below + r.above + r.nan;
    for (uint64_t c : r.counts) sum += c;
    CHECK_EQ(static_cast<int64_t>(sum), n);
    if (static_cast<int64_t>(sum) != n)
        std::printf("    conservation fail at %s: sum=%llu n=%lld rc=%d msg=%s\n",
                    tag, (unsigned long long)sum, (long long)n, r.rc,
                    histo_last_message());
}

/* ---------------- sections ---------------- */

void test_prompt_example() {
    std::printf("[test] prompt worked example\n");
    double d[] = {0.3, 0.7};
    for (int t : {1, 16, 64}) {
        Result r = run_equal(d, 2, 0.0, 1.0, 10, t);
        CHECK_EQ(r.rc, HISTO_OK);
        CHECK_EQ(r.counts[3], 1u);
        CHECK_EQ(r.counts[7], 1u);
        check_conservation(r, 2, "prompt");
    }
    /* Richer smoke vector with every special class. */
    double d2[] = {0.3, 0.7, 0.0, -0.0, 0.1, 0.9, 1.0, -0.0001, 1.0001,
                   std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(),
                   std::nan(""), 0.3 + 1e-16};
    Result r = run_equal(d2, 13, 0.0, 1.0, 10, 1);
    CHECK_EQ(r.rc, HISTO_OK);
    CHECK_EQ(r.counts, (std::vector<uint64_t>{2, 1, 0, 2, 0, 0, 0, 1, 0, 2}));
    CHECK_EQ(r.below, 2u);
    CHECK_EQ(r.above, 2u);
    CHECK_EQ(r.nan, 1u);
    check_conservation(r, 13, "smoke");
}

void test_f32_exact_promotion() {
    std::printf("[test] float32 exact-value comparison\n");
    float f[] = {from_bits_f(bits_f(0.3f)), from_bits_f(bits_f(0.7f)),
                 0.0f, 1.0f};
    Result r = run_equal(f, 4, 0.0, 1.0, 10, 1);
    CHECK_EQ(r.rc, HISTO_OK);
    /* f32(0.3)=0.3000000119... > f64 edge 0.3 -> bucket 3.
       f32(0.7)=0.6999999881... < f64 edge 0.7 -> bucket 6 (NOT 7). */
    CHECK_EQ(r.counts, (std::vector<uint64_t>{1, 0, 0, 1, 0, 0, 1, 0, 0, 1}));
    /* An f32 value exactly equal to an f64 edge that is f32-representable
       (0.5) must take the left bucket. */
    float g[] = {0.5f};
    Result r2 = run_equal(g, 1, 0.0, 1.0, 10, 1);
    CHECK_EQ(r2.counts[5], 1u);
    /* f32 max-ish / subnormal promoted exactly against wide edges. */
    float h[] = {from_bits_f(0x00000001u), from_bits_f(0x7f7fffffu),
                 from_bits_f(0xff7fffffu)}; /* +min sub, +max, -max */
    Result r3 = run_equal(h, 3, -4e38, 4e38, 64, 4);
    CHECK_EQ(r3.rc, HISTO_OK);
    check_conservation(r3, 3, "f32-extremes");
    CHECK(r3.nan == 0);
}

void test_boundary_rules() {
    std::printf("[test] explicit boundary tie rules + 1-ULP gaps\n");
    /* Strict 1-ULP-spaced chain around 1.0 (4096 edges). */
    std::vector<double> e;
    double x = 1.0;
    e.push_back(x);
    for (int i = 0; i < 4095; ++i) {
        x = std::nextafter(x, std::numeric_limits<double>::infinity());
        e.push_back(x);
    }
    std::vector<double> vals;
    for (double edge : e) {
        vals.push_back(edge); /* exactly on every edge */
    }
    /* Add neighbors just below/above a few edges. */
    for (uint32_t i = 0; i < e.size(); i += 37) {
        vals.push_back(std::nextafter(e[i], -std::numeric_limits<double>::infinity()));
        vals.push_back(std::nextafter(e[i], std::numeric_limits<double>::infinity()));
    }
    Result r = run_edges(vals.data(), static_cast<int64_t>(vals.size()), e, 1);
    CHECK_EQ(r.rc, HISTO_OK);
    uint32_t B = static_cast<uint32_t>(e.size() - 1);
    /* Each edge e[i] for i < B is the left edge of bucket i -> one hit from
       the exact-edge pass; the last edge e[B] lands in bucket B-1. */
    for (uint32_t k = 0; k < B; ++k)
        CHECK(r.counts[k] >= 1);
    /* Exact-edge pass contributes exactly one to each bucket 0..B-1 via
       edges[0..B-1], and edge[B] adds one more to B-1. */
    CHECK_EQ(r.counts[0] >= 1, true);
    check_conservation(r, static_cast<int64_t>(vals.size()), "ulp-chain");

    /* Tiny 2-edge list: single bucket contains both endpoints. */
    std::vector<double> e2 = {-1.0, 1.0};
    double v2[] = {-1.0, 1.0, 0.0, -0.0};
    Result r2 = run_edges(v2, 4, e2, 1);
    CHECK_EQ(r2.counts[0], 4u);
    CHECK_EQ(r2.below, 0u);
    CHECK_EQ(r2.above, 0u);

    /* Symmetric grid with zero exactly at the middle edge (regression for
       the radix signed-zero narrowing bug). */
    std::vector<double> e3 = equal_edges(-1e30, 1e30, 1000);
    CHECK(e3[500] == 0.0);
    std::vector<double> z = {0.0, -0.0, 0.0, -0.0};
    for (int t : {1, 2, 16, 64}) {
        Result rz = run_edges(z.data(), 4, e3, t);
        CHECK_EQ(rz.rc, HISTO_OK);
        CHECK_EQ(rz.counts[500], 4u);
        CHECK_EQ(rz.counts[499], 0u);
    }

    /* All-negative dense domain: the inclusive UPPER endpoint is a negative
     * number and must land in the LAST bucket, never in `below`.  This
     * regressed in the radix interpolation seed mapping (edge index B vs
     * bucket index B-1) and was caught by the Python differential suite. */
    for (uint32_t M : {257u, 300u, 1000u, 4096u, 65536u}) {
        std::vector<double> en(M);
        for (uint32_t i = 0; i < M; ++i)
            en[i] = -10.0 + 7.0 * static_cast<double>(i) / (M - 1);
        uint32_t Bn = M - 1;
        std::vector<double> vn = {en[0], en[0], en[M - 1], -9.9999};
        for (int t : {1, 16}) {
            Result rn = run_edges(vn.data(), static_cast<int64_t>(vn.size()), en, t);
            CHECK_EQ(rn.rc, HISTO_OK);
            CHECK_EQ(rn.below, 0u);
            CHECK_EQ(rn.above, 0u);
            CHECK_EQ(rn.counts[0], 3u);             /* e0,e0,-9.9999 */
            CHECK_EQ(rn.counts[Bn - 1], 1u);        /* e[M-1] upper end */
            check_conservation(rn, static_cast<int64_t>(vn.size()), "neg-endpoint");
        }
    }
}

void test_special_values() {
    std::printf("[test] zeros, infinities, NaN payloads\n");
    double nan1 = from_bits_d(0x7FF8000000000001ULL);
    double nan2 = from_bits_d(0xFFF8000000000000ULL);
    double d[] = {0.0, -0.0, std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity(), nan1, nan2,
                  from_bits_d(0x0000000000000001ULL),   /* +min subnormal */
                  from_bits_d(0x8000000000000001ULL)};  /* -min subnormal */
    /* Edges [0, 1]: zeros and +min-subnormal in bucket 0; -min-subnormal
       is below 0 -> under; +/-inf -> overflow classes; NaNs -> nan. */
    std::vector<double> e = {0.0, 1.0};
    Result r = run_edges(d, 8, e, 1);
    CHECK_EQ(r.rc, HISTO_OK);
    CHECK_EQ(r.counts[0], 3u); /* +0,-0,+min-sub */
    CHECK_EQ(r.below, 2u);    /* -inf, -min-sub */
    CHECK_EQ(r.above, 1u);    /* +inf */
    CHECK_EQ(r.nan, 2u);
    check_conservation(r, 8, "special");

    /* Lower bound itself is -0.0: +0 must still be bucket 0. */
    std::vector<double> e0 = {-0.0, 1.0};
    double z[] = {0.0, -0.0};
    Result r2 = run_edges(z, 2, e0, 1);
    CHECK_EQ(r2.counts[0], 2u);
}

void test_validation() {
    std::printf("[test] validation errors and diagnostics\n");
    auto expect_err = [](histo_config &c, int code, int64_t index_substr) {
        int rc = histo_run(&c);
        CHECK_EQ(rc, code);
        CHECK_EQ(histo_last_code(), code);
        if (index_substr >= 0) CHECK_EQ(histo_last_index(), index_substr);
        CHECK(std::strlen(histo_last_message()) > 0);
    };

    std::vector<uint64_t> cnt(8);
    uint64_t be = 0, ab = 0, nn = 0;
    double data[4] = {0.1, 0.2, 0.3, 0.4};

    histo_config c{};
    c.mode = HISTO_EQUAL; c.dtype = HISTO_F64; c.threads = 1; c.n = 4;
    c.data = data; c.counts = cnt.data(); c.wsum = nullptr;
    c.below = &be; c.above = &ab; c.nan_count = &nn;

    c.nbins = 0; c.lo = 0; c.hi = 1;
    expect_err(c, HISTO_ERR_BINS, -1);
    CHECK(std::string(histo_last_message()).find("桶数") != std::string::npos);

    c.nbins = 65537;
    expect_err(c, HISTO_ERR_BINS, -1);
    c.nbins = 8;

    c.lo = std::nan(""); c.hi = 1;
    expect_err(c, HISTO_ERR_LOHI, -1);
    CHECK(std::string(histo_last_message()).find("下界") != std::string::npos);
    c.lo = 0; c.hi = std::numeric_limits<double>::infinity();
    expect_err(c, HISTO_ERR_LOHI, -1);
    CHECK(std::string(histo_last_message()).find("上界") != std::string::npos);
    c.hi = 1; c.lo = 0.5; c.hi = 0.5;
    expect_err(c, HISTO_ERR_LOHI, -1); /* lo == hi */
    c.lo = 2; c.hi = 1;
    expect_err(c, HISTO_ERR_LOHI, -1); /* lo > hi */
    c.lo = 0; c.hi = 1;

    c.threads = 0;
    expect_err(c, HISTO_ERR_THREADS, -1);
    c.threads = 65;
    expect_err(c, HISTO_ERR_THREADS, -1);
    c.threads = 1;

    /* Explicit edge diagnostics. */
    std::vector<double> bad;
    auto run_edges_cfg = [&](std::vector<double> ee) {
        histo_config ce{};
        ce.mode = HISTO_EDGES; ce.dtype = HISTO_F64; ce.threads = 1;
        ce.n = 4; ce.data = data; ce.counts = cnt.data();
        ce.below = &be; ce.above = &ab; ce.nan_count = &nn;
        ce.edges = ee.data(); ce.nedges = static_cast<uint32_t>(ee.size());
        return histo_run(&ce);
    };
    bad = {0.0, 0.2, 0.2, 0.5, 1.0};
    CHECK_EQ(run_edges_cfg(bad), HISTO_ERR_EDGE);
    CHECK_EQ(histo_last_index(), 2);
    CHECK(std::string(histo_last_message()).find("重复") != std::string::npos);

    bad = {0.0, 0.4, 0.3, 1.0};
    CHECK_EQ(run_edges_cfg(bad), HISTO_ERR_EDGE);
    CHECK_EQ(histo_last_index(), 2);
    CHECK(std::string(histo_last_message()).find("逆序") != std::string::npos);

    bad = {0.0, std::nan(""), 1.0};
    CHECK_EQ(run_edges_cfg(bad), HISTO_ERR_EDGE);
    CHECK_EQ(histo_last_index(), 1);

    bad = {0.0, std::numeric_limits<double>::infinity(), 1.0};
    CHECK_EQ(run_edges_cfg(bad), HISTO_ERR_EDGE);
    CHECK_EQ(histo_last_index(), 1);

    bad = {0.0};
    CHECK_EQ(run_edges_cfg(bad), HISTO_ERR_EDGE);

    bad.clear();
    for (int i = 0; i < 65538; ++i) bad.push_back(i / 65537.0);
    CHECK_EQ(run_edges_cfg(bad), HISTO_ERR_EDGE);

    /* Bad weight position (first bad in array order, multi-chunk). */
    const int64_t N = 1'000'000;
    std::vector<double> big(N, 0.5);
    std::vector<double> w(N, 1.0);
    w[123456] = std::nan("");
    w[900000] = std::numeric_limits<double>::infinity();
    for (int t : {1, 16}) {
        Result rw = run_equal(big.data(), N, 0.0, 1.0, 64, t, w.data());
        CHECK_EQ(rw.rc, HISTO_ERR_WEIGHT);
        CHECK_EQ(histo_last_index(), 123456);
    }
    /* Bad weight on an overflow data point still errors at its position. */
    std::vector<double> far(10, 2.0);
    std::vector<double> wf(10, 1.0);
    wf[3] = std::nan("");
    Result rf = run_equal(far.data(), 10, 0.0, 1.0, 4, 1, wf.data());
    CHECK_EQ(rf.rc, HISTO_ERR_WEIGHT);
    CHECK_EQ(histo_last_index(), 3);
}

void test_weighted_accuracy_and_exclusion() {
    std::printf("[test] weighted sums accuracy + exclusion rules\n");
    std::mt19937_64 rng(4242);
    const int64_t N = 300000;
    std::vector<float> f(N);
    std::vector<double> w(N);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::uniform_real_distribution<double> wd(-1e6, 1e6);
    for (int64_t i = 0; i < N; ++i) {
        f[i] = static_cast<float>(ud(rng));
        w[i] = wd(rng);
    }
    const uint32_t B = 256;
    Result r = run_equal(f.data(), N, 0.0, 1.0, B, 1, w.data());
    CHECK_EQ(r.rc, HISTO_OK);
    check_conservation(r, N, "weighted");

    /* Independent Kahan reference in double, bucketed with the same rule. */
    std::vector<double> ref(B, 0.0), comp(B, 0.0), abs_scale(B, 0.0);
    std::vector<double> e = equal_edges(0.0, 1.0, B);
    auto bucket_of = [&](double v) -> int {
        if (std::isnan(v) || v < e[0] || v > e[B]) return -1;
        uint32_t l = 0, rr = B + 1;
        while (l < rr) { uint32_t m = (l + rr) / 2; if (v < e[m]) rr = m; else l = m + 1; }
        int k = static_cast<int>(l) - 1;
        if (k >= static_cast<int>(B)) k = static_cast<int>(B) - 1;
        return k;
    };
    for (int64_t i = 0; i < N; ++i) {
        double v = static_cast<double>(f[i]);
        int k = bucket_of(v);
        if (k >= 0) {
            double wi = w[i];
            double y = wi - comp[k];
            double t = ref[k] + y;
            comp[k] = (t - ref[k]) - y;
            ref[k] = t;
            abs_scale[k] += std::fabs(wi);
        }
    }
    int bad_buckets = 0;
    for (uint32_t k = 0; k < B; ++k) {
        double err = std::fabs(r.weights[k] - ref[k]);
        double tol = 1e-12 * abs_scale[k] + 1e-300;
        if (err > tol) {
            ++bad_buckets;
            if (bad_buckets <= 5)
                std::printf("    weight bucket %u err=%.3e tol=%.3e\n", k, err, tol);
        }
        CHECK(err <= tol);
    }
    CHECK_EQ(bad_buckets, 0);

    /* Overflow / NaN data points' weights never enter bucket sums. */
    std::vector<double> d = {2.0, 3.0, -1.0, std::nan(""), 0.5};
    std::vector<double> w2 = {10.0, 20.0, 30.0, 40.0, 5.0};
    Result r2 = run_equal(d.data(), 5, 0.0, 1.0, 4, 1, w2.data());
    CHECK_EQ(r2.rc, HISTO_OK);
    /* Only 0.5 is in a bucket (bucket 2: edges 0,.25,.5,.75,1; 0.5==e[2]
       left edge of bucket 2) -> weight 5. */
    CHECK_EQ(r2.weights[2], 5.0);
    for (uint32_t k = 0; k < 4; ++k)
        if (k != 2) CHECK_EQ(r2.weights[k], 0.0);
    CHECK_EQ(r2.below, 1u); /* -1 */
    CHECK_EQ(r2.above, 2u); /* 2,3 */
    CHECK_EQ(r2.nan, 1u);
}

void test_thread_determinism() {
    std::printf("[test] bit-exact invariance across thread counts\n");
    const int64_t N = 400000;
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    /* Equal-width, f64 data + weights. */
    std::vector<double> d(N), w(N);
    for (int64_t i = 0; i < N; ++i) {
        d[i] = ud(rng);
        if (i % 17 == 0) d[i] = 0.3; /* exact-ish grid hits */
        w[i] = (rng() % 2000001 - 1000000) / 1000.0;
    }
    const uint32_t B = 333;
    Result base = run_equal(d.data(), N, 0.0, 1.0, B, 1, w.data());
    CHECK_EQ(base.rc, HISTO_OK);
    for (int t : {2, 3, 4, 7, 8, 16, 32, 64}) {
        Result rt = run_equal(d.data(), N, 0.0, 1.0, B, t, w.data());
        CHECK_EQ(rt.rc, HISTO_OK);
        CHECK(rt.counts == base.counts);
        CHECK(rt.weights == base.weights); /* exact bit equality via == */
        CHECK_EQ(rt.below, base.below);
        CHECK_EQ(rt.above, base.above);
        CHECK_EQ(rt.nan, base.nan);
    }

    /* Explicit large radix edge set with wild-ish spacing + weights. */
    std::vector<double> e;
    for (int i = 0; i < 5000; ++i) {
        double t = static_cast<double>(i) / 4999.0;
        e.push_back(std::pow(10.0, -30.0 + 60.0 * t));
    }
    /* e is increasing (10^x monotone); but first edge 1e-30 and last 1e30. */
    std::vector<double> d2(N);
    for (int64_t i = 0; i < N; ++i) {
        if (i % 11 == 0) d2[i] = e[rng() % e.size()];
        else d2[i] = std::pow(10.0, -30.0 + 60.0 * ud(rng));
    }
    Result base2 = run_edges(d2.data(), N, e, 1, w.data());
    CHECK_EQ(base2.rc, HISTO_OK);
    for (int t : {1, 2, 16, 64}) {
        Result rt = run_edges(d2.data(), N, e, t, w.data());
        CHECK_EQ(rt.rc, HISTO_OK);
        CHECK(rt.counts == base2.counts);
        CHECK(rt.weights == base2.weights);
    }
}

void test_batch() {
    std::printf("[test] columnar batch\n");
    const int32_t NCOL = 128;
    const int64_t ROWS = 5000;
    std::mt19937_64 rng(31337);
    std::vector<std::vector<float>> cols(NCOL);
    std::vector<const void *> ptrs(NCOL);
    std::vector<double> lo(NCOL), hi(NCOL);
    std::vector<uint32_t> bins(NCOL);
    std::vector<uint64_t> out_cnt(static_cast<size_t>(NCOL) * 64, 0);
    std::vector<uint64_t> below(NCOL), above(NCOL), nanv(NCOL);
    for (int c = 0; c < NCOL; ++c) {
        bins[c] = (c % 5 == 0) ? 17u : 64u;
        lo[c] = -1.0 + (c % 7) * 0.1;
        hi[c] = 1.0 + (c % 3) * 0.25;
        cols[c].resize(ROWS);
        std::uniform_real_distribution<float> fd(static_cast<float>(lo[c]),
                                                 static_cast<float>(hi[c]));
        for (int64_t i = 0; i < ROWS; ++i) cols[c][i] = fd(rng);
        ptrs[c] = cols[c].data();
    }
    histo_batch b{};
    b.dtype = HISTO_F32;
    b.threads = 16;
    b.ncols = NCOL;
    b.rows = ROWS;
    b.columns = ptrs.data();
    b.col_lo = lo.data();
    b.col_hi = hi.data();
    b.col_bins = bins.data();
    b.col_weights = nullptr;
    b.out_stride = 64;
    b.counts = out_cnt.data();
    b.wsum = nullptr;
    b.below = below.data();
    b.above = above.data();
    b.nan_count = nanv.data();
    int rc = histo_batch_equal(&b);
    CHECK_EQ(rc, HISTO_OK);

    for (int c = 0; c < NCOL; ++c) {
        Result ref = run_equal(cols[c].data(), ROWS, lo[c], hi[c], bins[c], 1);
        CHECK_EQ(ref.rc, HISTO_OK);
        const uint64_t *row = out_cnt.data() + static_cast<size_t>(c) * 64;
        for (uint32_t k = 0; k < bins[c]; ++k)
            CHECK_EQ(row[k], ref.counts[k]);
        CHECK_EQ(below[c], ref.below);
        CHECK_EQ(above[c], ref.above);
        CHECK_EQ(nanv[c], ref.nan);
    }
    /* Batch with threads=1 must match too. */
    std::vector<uint64_t> out2(static_cast<size_t>(NCOL) * 64, 0);
    b.threads = 1;
    b.counts = out2.data();
    rc = histo_batch_equal(&b);
    CHECK_EQ(rc, HISTO_OK);
    CHECK(out2 == out_cnt);

    /* Weighted batch: each column's deterministic sequential Kahan sum must
     * match the single-column weighted call bit-for-bit, for T=1 and T=16. */
    std::vector<std::vector<double>> cw(NCOL);
    std::vector<const double *> wptrs(NCOL, nullptr);
    std::mt19937_64 wrng(9090);
    std::uniform_real_distribution<double> wd(-1e3, 1e3);
    for (int c = 0; c < NCOL; ++c) {
        cw[c].resize(ROWS);
        for (int64_t i = 0; i < ROWS; ++i) cw[c][i] = wd(wrng);
        wptrs[c] = cw[c].data();
    }
    std::vector<double> wout(static_cast<size_t>(NCOL) * 64, 0.0);
    histo_batch bw{};
    bw.dtype = HISTO_F32; bw.threads = 16; bw.ncols = NCOL; bw.rows = ROWS;
    bw.columns = ptrs.data(); bw.col_lo = lo.data(); bw.col_hi = hi.data();
    bw.col_bins = bins.data(); bw.col_weights = wptrs.data();
    bw.out_stride = 64; bw.counts = out_cnt.data(); bw.wsum = wout.data();
    bw.below = below.data(); bw.above = above.data(); bw.nan_count = nanv.data();
    CHECK_EQ(histo_batch_equal(&bw), HISTO_OK);
    std::vector<double> wout1(static_cast<size_t>(NCOL) * 64, 0.0);
    bw.threads = 1; bw.wsum = wout1.data();
    CHECK_EQ(histo_batch_equal(&bw), HISTO_OK);
    CHECK(wout == wout1); /* thread-count invariance of batch weights */
    for (int c = 0; c < NCOL; ++c) {
        Result ref = run_equal(cols[c].data(), ROWS, lo[c], hi[c], bins[c], 1,
                               cw[c].data());
        CHECK_EQ(ref.rc, HISTO_OK);
        const double *row = wout.data() + static_cast<size_t>(c) * 64;
        for (uint32_t k = 0; k < bins[c]; ++k)
            CHECK(row[k] == ref.weights[k]); /* exact bit equality */
    }

    /* A non-finite batch weight in column 0 is reported with the column. */
    cw[0][123] = std::nan("");
    bw.threads = 4; bw.wsum = wout.data();
    rc = histo_batch_equal(&bw);
    CHECK_EQ(rc, HISTO_ERR_WEIGHT);
    CHECK_EQ(histo_last_index(), 0);
}

void test_concurrent_same_column() {
    std::printf("[test] dozens of concurrent calls on one column\n");
    const int64_t N = 4'000'000;
    std::vector<float> data(N);
    std::mt19937_64 rng(2024);
    std::uniform_real_distribution<float> fd(0.0f, 1.0f);
    for (auto &v : data) v = fd(rng);
    const uint32_t B = 128;

    Result solo = run_equal(data.data(), N, 0.0, 1.0, B, 1);
    CHECK_EQ(solo.rc, HISTO_OK);

    constexpr int NTH = 24;
    std::vector<Result> results(NTH);
    std::vector<double> times_ms(NTH);
    std::atomic<int> started{0};
    auto worker = [&](int id) {
        started.fetch_add(1);
        auto t0 = std::chrono::steady_clock::now();
        results[id] = run_equal(data.data(), N, 0.0, 1.0, B, 1);
        auto t1 = std::chrono::steady_clock::now();
        times_ms[id] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < NTH; ++i) pool.emplace_back(worker, i);
    for (auto &t : pool) t.join();
    for (int i = 0; i < NTH; ++i) {
        CHECK_EQ(results[i].rc, HISTO_OK);
        CHECK(results[i].counts == solo.counts);
        CHECK_EQ(results[i].below, solo.below);
    }
    std::sort(times_ms.begin(), times_ms.end());
    double p99 = times_ms[static_cast<size_t>(NTH * 0.99) - 1];
    double med = times_ms[NTH / 2];
    double solo_ms = 0;
    for (int rep = 0; rep < 5; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        run_equal(data.data(), N, 0.0, 1.0, B, 1);
        auto t1 = std::chrono::steady_clock::now();
        solo_ms = std::max(solo_ms,
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf("    concurrent %d calls on %lld f32: solo-best %.2f ms, "
                "concurrent median %.2f ms p99 %.2f ms (ratio p99/solo %.2f)\n",
                NTH, (long long)N, solo_ms, med, p99, p99 / solo_ms);
    /* Loose correctness-of-isolation bound for a shared/no-lock engine;
     * the strict 1.5x SLO is measured by bench under controlled load. */
    CHECK(p99 < solo_ms * 8.0);
}

void test_small_latency() {
    std::printf("[test] small-call p99 latency (1000 f32, 32 bins)\n");
    const int N = 1000;
    std::vector<float> data(N);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> fd(0.0f, 1.0f);
    for (auto &v : data) v = fd(rng);
    std::vector<uint64_t> cnt(32);
    uint64_t be, ab, nn;
    histo_config cfg{};
    cfg.mode = HISTO_EQUAL; cfg.dtype = HISTO_F32; cfg.threads = 1;
    cfg.n = N; cfg.data = data.data(); cfg.nbins = 32;
    cfg.lo = 0.0; cfg.hi = 1.0;
    cfg.counts = cnt.data(); cfg.below = &be; cfg.above = &ab; cfg.nan_count = &nn;

    for (int i = 0; i < 300; ++i) histo_run(&cfg); /* warmup */
    std::vector<int64_t> ns;
    ns.reserve(3000);
    for (int i = 0; i < 3000; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        int rc = histo_run(&cfg);
        auto t1 = std::chrono::steady_clock::now();
        if (rc == HISTO_OK)
            ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }
    std::sort(ns.begin(), ns.end());
    int64_t p50 = ns[ns.size() / 2];
    int64_t p99 = ns[static_cast<size_t>(ns.size() * 0.99)];
    int64_t p999 = ns[static_cast<size_t>(ns.size() * 0.999)];
    std::printf("    latency ns: min %lld p50 %lld p99 %lld p999 %lld\n",
                (long long)ns.front(), (long long)p50, (long long)p99,
                (long long)p999);
    /* The contract target is p99 <= 10us on an unloaded target; keep the
     * unit assertion lenient so shared CI machines do not flake, and let
     * bench report the strict number. */
    CHECK(p99 < 50'000);
}

} /* namespace */

int main() {
    std::printf("histo test suite — %s\n", histo_version());
    test_prompt_example();
    test_f32_exact_promotion();
    test_boundary_rules();
    test_special_values();
    test_validation();
    test_weighted_accuracy_and_exclusion();
    test_thread_determinism();
    test_batch();
    test_concurrent_same_column();
    test_small_latency();
    std::printf("\n========================================\n");
    std::printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("ALL TESTS PASSED\n");
    return g_failures == 0 ? 0 : 1;
}
