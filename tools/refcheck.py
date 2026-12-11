#!/usr/bin/env python3 -I
"""
Independent oracle + end-to-end differential acceptance for the histo CLI.

Layers:
  1. Pure-Python reference implementing the prompt contract directly
     (exact f32->f64 promotion, IEEE comparisons, canonical edge rule,
     math.fsum weights).  It shares no code with the C++ engine.
  2. Hundreds of deterministic adversarial/random cases: canonical example,
     exact boundary hits, 1-ULP-spaced edges, wild scale gaps, zeros,
     +/-inf, all NaN payloads, subnormals, degenerate grids, adversarial
     weights.  Every case is run through the built CLI with several thread
     counts and compared exactly (counts, special counts, weight bits).
  3. Equal-width vs explicit consistency: the oracle generates the equal
     edge doubles with the same float64 formula, feeds them as an explicit
     edge list to the CLI, and asserts byte-for-byte identical counts.
  4. Validation/error cases: wrong codes, boundary indices and positions.

Run:  python3 -I tools/refcheck.py [--cli PATH] [--keep]
Exit code 0 iff every check passes.
"""
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLI = os.path.join(ROOT, "build", "histo")

CHECKS = 0
FAILURES = []


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(msg)
        print("  FAIL:", msg)


# ---------------------------------------------------------------------------
# Pure-Python oracle (the independent specification)
# ---------------------------------------------------------------------------

def equal_edges(lo, hi, b):
    """Same natural float64 left-to-right formula as the C++ generator."""
    edges = [0.0] * (b + 1)
    edges[0] = lo
    edges[b] = hi
    span = hi - lo
    for i in range(1, b):
        edges[i] = lo + (span * float(i)) / float(b)
    return edges


def decode_column(raw, dtype):
    if dtype == "f32":
        return [struct.unpack("<f", raw[i:i + 4])[0]
                for i in range(0, len(raw), 4)]
    return [struct.unpack("<d", raw[i:i + 8])[0]
            for i in range(0, len(raw), 8)]


def encode_column(values, dtype):
    fmt = "<f" if dtype == "f32" else "<d"
    return b"".join(struct.pack(fmt, v) for v in values)


def classify(v, edges, b):
    """Return (code, bucket) where code in {'bucket','under','over','nan'}
    and bucket in 0..b-1.  Canonical upper_bound edge rule."""
    if math.isnan(v):
        return "nan", -1
    e0, eB = edges[0], edges[b]
    if v < e0:
        return "under", -1
    if v > eB:
        return "over", -1
    # first index j with edges[j] > v  (bisect_right)
    lo, hi = 0, b + 1
    while lo < hi:
        m = (lo + hi) // 2
        if v < edges[m]:
            hi = m
        else:
            lo = m + 1
    jq = lo
    k = jq - 1 if jq > 0 else 0
    if k >= b:
        k = b - 1
    return "bucket", k


def oracle(data_values, dtype, mode, spec, weights=None):
    """Compute expected result dict."""
    if mode == "equal":
        edges = equal_edges(float(spec["lo"]), float(spec["hi"]),
                            int(spec["bins"]))
        b = int(spec["bins"])
    else:
        edges = [float(x) for x in spec["edges"]]
        b = len(edges) - 1

    counts = [0] * b
    under = over = nan = 0
    wsum = [0.0] * b
    wabs = [0.0] * b
    bad_weight = None

    for i, v in enumerate(data_values):
        kind, k = classify(v, edges, b)
        if kind == "nan":
            nan += 1
        elif kind == "under":
            under += 1
        elif kind == "over":
            over += 1
        else:
            counts[k] += 1
        if weights is not None:
            w = weights[i]
            if not math.isfinite(w):
                if bad_weight is None:
                    bad_weight = i
            elif kind == "bucket":
                wsum[k] += w  # naive accumulator replaced below by fsum groups
                wabs[k] += abs(w)

    # Exact-ish per-bucket reference sums via math.fsum.
    if weights is not None:
        groups = [[] for _ in range(b)]
        absgroups = [[] for _ in range(b)]
        for v, w in zip(data_values, weights):
            kind, k = classify(v, edges, b)
            if math.isfinite(w) and kind == "bucket":
                groups[k].append(w)
                absgroups[k].append(abs(w))
        exact = [math.fsum(groups[k]) for k in range(b)]
        scale = [math.fsum(absgroups[k]) for k in range(b)]
    else:
        exact = None
        scale = None

    return {"counts": counts, "below": under, "above": over, "nan": nan,
            "weights_exact": exact, "wscale": scale, "bad_weight": bad_weight,
            "edges": edges, "nbins": b}


# ---------------------------------------------------------------------------
# CLI driver
# ---------------------------------------------------------------------------

class Cli:
    def __init__(self, path):
        self.path = path

    def run(self, spec_path, data_path, threads=1, weight_path=None,
            dtype_override=None, n=None):
        args = [self.path, "run", "--spec", spec_path, "--data", data_path,
                "--threads", str(threads)]
        if weight_path:
            args += ["--weights", weight_path]
        if dtype_override:
            args += ["--dtype", dtype_override]
        if n is not None:
            args += ["--n", str(n)]
        p = subprocess.run(args, capture_output=True, text=True)
        out = None
        try:
            out = json.loads(p.stdout)
        except Exception:
            pass
        err = None
        try:
            err = json.loads(p.stderr.strip().splitlines()[-1])
        except Exception:
            err = {"raw": p.stderr}
        return p.returncode, out, err, p.stdout, p.stderr


def write_case(work, name, dtype, values, spec, weights=None):
    dpath = os.path.join(work, name + ".bin")
    spath = os.path.join(work, name + ".json")
    wpath = None
    with open(dpath, "wb") as f:
        f.write(encode_column(values, dtype))
    with open(spath, "w") as f:
        json.dump(spec, f)
    if weights is not None:
        wpath = os.path.join(work, name + ".w.bin")
        with open(wpath, "wb") as f:
            f.write(b"".join(struct.pack("<d", w) for w in weights))
    return spath, dpath, wpath


def compare_result(tag, rc, out, exp, threads, want_weights):
    if rc != 0 or out is None or not out.get("ok"):
        check(False, f"{tag} T={threads}: CLI 失败 rc={rc} err={out or ''}")
        return False
    ok = True
    if out["counts"] != exp["counts"]:
        check(False, f"{tag} T={threads}: counts 不一致\n"
                     f"  got={out['counts'][:20]}{'...' if len(out['counts'])>20 else ''}\n"
                     f"  exp={exp['counts'][:20]}{'...' if len(exp['counts'])>20 else ''}")
        ok = False
    for key, ek in (("below", exp["below"]), ("above", exp["above"]),
                     ("nan", exp["nan"])):
        if out.get(key) != ek:
            check(False, f"{tag} T={threads}: {key} got {out.get(key)} exp {ek}")
            ok = False
    if out.get("n") != sum(exp["counts"]) + exp["below"] + exp["above"] + exp["nan"]:
        check(False, f"{tag}: n 与守恒不符")
        ok = False
    if want_weights:
        wg = out.get("weights")
        if wg is None or len(wg) != exp["nbins"]:
            check(False, f"{tag} T={threads}: 缺少 weights")
            ok = False
        else:
            for k, (got, exact, sc) in enumerate(zip(wg, exp["weights_exact"],
                                                    exp["wscale"])):
                tol = 1e-12 * sc + 1e-300
                if abs(got - exact) > tol:
                    check(False, f"{tag} T={threads}: 桶 {k} 权重误差 "
                                 f"got={got!r} exact={exact!r} scale={sc:.3e} "
                                 f"err={abs(got-exact):.3e} tol={tol:.3e}")
                    ok = False
    return ok


def run_case(cli, work, name, dtype, values, spec, weights=None,
             thread_list=(1, 4, 16, 64), check_equal_consistency=True):
    """Run one case across thread counts and against the oracle."""
    mode = spec["mode"]
    exp = oracle(values, dtype, mode, spec, weights)
    spath, dpath, wpath = write_case(work, name, dtype, values, spec, weights)

    results = {}
    for t in thread_list:
        rc, out, err, _, _ = cli.run(spath, dpath, t, wpath,
                                     dtype_override=dtype)
        results[t] = (rc, out)
        compare_result(f"{name}/{mode}/{dtype}", rc, out, exp, t,
                       weights is not None)
        if rc != 0:
            print(f"   diag: {err}")

    # Bit-exact invariance across thread counts (weights compared as parsed
    # doubles; %.17g output round-trips the exact bits).
    base = results.get(1, (0, None))[1]
    if base and base.get("ok"):
        for t in thread_list[1:]:
            o = results[t][1]
            if not o or not o.get("ok"):
                continue
            if o["counts"] != base["counts"]:
                check(False, f"{name}: counts 随线程数变化 T=1 vs {t}")
            if o.get("below") != base["below"] or o.get("above") != base["above"] \
                    or o.get("nan") != base["nan"]:
                check(False, f"{name}: 特殊计数随线程数变化 T=1 vs {t}")
            if weights is not None and base.get("weights") is not None:
                if o.get("weights") != base.get("weights"):
                    # Find first differing bucket for the report.
                    diffs = [(k, a, b) for k, (a, b) in
                             enumerate(zip(o["weights"], base["weights"]))
                             if a != b][:5]
                    check(False, f"{name}: 权重位不一致 T=1 vs {t}: {diffs}")

    # Equal-width must be identical to feeding the generated edges explicitly.
    # Degenerate ranges can round several division positions to the same
    # double; the explicit contract then correctly rejects a non-strict
    # list, so the cross-check only applies when the generated edges are strict.
    edges_strict = all(exp["edges"][i] > exp["edges"][i - 1]
                       for i in range(1, len(exp["edges"])))
    if mode == "equal" and check_equal_consistency and edges_strict:
        espec = {"mode": "edges", "dtype": dtype, "edges": exp["edges"]}
        epath = os.path.join(work, name + "_asedges.json")
        with open(epath, "w") as f:
            json.dump(espec, f)
        rc, out, err, _, _ = cli.run(epath, dpath, 1, wpath,
                                     dtype_override=dtype)
        if rc != 0 or not out.get("ok"):
            check(False, f"{name}: 等宽转显式 edges 运行失败 {err}")
        else:
            if out["counts"] != exp["counts"] or out["below"] != exp["below"] \
                    or out["above"] != exp["above"] or out["nan"] != exp["nan"]:
                check(False, f"{name}: 等宽与显式分界值归属不一致\n"
                             f"  equal={exp['counts']}\n"
                             f"  edges ={out['counts']}")
            if weights is not None and results[1][1] and \
                    results[1][1].get("weights") and \
                    out.get("weights") != results[1][1].get("weights"):
                check(False, f"{name}: 等宽/显式权重和不一致")
    return exp


# ---------------------------------------------------------------------------
# Case battery
# ---------------------------------------------------------------------------

def ulp_up(x, n=1):
    """n nextafter steps toward +inf (finite x)."""
    for _ in range(n):
        x = math.nextafter(x, math.inf)
    return x


def ulp_down(x, n=1):
    for _ in range(n):
        x = math.nextafter(x, -math.inf)
    return x


def build_battery(work, cli):
    rnd = random.Random(50255)
    fixed_nan = [struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0],
                 struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0],
                 float("nan")]

    # ---- 1. The worked example from the prompt -------------------------
    vals = [0.3, 0.7]
    run_case(cli, work, "prompt_example_f64", "f64", vals,
             {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 10},
             thread_list=(1, 16))
    # Explicit assertions on the prompt example.
    sp, dp, _ = write_case(work, "prompt_ex", "f64", [0.3, 0.7],
                           {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 10,
                            "dtype": "f64"})
    rc, out, err, _, _ = cli.run(sp, dp, 1, dtype_override="f64")
    check(rc == 0 and out["counts"][3] == 1 and out["counts"][7] == 1,
          f"prompt 例子 0.3->3, 0.7->7: {out.get('counts') if out else err}")

    # ---- 2. Canonical boundary-hit batteries, f64 and f32 --------------
    for B in (1, 2, 3, 10, 16, 256):
        lo, hi = 0.0, 1.0
        edges = equal_edges(lo, hi, B)
        vals = []
        for e in edges:
            vals += [e, ulp_down(e), ulp_up(e)]
        vals += [0.0, -0.0, math.inf, -math.inf] + fixed_nan
        run_case(cli, work, f"edgehits_b{B}", "f64", vals,
                 {"mode": "edges", "edges": edges},
                 thread_list=(1, 2, 16, 64))
        run_case(cli, work, f"eq_edgehits_b{B}", "f64", vals,
                 {"mode": "equal", "lo": lo, "hi": hi, "bins": B},
                 thread_list=(1, 8))

    # f32 values that are exactly representable and equal to f64 edges.
    f32_edge_vals = []
    for e in equal_edges(0.0, 1.0, 10):
        f32_edge_vals.append(struct.unpack("<f", struct.pack("<f", e))[0])
    f32_edge_vals += [0.0, -0.0, 1.0, math.inf, -math.inf] + fixed_nan[:1]
    run_case(cli, work, "f32_exact_edges", "f32", f32_edge_vals,
             {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 10},
             thread_list=(1, 16))
    # The documented trap: f32(0.7) is strictly below f64 edge 0.7.
    v7 = struct.unpack("<f", struct.pack("<f", 0.7))[0]
    sp7, dp7, _ = write_case(
        work, "f32_07", "f32",
        [v7, struct.unpack("<f", struct.pack("<f", 0.3))[0]],
        {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 10, "dtype": "f32"})
    rc, out, err, _, _ = cli.run(sp7, dp7, 1, dtype_override="f32")
    check(out and out["counts"][6] == 1 and out["counts"][3] == 1,
          f"f32 精确值口径: f32(0.7)->桶6, f32(0.3)->桶3, got {out['counts'] if out else err}")

    # ---- 3. Random equal-width cases across scales/shapes -------------
    scale_pairs = [
        (0.0, 1.0), (-1.0, 1.0), (-100.0, 100.0), (0.0, 1000.0),
        (1e-30, 1e30), (-1e30, 1e30), (1e100, 1e100 + 1e90),
        (0.0, 5e-324),            # degenerate: range ~ one subnormal
        (-5e-324, 5e-324),
        (1.7e308, 1.79e308),
        (-0.0, 1.0),
    ]
    for ci, (lo, hi) in enumerate(scale_pairs):
        B = rnd.choice([1, 2, 7, 10, 32, 64, 256, 1000])
        edges = equal_edges(lo, hi, B)
        vals = []
        for _ in range(4000):
            kind = rnd.random()
            if kind < 0.55:
                t = rnd.random()
                vals.append(lo + (hi - lo) * t)
            elif kind < 0.75:
                vals.append(rnd.choice(edges))          # exact edge hit
            elif kind < 0.85:
                e = rnd.choice(edges)
                vals.append(rnd.choice([ulp_up(e), ulp_down(e)]))
            elif kind < 0.92:
                vals.append(rnd.uniform(lo - abs(hi - lo) * 0.5,
                                        hi + abs(hi - lo) * 0.5))
            else:
                vals.append(rnd.choice([0.0, -0.0, math.inf, -math.inf,
                                        rnd.choice(fixed_nan)]))
        run_case(cli, work, f"rand_eq_{ci}", "f64", vals,
                 {"mode": "equal", "lo": lo, "hi": hi, "bins": B},
                 thread_list=(1, 3, 16, 64))
        # Same data as f32 where sensible (values get rounded to f32 bits,
        # oracle decodes them back to exact f32 values).
        if ci < 6:
            fvals = [struct.unpack("<f", struct.pack("<f", v))[0]
                     if math.isfinite(v) and abs(v) < 3e38 else v
                     for v in vals]
            run_case(cli, work, f"rand_eq_{ci}_f32", "f32", fvals,
                     {"mode": "equal", "lo": lo, "hi": hi, "bins": B},
                     thread_list=(1, 16))

    # ---- 4. Explicit edges: 1-ULP chains and wild spacing -------------
    # 4a. Dense 1-ULP-spaced edge chain around 1.0 (and around tiny values).
    for center, nedge, tag in ((1.0, 4096, "ulp1"), (0.5, 65536, "ulp64k"),
                               (1e-200, 2048, "ulpfine")):
        e = center
        edges = [e]
        for _ in range(nedge - 1):
            e = math.nextafter(e, math.inf)
            edges.append(e)
        vals = list(edges) + [ulp_down(edges[0]), ulp_up(edges[-1])]
        for _ in range(3000):
            vals.append(rnd.choice(edges) if rnd.random() < 0.6
                        else rnd.choice([math.nextafter(rnd.choice(edges),
                                                        math.inf),
                                         math.nextafter(rnd.choice(edges),
                                                        -math.inf)]))
        vals += [math.inf, -math.inf, float("nan")]
        tl = (1, 16) if nedge <= 4096 else (1, 8)
        run_case(cli, work, f"explicit_{tag}", "f64", vals,
                 {"mode": "edges", "edges": edges}, thread_list=tl)

    # 4b. Wild spacing: clusters across log scales with 1-ULP intra gaps.
    edges = []
    scales = [10.0 ** (-30 + 60 * c / 63.0) for c in range(64)]
    for si, sc in enumerate(scales):
        base = sc if si % 2 == 0 else -sc
        cluster = [base]
        e = base
        for _ in range(1023):
            e = math.nextafter(e, math.copysign(math.inf, base))
            cluster.append(e)
        if edges and cluster[0] <= edges[-1]:
            # force a gap: jump to a clearly larger magnitude on the + side
            jump = edges[-1] + math.ulp(edges[-1]) * 1000
            cluster = [jump] + [math.nextafter(jump + k * math.ulp(jump),
                                               math.inf) for k in range(1023)]
        edges.extend(cluster)
    edges = sorted(set(edges))
    # Guarantee strict increase after set/sort.
    strict = [edges[0]]
    for e in edges[1:]:
        if e > strict[-1]:
            strict.append(e)
    edges = strict
    vals = list(edges[:: max(1, len(edges) // 4000)])
    for _ in range(6000):
        c = rnd.choice(edges)
        vals.append(c if rnd.random() < 0.5 else rnd.uniform(edges[0], edges[-1]))
    vals += [math.inf, -math.inf, float("nan")]
    run_case(cli, work, "explicit_wild", "f64", vals,
             {"mode": "edges", "edges": edges}, thread_list=(1, 16, 64),
             check_equal_consistency=False)

    # 4c. Random strictly-increasing edge lists.
    for ci in range(20):
        M = rnd.choice([2, 3, 5, 64, 257, 1000, 4096])
        raw = sorted(rnd.uniform(-10, 10) for _ in range(M * 3))
        edges = []
        for x in raw:
            if not edges or x > edges[-1]:
                edges.append(x)
            if len(edges) == M:
                break
        if len(edges) < 2:
            edges = [0.0, 1.0]
        vals = [rnd.uniform(edges[0], edges[-1]) for _ in range(3000)]
        vals += edges[:] + [edges[0], edges[-1]]
        run_case(cli, work, f"explicit_rand_{ci}", "f64", vals,
                 {"mode": "edges", "edges": edges},
                 thread_list=(1, 2, 16))

    # ---- 5. Weighted cases --------------------------------------------
    weight_cases = [
        ("w_uniform", "f32", {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 64},
         lambda r: [r.random() for _ in range(20000)],
         lambda r: [r.random() for _ in range(20000)]),
        ("w_signed", "f64", {"mode": "equal", "lo": -1.0, "hi": 1.0, "bins": 32},
         lambda r: [r.uniform(-1, 1) for _ in range(20000)],
         lambda r: [r.uniform(-1e6, 1e6) for _ in range(20000)]),
        ("w_adversarial", "f64", {"mode": "edges",
                                  "edges": equal_edges(0.0, 1.0, 16)},
         lambda r: [r.random() for _ in range(30000)],
         lambda r: [1e16 if i % 1000 == 0 else rnd.choice([0.0, 1.0, -1.0,
                                                           1e-300, 1e300])
                    for i in range(30000)]),
        ("w_zeros", "f32", {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 8},
         lambda r: [0.5] * 5000,
         lambda r: [0.0] * 5000),
    ]
    for name, dtype, spec, vgen, wgen in weight_cases:
        r = random.Random(900 + len(name))
        vals = vgen(r)
        wts = wgen(r)
        run_case(cli, work, name, dtype, vals, spec, weights=wts,
                 thread_list=(1, 2, 16, 64))

    # Bad weights must error with the first position, for every thread count.
    for bad in (float("nan"), math.inf, -math.inf):
        wts = [1.0] * 100
        pos = 37
        wts[pos] = bad
        sp, dp, wp = write_case(work, f"badw_{str(bad)}", "f32",
                                [rnd.random() for _ in range(100)],
                                {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 8},
                                wts)
        for t in (1, 16):
            rc, out, err, _, _ = cli.run(sp, dp, t, wp, dtype_override="f32")
            check(rc != 0 and err.get("code") == 5 and err.get("index") == pos,
                  f"坏权重 {bad} T={t}: 应报 code=5 index={pos}, got rc={rc} err={err}")
    # Bad weight on an overflow data point still errors.
    wts = [1.0] * 10
    wts[3] = math.nan
    vals = [2.0] * 10  # all above hi=1
    sp, dp, wp = write_case(work, "badw_overflow", "f64", vals,
                            {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 4},
                            wts)
    rc, out, err, _, _ = cli.run(sp, dp, 1, wp, dtype_override="f64")
    check(rc != 0 and err.get("code") == 5 and err.get("index") == 3,
          f"溢出点上的坏权重也必须报错: {err}")

    # ---- 6. Validation / error contract ------------------------------
    def expect_error(name, spec_obj, data_values=None, dtype="f64",
                     expect_code=None, expect_index=None, msg_contains=None,
                     threads=1, weights=None):
        vals = data_values if data_values is not None else [0.5] * 4
        sp, dp, wp = write_case(work, name, dtype, vals, spec_obj, weights)
        rc, out, err, so, se = cli.run(sp, dp, threads, wp,
                                        dtype_override=dtype)
        ok = rc != 0 and isinstance(err, dict) and err.get("ok") is not True
        if expect_code is not None:
            ok = ok and err.get("code") == expect_code
        if expect_index is not None:
            ok = ok and err.get("index") == expect_index
        if msg_contains:
            ok = ok and msg_contains in str(err.get("error", ""))
        check(ok, f"错误用例 {name}: 期望 code={expect_code} idx={expect_index} "
                  f"msg~{msg_contains!r}, got rc={rc} err={err}")

    expect_error("bins_zero", {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 0},
                 expect_code=2, msg_contains="桶数")
    expect_error("bins_too_big", {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 65537},
                 expect_code=2)
    expect_error("lo_nan", {"mode": "equal", "lo": float("nan"), "hi": 1.0, "bins": 10},
                 expect_code=3, msg_contains="下界")
    expect_error("hi_inf", {"mode": "equal", "lo": 0.0, "hi": math.inf, "bins": 10},
                 expect_code=3, msg_contains="上界")
    expect_error("lo_eq_hi", {"mode": "equal", "lo": 0.5, "hi": 0.5, "bins": 10},
                 expect_code=3, msg_contains="严格小于")
    expect_error("lo_gt_hi", {"mode": "equal", "lo": 2.0, "hi": 1.0, "bins": 10},
                 expect_code=3)
    expect_error("edge_dup", {"mode": "edges", "edges": [0.0, 0.2, 0.2, 0.5, 1.0]},
                 expect_code=4, expect_index=2, msg_contains="重复")
    expect_error("edge_rev", {"mode": "edges", "edges": [0.0, 0.4, 0.3, 1.0]},
                 expect_code=4, expect_index=2, msg_contains="逆序")
    expect_error("edge_nan", {"mode": "edges", "edges": [0.0, float("nan"), 1.0]},
                 expect_code=4, expect_index=1, msg_contains="有限")
    expect_error("edge_inf", {"mode": "edges", "edges": [0.0, math.inf, 1.0]},
                 expect_code=4, expect_index=1)
    expect_error("edge_one", {"mode": "edges", "edges": [0.0]}, expect_code=4)
    expect_error("threads_zero", {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 8},
                 expect_code=6, threads=0)
    expect_error("threads_65", {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 8},
                 expect_code=6, threads=65)
    # 65538 valid boundaries -> bucket count 65537 > 65536 rejected.
    big_edges = [i / 65537.0 for i in range(65538)]
    expect_error("edges_too_many", {"mode": "edges", "edges": big_edges},
                 expect_code=4)

    # ---- 7. Empty column ---------------------------------------------
    run_case(cli, work, "empty", "f64", [],
             {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 10},
             thread_list=(1, 16))
    run_case(cli, work, "empty_w", "f32", [],
             {"mode": "equal", "lo": 0.0, "hi": 1.0, "bins": 10},
             weights=[], thread_list=(1, 16))


def main():
    cli_path = DEFAULT_CLI
    keep = False
    args = sys.argv[1:]
    if "--cli" in args:
        cli_path = args[args.index("--cli") + 1]
    if "--keep" in args:
        keep = True
    if not os.path.exists(cli_path):
        print(f"CLI 不存在: {cli_path}；先运行 make")
        return 2

    work = tempfile.mkdtemp(prefix="histo-refcheck-")
    print(f"[refcheck] 工作目录 {work}")
    try:
        cli = Cli(cli_path)
        build_battery(work, cli)
    finally:
        if keep:
            print(f"[refcheck] 保留用例目录 {work}")
        else:
            import shutil
            shutil.rmtree(work, ignore_errors=True)

    print(f"\n[refcheck] 共 {CHECKS} 项检查，失败 {len(FAILURES)} 项")
    if FAILURES:
        print("失败列表:")
        for m in FAILURES[:40]:
            print(" -", m)
        return 1
    print("[refcheck] 全部通过 ✔")
    return 0


if __name__ == "__main__":
    sys.exit(main())
