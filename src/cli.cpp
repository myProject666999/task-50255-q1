/*
 * histo CLI — run one histogram from a JSON spec plus raw binary columns.
 *
 *   histo run --spec spec.json --data data.bin [--weights weights.bin]
 *             [--n N] [--dtype f32|f64] [--threads T] [--out result.json]
 *
 * spec.json:
 *   {"mode":"equal","dtype":"f32","lo":0.0,"hi":1.0,"bins":256}
 *   {"mode":"edges","dtype":"f64","edges":[0.0,0.1,...,1.0]}
 *
 * Raw files are native little-endian IEEE arrays (x86_64 target).
 * On success the result JSON is written to --out or stdout.  On validation
 * / runtime error a JSON diagnostic is written to stderr and the process
 * exits with status 2.
 */
#include "histo/histogram.h"
#include "json_min.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr <<
        "histo — exact deterministic column histogram engine\n"
        "Usage:\n"
        "  histo run --spec <spec.json> --data <data.bin> [options]\n"
        "Options:\n"
        "  --weights <w.bin>   raw float64 weights, one per value\n"
        "  --n <N>              element count (default: file size / elem size)\n"
        "  --dtype <f32|f64>   override spec/data dtype\n"
        "  --threads <1..64>    worker count (default 1)\n"
        "  --out <result.json> write result JSON here (default stdout)\n"
        "  --version            print version\n";
}

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char *>(out.data()), sz))
        return false;
    return true;
}

std::string num_json(double d) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    return std::string(buf);
}

void emit_error(int code, int64_t index, const std::string &msg) {
    std::cerr << "{\"ok\":false,\"code\":" << code
              << ",\"index\":" << index
              << ",\"error\":\"" << jsonmin::json_escape(msg) << "\"}\n";
}

int run_cmd(int argc, char **argv) {
    std::string spec_path, data_path, weight_path, out_path;
    int dtype_override = -1;
    int threads = 1;
    int64_t n_override = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "缺少参数 " << name << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--spec") spec_path = need("--spec");
        else if (a == "--data") data_path = need("--data");
        else if (a == "--weights") weight_path = need("--weights");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--n") n_override = std::stoll(need("--n"));
        else if (a == "--threads") threads = std::stoi(need("--threads"));
        else if (a == "--dtype") {
            std::string d = need("--dtype");
            if (d == "f32" || d == "float32") dtype_override = HISTO_F32;
            else if (d == "f64" || d == "float64") dtype_override = HISTO_F64;
            else { std::cerr << "--dtype 只能是 f32 或 f64\n"; return 2; }
        } else if (a == "--version") {
            std::cout << histo_version() << "\n";
            return 0;
        } else {
            std::cerr << "未知参数: " << a << "\n";
            usage();
            return 2;
        }
    }

    if (spec_path.empty() || data_path.empty()) {
        usage();
        return 2;
    }

    std::string spec_text;
    {
        std::ifstream f(spec_path);
        if (!f) {
            emit_error(HISTO_ERR_ARG, -1, "无法打开 spec 文件: " + spec_path);
            return 2;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        spec_text = ss.str();
    }
    jsonmin::Value spec;
    std::string jerr;
    if (!jsonmin::parse(spec_text, spec, jerr)) {
        emit_error(HISTO_ERR_ARG, -1, "spec JSON 解析失败: " + jerr);
        return 2;
    }

    const jsonmin::Value *mode_v = spec.find("mode");
    const jsonmin::Value *dtype_v = spec.find("dtype");
    if (!mode_v || mode_v->type != jsonmin::Value::STR) {
        emit_error(HISTO_ERR_ARG, -1, "spec 缺少字符串字段 mode");
        return 2;
    }
    int mode;
    if (mode_v->str == "equal") mode = HISTO_EQUAL;
    else if (mode_v->str == "edges") mode = HISTO_EDGES;
    else {
        emit_error(HISTO_ERR_ARG, -1, "mode 必须是 \"equal\" 或 \"edges\"");
        return 2;
    }

    int dtype = HISTO_F32;
    if (dtype_v && dtype_v->type == jsonmin::Value::STR) {
        if (dtype_v->str == "f32" || dtype_v->str == "float32") dtype = HISTO_F32;
        else if (dtype_v->str == "f64" || dtype_v->str == "float64") dtype = HISTO_F64;
        else { emit_error(HISTO_ERR_ARG, -1, "spec dtype 只能是 f32/f64"); return 2; }
    }
    if (dtype_override >= 0) dtype = dtype_override;

    /* Load data column. */
    std::vector<uint8_t> data_bytes;
    if (!read_file(data_path, data_bytes)) {
        emit_error(HISTO_ERR_ARG, -1, "无法读取数据文件: " + data_path);
        return 2;
    }
    size_t elem_size = (dtype == HISTO_F32) ? 4 : 8;
    int64_t n = n_override;
    if (n < 0) n = static_cast<int64_t>(data_bytes.size() / elem_size);
    if (n < 0) { emit_error(HISTO_ERR_ARG, -1, "n 非法"); return 2; }
    if (static_cast<uint64_t>(n) * elem_size > data_bytes.size()) {
        emit_error(HISTO_ERR_ARG, -1,
                    "数据文件字节数不足以容纳 n=" + std::to_string(n) +
                        " 个 " + (dtype == HISTO_F32 ? "f32" : "f64") + " 值");
        return 2;
    }

    /* Load weights. */
    std::vector<uint8_t> weight_bytes;
    const double *weights = nullptr;
    static const double kZeroWeight = 0.0;
    if (!weight_path.empty()) {
        if (!read_file(weight_path, weight_bytes)) {
            emit_error(HISTO_ERR_ARG, -1, "无法读取权重文件: " + weight_path);
            return 2;
        }
        if (static_cast<uint64_t>(n) * sizeof(double) > weight_bytes.size()) {
            emit_error(HISTO_ERR_ARG, -1, "权重文件字节数不足以容纳 n 个 f64");
            return 2;
        }
        /* An empty weight file with n==0 still means "weighted call": keep
         * a valid non-null pointer so the zero-length weighted path runs. */
        weights = weight_bytes.empty()
                      ? &kZeroWeight
                      : reinterpret_cast<const double *>(weight_bytes.data());
    }

    histo_config cfg{};
    cfg.mode = mode;
    cfg.dtype = dtype;
    cfg.threads = threads;
    cfg.n = n;
    cfg.data = data_bytes.data();
    cfg.weights = weights;

    std::vector<double> edges;
    uint32_t nbins = 0;

    if (mode == HISTO_EQUAL) {
        const jsonmin::Value *lo_v = spec.find("lo");
        const jsonmin::Value *hi_v = spec.find("hi");
        const jsonmin::Value *bins_v = spec.find("bins");
        if (!lo_v || lo_v->type != jsonmin::Value::NUM ||
            !hi_v || hi_v->type != jsonmin::Value::NUM ||
            !bins_v || bins_v->type != jsonmin::Value::NUM) {
            emit_error(HISTO_ERR_ARG, -1,
                        "equal 模式需要数值字段 lo, hi, bins");
            return 2;
        }
        cfg.lo = lo_v->number;
        cfg.hi = hi_v->number;
        long b = static_cast<long>(bins_v->number);
        if (b < 0 || b > 65536) {
            /* Let the library produce the canonical error, but nbins is u32. */
            b = (b < 0) ? 0 : b;
        }
        nbins = static_cast<uint32_t>(b);
        cfg.nbins = nbins;
    } else {
        const jsonmin::Value *e_v = spec.find("edges");
        if (!e_v || e_v->type != jsonmin::Value::ARR) {
            emit_error(HISTO_ERR_ARG, -1,
                        "edges 模式需要数值数组字段 edges");
            return 2;
        }
        edges.reserve(e_v->arr.size());
        for (const auto &v : e_v->arr) {
            if (v.type != jsonmin::Value::NUM) {
                emit_error(HISTO_ERR_ARG, -1, "edges 数组必须全部是数值");
                return 2;
            }
            edges.push_back(v.number);
        }
        cfg.edges = edges.data();
        cfg.nedges = static_cast<uint32_t>(edges.size());
        nbins = cfg.nedges > 0 ? cfg.nedges - 1 : 0;
    }

    std::vector<uint64_t> counts(nbins ? nbins : 1, 0);
    std::vector<double> wsum(weights ? (nbins ? nbins : 1) : 0, 0.0);
    uint64_t below = 0, above = 0, nan_count = 0;
    cfg.counts = counts.data();
    cfg.wsum = weights ? wsum.data() : nullptr;
    cfg.below = &below;
    cfg.above = &above;
    cfg.nan_count = &nan_count;

    auto t0 = std::chrono::steady_clock::now();
    int rc = histo_run(&cfg);
    auto t1 = std::chrono::steady_clock::now();
    int64_t elapsed_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();

    if (rc != HISTO_OK) {
        emit_error(rc, histo_last_index(), histo_last_message());
        return 2;
    }

    std::ostringstream out;
    out << "{\"ok\":true,\"version\":\"" << histo_version() << "\","
        << "\"mode\":\"" << (mode == HISTO_EQUAL ? "equal" : "edges") << "\","
        << "\"dtype\":\"" << (dtype == HISTO_F32 ? "f32" : "f64") << "\","
        << "\"threads\":" << threads << ",\"n\":" << n
        << ",\"nbins\":" << nbins
        << ",\"elapsed_ns\":" << elapsed_ns
        << ",\"below\":" << below << ",\"above\":" << above
        << ",\"nan\":" << nan_count << ",\"counts\":[";
    for (uint32_t k = 0; k < nbins; ++k) {
        if (k) out << ',';
        out << counts[k];
    }
    out << ']';
    if (weights) {
        out << ",\"weights\":[";
        for (uint32_t k = 0; k < nbins; ++k) {
            if (k) out << ',';
            out << num_json(wsum[k]);
        }
        out << ']';
    }
    out << "}\n";

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        if (!f) {
            emit_error(HISTO_ERR_ARG, -1, "无法写入输出文件: " + out_path);
            return 2;
        }
        f << out.str();
    } else {
        std::cout << out.str();
    }
    return 0;
}

} /* namespace */

int main(int argc, char **argv) {
    if (argc >= 2 && std::string(argv[1]) == "run") {
        return run_cmd(argc - 1, argv + 1);
    }
    if (argc == 2 && (std::string(argv[1]) == "--version" ||
                      std::string(argv[1]) == "-V")) {
        std::cout << histo_version() << "\n";
        return 0;
    }
    if (argc == 2 && (std::string(argv[1]) == "--help" ||
                      std::string(argv[1]) == "-h")) {
        usage();
        return 0;
    }
    usage();
    return (argc == 1) ? 0 : 2;
}
