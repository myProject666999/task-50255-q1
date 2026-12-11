/*
 * json_min.hpp — a small, strict-enough JSON parser for the histo CLI
 * specification files and JSON diagnostics.  Numbers are converted with
 * strtod (correctly rounded binary64 on glibc).  No external dependency.
 */
#ifndef HISTO_JSON_MIN_HPP
#define HISTO_JSON_MIN_HPP

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace jsonmin {

struct Value {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;

    const Value *find(const std::string &key) const {
        if (type != OBJ) return nullptr;
        for (const auto &kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    const Value &at(const std::string &key) const {
        const Value *v = find(key);
        return *v;
    }
};

class Parser {
public:
    Parser(const char *begin, const char *end)
        : base_(begin), p_(begin), end_(end) {}

    bool parse(Value &out, std::string &err) {
        skip_ws();
        if (!parse_value(out)) {
            err = "JSON 解析失败，位置 " + std::to_string(p_ - base_);
            return false;
        }
        skip_ws();
        if (p_ != end_) {
            err = "JSON 末尾有多余字符，位置 " + std::to_string(p_ - base_);
            return false;
        }
        return true;
    }

private:
    const char *base_;
    const char *p_;
    const char *end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' ||
                             *p_ == '\r'))
            ++p_;
    }

    bool consume(char c) {
        if (p_ < end_ && *p_ == c) { ++p_; return true; }
        return false;
    }

    bool parse_value(Value &v) {
        skip_ws();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '{') return parse_object(v);
        if (c == '[') return parse_array(v);
        if (c == '"') { v.type = Value::STR; return parse_string(v.str); }
        if (c == 't' || c == 'f') return parse_bool(v);
        if (c == 'n') return parse_null(v);
        /* Lenient numeric tokens used by Python's json and many producers;
         * the histogram library then applies the authoritative validation. */
        if (std::strncmp(p_, "NaN", 3) == 0) {
            p_ += 3; v.type = Value::NUM; v.number =
                std::numeric_limits<double>::quiet_NaN();
            return true;
        }
        if (std::strncmp(p_, "Infinity", 8) == 0) {
            p_ += 8; v.type = Value::NUM;
            v.number = std::numeric_limits<double>::infinity();
            return true;
        }
        if (c == '-' && p_ + 1 < end_ && p_[1] == 'I' &&
            std::strncmp(p_, "-Infinity", 9) == 0) {
            p_ += 9; v.type = Value::NUM;
            v.number = -std::numeric_limits<double>::infinity();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(v);
        return false;
    }

    bool parse_object(Value &v) {
        v.type = Value::OBJ;
        ++p_; /* { */
        skip_ws();
        if (consume('}')) return true;
        for (;;) {
            skip_ws();
            if (p_ >= end_ || *p_ != '"') return false;
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (!consume(':')) return false;
            Value val;
            if (!parse_value(val)) return false;
            v.obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            return false;
        }
    }

    bool parse_array(Value &v) {
        v.type = Value::ARR;
        ++p_; /* [ */
        skip_ws();
        if (consume(']')) return true;
        for (;;) {
            Value val;
            if (!parse_value(val)) return false;
            v.arr.push_back(std::move(val));
            skip_ws();
            if (consume(',')) continue;
            if (consume(']')) return true;
            return false;
        }
    }

    bool parse_bool(Value &v) {
        if (std::strncmp(p_, "true", 4) == 0) {
            p_ += 4; v.type = Value::BOOL; v.boolean = true; return true;
        }
        if (std::strncmp(p_, "false", 5) == 0) {
            p_ += 5; v.type = Value::BOOL; v.boolean = false; return true;
        }
        return false;
    }

    bool parse_null(Value &v) {
        if (std::strncmp(p_, "null", 4) == 0) {
            p_ += 4; v.type = Value::NUL; return true;
        }
        return false;
    }

    bool parse_number(Value &v) {
        const char *start = p_;
        if (*p_ == '-') ++p_;
        while (p_ < end_ && (( *p_ >= '0' && *p_ <= '9'))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }
        std::string tok(start, p_ - start);
        v.type = Value::NUM;
        v.number = std::strtod(tok.c_str(), nullptr);
        return true;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t &out) {
        out = 0;
        for (int i = 0; i < 4; ++i) {
            if (p_ >= end_) return false;
            char c = *p_++;
            uint32_t d;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return false;
            out = (out << 4) | d;
        }
        return true;
    }

    bool parse_string(std::string &out) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (p_ + 2 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                                p_ += 2;
                                uint32_t lo;
                                if (!parse_hex4(lo) || lo < 0xDC00 || lo > 0xDFFF)
                                    return false;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
};

inline bool parse(const std::string &text, Value &out, std::string &err) {
    Parser parser(text.data(), text.data() + text.size());
    /* Parser needs the true begin for error offsets; reconstruct via a
     * small wrapper that passes base separately. */
    return parser.parse(out, err);
}

inline std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

} /* namespace jsonmin */

#endif
