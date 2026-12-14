/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SHMEMI_BENCHMARK_HOST_RESULT_OUTPUT_H
#define SHMEMI_BENCHMARK_HOST_RESULT_OUTPUT_H

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include "measurement.h"

namespace shmem_benchmark::output {

// Build JSON from typed values. Callers cannot insert unescaped strings or raw JSON.
class Json {
public:
    using Object = std::map<std::string, Json>;
    using Array = std::vector<Json>;
    Json(std::nullptr_t = nullptr) : encoded("null") {}
    Json(bool value) : encoded(value ? "true" : "false") {}
    template <class T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
    Json(T value) : encoded(std::to_string(value))
    {}
    Json(double value) : encoded(encode_double(value)) {}
    Json(const char* value) : encoded(value ? Json(std::string(value)).encoded : "null") {}
    Json(const std::string& value) : encoded("\"")
    {
        constexpr char hex[] = "0123456789abcdef";
        size_t i = 0;
        while (i < value.size()) {
            const auto c = static_cast<unsigned char>(value[i]);
            if (c >= 0x80) {
                // Keep Unicode text in UTF-8, rejecting overlong sequences, surrogates and truncated input.
                const size_t width = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
                if (c < 0xc2 || c > 0xf4 || width > value.size() - i) {
                    throw std::invalid_argument("invalid UTF-8");
                }
                uint32_t code = c & (0x7fU >> width);
                for (size_t j = 1; j < width; ++j) {
                    const auto tail = static_cast<unsigned char>(value[i + j]);
                    if ((tail & 0xc0U) != 0x80U) {
                        throw std::invalid_argument("invalid UTF-8");
                    }
                    code = (code << 6) | (tail & 0x3fU);
                }
                if ((width == 3 && code < 0x800) || (width == 4 && code < 0x10000) ||
                    (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff)
                    throw std::invalid_argument("invalid UTF-8");
                encoded.append(value, i, width);
                i += width;
                continue;
            }
            if (c == '"' || c == '\\') {
                encoded += '\\';
            }
            if (c < 0x20) {
                encoded += "\\u00";
                encoded += hex[c >> 4];
                encoded += hex[c & 15];
            } else {
                encoded += static_cast<char>(c);
            }
            ++i;
        }
        encoded += '"';
    }
    Json(const Object& fields) : encoded("{")
    {
        for (const auto& field : fields) {
            if (encoded.size() > 1) {
                encoded += ',';
            }
            encoded += Json(field.first).encoded + ':' + field.second.encoded;
        }
        encoded += '}';
    }
    Json(const Array& values) : encoded("[")
    {
        for (const auto& value : values) {
            if (encoded.size() > 1) {
                encoded += ',';
            }
            encoded += value.encoded;
        }
        encoded += ']';
    }
    const std::string& str() const { return encoded; }

private:
    static std::string encode_double(double value)
    {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("nonfinite benchmark observation");
        }
        std::ostringstream stream;
        stream.imbue(std::locale::classic());
        stream << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
        return stream.str();
    }

    std::string encoded;
};

struct result_t {
    std::string worker;
    int rank;
    int world_size;
    std::string engine;
    std::string operation;
    std::string dtype;
    Json size_bytes;
    Json::Object execution{};
    Json::Object validation{};
    Json timing{};
    Json counts{};
    Json::Object details{};
};

inline Json::Object validation(const char* status, Json messages, Json bytes)
{
    return {{"status", status}, {"checked_messages", messages}, {"checked_bytes", bytes}, {"failures", 0}};
}

inline Json::Object timing(
    const char* scope, const char* sample_scope, const char* soc, uint64_t cycles, const Json::Array& directions = {})
{
    return {
        {"scope", scope},
        {"sample_scope", sample_scope},
        {"source", "AscendC::GetSystemCycle"},
        {"frequency_hz", measurement::cycle_frequency_hz(soc)},
        {"frequency_source", "native_soc_cycles_per_microsecond"},
        {"total_cycles", cycles},
        {"directions", directions}};
}

inline void emit_result(const result_t& r, const char* phase, Json epoch)
{
    const Json row = Json::Object{
        {"version", 1},
        {"phase", phase},
        {"worker", r.worker},
        {"rank", r.rank},
        {"world_size", r.world_size},
        {"engine", r.engine},
        {"operation", r.operation},
        {"dtype", r.dtype},
        {"size_bytes", r.size_bytes},
        {"execution", r.execution},
        {"epoch", epoch},
        {"status", "pass"},
        {"validation", r.validation},
        {"timing", r.timing},
        {"counts", r.counts},
        {"details", r.details}};
    std::cout << "BENCH_RESULT " + row.str() + '\n' << std::flush;
}

inline void emit_correctness(const result_t& r, uint32_t epoch) { emit_result(r, "correctness", epoch); }
inline void emit_measurement(const result_t& r) { emit_result(r, "measurement", nullptr); }

inline void emit_failure(const char* phase, const char* worker, int rank, const char* kind, const Json::Object& details)
{
    const Json row = Json::Object{{"version", 1}, {"phase", phase}, {"worker", worker},
                                  {"rank", rank}, {"kind", kind},   {"details", details}};
    std::cerr << "BENCH_FAILURE " + row.str() + '\n' << std::flush;
}

} // namespace shmem_benchmark::output
#endif
