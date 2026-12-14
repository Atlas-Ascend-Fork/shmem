/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SHMEMI_BENCHMARK_HOST_OPTIONS_H
#define SHMEMI_BENCHMARK_HOST_OPTIONS_H

#include <charconv>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include "../../device/benchmark_types.h"

namespace shmem_benchmark {

template <typename T>
bool parse_integer(const char* text, T& result)
{
    if (text == nullptr) {
        return false;
    }
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

// Each worker consumes its exact fields before opening ACL or SHMEM.
class Arguments {
public:
    Arguments(int argc, char** argv)
    {
        for (int i = 1; i < argc; i += 2) {
            const std::string_view key(argv[i]);
            if (key.size() <= 2 || key.substr(0, 2) != "--" || key.find('=') != key.npos) {
                throw std::invalid_argument("expected --key value, got " + std::string(key));
            }
            if (i + 1 == argc || !*argv[i + 1] || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
                throw std::invalid_argument("missing value for " + std::string(key));
            }
            if (!fields.emplace(key.substr(2), argv[i + 1]).second) {
                throw std::invalid_argument("duplicate " + std::string(key));
            }
        }
    }

    bool has(const char* key) const { return fields.count(key) != 0; }

    const char* take(const char* key)
    {
        const auto it = fields.find(key);
        if (it == fields.end()) {
            throw std::invalid_argument(std::string("missing --") + key);
        }
        const char* value = it->second;
        fields.erase(it);
        return value;
    }

    template <typename T>
    T integer(const char* key)
    {
        T result;
        const char* value = take(key);
        if (!parse_integer(value, result)) {
            throw std::invalid_argument(
                std::string("--") + key + "=" + value + " requires an integer in [" +
                std::to_string(std::numeric_limits<T>::min()) + ", " + std::to_string(std::numeric_limits<T>::max()) +
                "]");
        }
        return result;
    }

    bool choice(const char* key, const char* yes, const char* no)
    {
        const std::string_view value(take(key));
        if (value == yes) {
            return true;
        }
        if (value == no) {
            return false;
        }
        throw std::invalid_argument(
            std::string("--") + key + "=" + std::string(value) + " requires " + yes + " or " + no);
    }

    void finish() const
    {
        if (!fields.empty()) {
            throw std::invalid_argument("unexpected --" + std::string(fields.begin()->first));
        }
    }

private:
    std::map<std::string_view, const char*> fields;
};

struct CommonOptions {
    int pe_id;
    int n_pes;
    const char* ip_port;
    int device_id;
    aclshmem_benchmark_backend_t backend;
    bool should_check_vector_capacity = true;
};

inline const char* backend_name(aclshmem_benchmark_backend_t backend)
{
    switch (backend) {
        case aclshmem_benchmark_backend_t::MTE:
            return "mte";
        case aclshmem_benchmark_backend_t::SDMA:
            return "sdma";
        case aclshmem_benchmark_backend_t::UDMA:
            return "udma";
        case aclshmem_benchmark_backend_t::RDMA:
            return "rdma";
        default:
            return "unknown";
    }
}

inline const char* compiled_rdma_backend()
{
#ifdef BENCHMARK_HAS_RDMA
    return BENCHMARK_RDMA_NAME;
#else
    return "not_applicable";
#endif
}

inline const char* rma_api_variant(aclshmem_benchmark_backend_t backend)
{
    using B = aclshmem_benchmark_backend_t;
    if (backend == B::SDMA) {
        return "qp";
    }
#ifndef ACLSHMEM_RELAY_SUPPORT
    if (backend == B::UDMA) {
        return "qp";
    }
#endif
#ifdef BENCHMARK_HAS_RDMA
    if (backend == B::RDMA && BENCHMARK_RDMA_EXPLICIT_QP != 0) {
        return "qp";
    }
#endif
    return "default";
}

inline bool decode_backend(const char* name, aclshmem_benchmark_backend_t& backend)
{
    using B = aclshmem_benchmark_backend_t;
    constexpr B backends[] = {B::MTE, B::SDMA, B::UDMA, B::RDMA};
    for (auto value : backends) {
        if (std::strcmp(name, backend_name(value)) == 0) {
            backend = value;
            return true;
        }
    }
    return false;
}

inline bool decode_dtype(
    const char* name, aclshmem_benchmark_dtype_t& dtype, size_t& element_size_bytes, const char*& dtype_name)
{
    using D = aclshmem_benchmark_dtype_t;
    struct dtype_entry_t {
        const char* name;
        D dtype;
        size_t element_size_bytes;
    };
    static constexpr dtype_entry_t dtype_entries[] = {
        {"float", D::FLOAT, sizeof(float)},
        {"int8", D::INT8, 1},
        {"uint8", D::UINT8, 1},
        {"int16", D::INT16, 2},
        {"uint16", D::UINT16, 2},
        {"int32", D::INT32, 4},
        {"uint32", D::UINT32, 4},
        {"int64", D::INT64, 8},
        {"uint64", D::UINT64, 8}};
    for (const auto& type : dtype_entries) {
        if (std::strcmp(name, type.name) == 0) {
            dtype_name = type.name;
            dtype = type.dtype;
            element_size_bytes = type.element_size_bytes;
            return true;
        }
    }
    return false;
}

} // namespace shmem_benchmark
#endif
