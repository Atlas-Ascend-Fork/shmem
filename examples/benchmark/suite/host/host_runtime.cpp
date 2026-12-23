/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string_view>
#include "common/options.h"
#ifdef BENCHMARK_CASE_ALLTOALL
#include "case/alltoall/alltoall_host.h"
#endif
#ifdef BENCHMARK_CASE_ATOMIC
#include "case/atomic/atomic_host.h"
#endif
#ifdef BENCHMARK_CASE_BROADCAST
#include "case/broadcast/broadcast_host.h"
#endif
#ifdef BENCHMARK_CASE_INCAST
#include "case/incast/incast_host.h"
#endif
#ifdef BENCHMARK_CASE_P2P
#include "case/p2p/p2p_host.h"
#endif

int main(int argc, char** argv)
{
    using namespace shmem_benchmark;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "SHMEM Benchmark worker for " BENCHMARK_CASE_NAME ".\n"
                     "Use --native-features to inspect this build.\n";
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--native-features") {
        std::cout << "case=" BENCHMARK_CASE_NAME " backend=" BENCHMARK_ENGINE_NAME;
#ifdef ACLSHMEM_SOC_950
        std::cout << " soc=Ascend950";
#else
        std::cout << " soc=Ascend910B";
#endif
#ifdef BENCHMARK_HAS_RDMA
        std::cout << " rdma_backend=" << compiled_rdma_backend();
#endif
#ifdef BENCHMARK_CASE_P2P
        constexpr auto backend = aclshmem_benchmark_backend_t::BENCHMARK_BACKEND;
        if (std::string_view(rma_api_variant(backend)) == "qp") {
            std::cout << " p2p_execution_contract=qp-map-v3 compiled_channel=gm,multi_qp";
        }
#endif
#if defined(ACLSHMEM_RELAY_SUPPORT)
        std::cout << " feature=relay";
#endif
        std::cout << '\n';
        return 0;
    }
#ifdef BENCHMARK_CASE_ATOMIC
    if (argc == 4 && std::string_view(argv[1]) == "--case" && std::string_view(argv[2]) == "atomic" &&
        std::string_view(argv[3]) == "--list-configs") {
        list_atomic_configs();
        return 0;
    }
#endif
    try {
        Arguments args(argc, argv);
        const std::string_view worker = args.take("case");
        if (worker != BENCHMARK_CASE_NAME) {
            throw std::invalid_argument("--case must be " BENCHMARK_CASE_NAME);
        }
        CommonOptions common{
            args.integer<int>("pe-id"), args.integer<int>("pes"), args.take("ipport"), args.integer<int>("fnpu"), {}};
        if (!decode_backend(args.take("backend"), common.backend)) {
            throw std::invalid_argument("unknown --backend");
        }
        if (common.backend != aclshmem_benchmark_backend_t::BENCHMARK_BACKEND) {
            throw std::invalid_argument("requested backend differs from the compiled pair");
        }
        if (args.has("vector-capacity")) {
            common.should_check_vector_capacity = args.choice("vector-capacity", "runtime", "observed");
        }
#if defined(BENCHMARK_CASE_ALLTOALL)
        return run_alltoall(common, args);
#elif defined(BENCHMARK_CASE_ATOMIC)
        return run_atomic(common, args);
#elif defined(BENCHMARK_CASE_BROADCAST)
        return run_broadcast(common, args);
#elif defined(BENCHMARK_CASE_INCAST)
        return run_incast(common, args);
#elif defined(BENCHMARK_CASE_P2P)
        return run_p2p(common, args);
#endif
    } catch (const std::invalid_argument& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
