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
#include "case/p2p/p2p_host.h"

int main(int argc, char** argv)
{
    using namespace shmem_benchmark;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "SHMEM P2P worker. See the Benchmark README for the native smoke test.\n"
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
        constexpr auto backend = aclshmem_benchmark_backend_t::BENCHMARK_BACKEND;
        if (std::string_view(rma_api_variant(backend)) == "qp") {
            std::cout << " p2p_execution_contract=qp-map-v3 compiled_channel=gm,multi_qp";
        }
#if defined(ACLSHMEM_RELAY_SUPPORT)
        std::cout << " feature=relay";
#endif
        std::cout << '\n';
        return 0;
    }
    try {
        Arguments args(argc, argv);
        const std::string_view worker = args.take("case");
        if (worker != "p2p") {
            throw std::invalid_argument("--case must be p2p");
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
        return run_p2p(common, args);
    } catch (const std::invalid_argument& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
