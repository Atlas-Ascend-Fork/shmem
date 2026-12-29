/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <vector>
#include <string>
#include <iomanip>
#include <getopt.h>
#include <iomanip>
#include "utils.h"
#include "perftest_common_types.h"
#include "mte_perftest_common.h"

int g_npus = 8;
const char* ipport;
static const char* fuc_data_type;
static const char* fuc_test_type;
int f_pe = 0;
int f_npu = 0;
aclshmemx_uniqueid_t default_flag_uid;

static aclshmem_prof_pe_t* out_profs;
extern "C" void launch_mte_perf_kernel(
    uint32_t block_dim, void* stream, uint64_t fftsAddr, uint8_t* dst_gva, uint8_t* src_gva, int elements,
    int32_t frame_id, int test_mode, int data_type, int ub_size_kb, int64_t prof_pe_val, int loop_count);

extern "C" void launch_local_stage(void* stream, uint8_t* host, uint8_t* hbm, uint32_t bytes, bool put);

static void check_transfer(bool ok, const char* operation)
{
    if (!ok) {
        std::cerr << "[MTE] " << operation << " failed" << std::endl;
        std::_Exit(EXIT_FAILURE);
    }
}

static bool checked_multiply(uint64_t lhs, uint64_t rhs, uint64_t limit, uint64_t& result)
{
    if (lhs != 0 && rhs > limit / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

enum class TransferDirection { D2D, H2H, D2H, H2D };

static perftest::mte_mode_t get_mte_mode(const char* test_type_str)
{
    if (strcmp(test_type_str, "put") == 0)
        return perftest::TEST_MODE_MTE_PUT;
    else if (strcmp(test_type_str, "bi_put") == 0)
        return perftest::TEST_MODE_BI_PUT;
    else if (strcmp(test_type_str, "get") == 0)
        return perftest::TEST_MODE_MTE_GET;
    else if (strcmp(test_type_str, "bi_get") == 0)
        return perftest::TEST_MODE_BI_GET;
    return perftest::TEST_MODE_MTE_PUT;
}

template <typename T>
static bool verify_payload(
    const std::vector<T>& data, T expected, int pe_id, int block_size, size_t datasize, size_t per_core_stride)
{
    const size_t elements = datasize / sizeof(T);
    const size_t stride = per_core_stride / sizeof(T);
    if (elements == 0) {
        std::cerr << "[Verification] FAILED: PE=" << pe_id << ", bytes per block=" << datasize
                  << " cannot hold one element of size " << sizeof(T) << std::endl;
        return false;
    }
    // Small messages occupy padded slots. Only the payload is transferred.
    for (int block = 0; block < block_size; ++block) {
        const size_t offset = block * stride;
        for (size_t i = 0; i < elements; ++i) {
            const T actual = data[offset + i];
            if (actual != expected) {
                std::cerr << "[Verification] FAILED: PE=" << pe_id << ", blocks=" << block_size
                          << ", bytes per block=" << datasize << ", block=" << block << ", index=" << i
                          << ", actual=" << +actual << ", expected=" << +expected << std::endl;
                return false;
            }
        }
    }
    return true;
}

template <typename T>
int test_shmem_mte_perf_test_impl(
    int pe_id, int n_pes, uint64_t local_mem_size, const std::vector<int>& block_sizes, int min_exponent,
    int max_exponent, int loop_count, perftest::mte_mode_t test_mode, perftest::perf_data_type_t data_type_enum,
    int prof_pe, int ub_size_kb, TransferDirection direction, std::vector<std::vector<std::string>>& csv_data)
{
    int32_t device_id = (pe_id % g_npus + f_npu);
    int status = 0;
    int result = 0;
    aclrtStream stream = nullptr;

    const bool put = test_mode == perftest::TEST_MODE_MTE_PUT || test_mode == perftest::TEST_MODE_BI_PUT;
    const auto src_type =
        (direction == TransferDirection::D2D || direction == TransferDirection::D2H) ? DEVICE_SIDE : HOST_SIDE;
    const auto dst_type =
        (direction == TransferDirection::D2D || direction == TransferDirection::H2D) ? DEVICE_SIDE : HOST_SIDE;
    const bool cross_memory = src_type != dst_type;
    check_transfer(aclInit(nullptr) == ACL_SUCCESS, "aclInit");
    check_transfer(aclrtSetDevice(device_id) == ACL_SUCCESS, "aclrtSetDevice");
    check_transfer(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream");

    aclshmemx_init_attr_t attributes;
    test_set_attr(pe_id, n_pes, local_mem_size, ipport, default_flag_uid, &attributes);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    check_transfer(status == ACLSHMEM_SUCCESS, "aclshmemx_init_attr");
    if (cross_memory) {
        uint32_t access = ACLSHMEM_MEM_ACCESS_NONE;
        check_transfer(
            aclshmemx_get_host_heap_access(&access) == ACLSHMEM_SUCCESS && (access & ACLSHMEM_MEM_ACCESS_DEVICE) != 0,
            "HOST_SIDE device access");
        std::cout << "[MTE] " << (direction == TransferDirection::D2H ? "D2H" : "H2D")
                  << ", HOST_SIDE access=" << access << std::endl;
    }
    uint64_t fftsAddr = util_get_ffts_config();

    int frame_id = 0;
    for (int block_size : block_sizes) {
        for (int exponent = min_exponent; exponent <= max_exponent; exponent++) {
            uint64_t datasize = 1ULL << exponent;
            std::cout << "pe: " << pe_id << " block_size: " << block_size << " size: " << datasize
                      << " frame_id: " << frame_id << std::endl;

            // Small msg uses 512B per-core stride in kernel; alloc must cover it.
            uint64_t per_core_stride = (datasize < 512) ? 512 : datasize;
            uint64_t alloc_size_u64 = 0;
            uint64_t logical_size = 0;
            if (!checked_multiply(
                    per_core_stride, static_cast<uint64_t>(block_size),
                    static_cast<uint64_t>(std::numeric_limits<size_t>::max()), alloc_size_u64) ||
                !checked_multiply(
                    datasize, static_cast<uint64_t>(block_size), std::numeric_limits<uint64_t>::max(), logical_size)) {
                std::cerr << "Error: buffer size overflow, datasize=" << datasize << " block_size=" << block_size
                          << std::endl;
                result = 1;
                goto cleanup;
            }

            size_t alloc_size = static_cast<size_t>(alloc_size_u64);
            if (logical_size / sizeof(T) > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                std::cerr << "Error: elements exceed int range for kernel launch, datasize=" << datasize
                          << " block_size=" << block_size << std::endl;
                result = 1;
                goto cleanup;
            }

            auto* dst_ptr = static_cast<uint8_t*>(aclshmemx_malloc(alloc_size, dst_type));
            auto* src_ptr = static_cast<uint8_t*>(aclshmemx_malloc(alloc_size, src_type));
            if (dst_ptr == nullptr || src_ptr == nullptr) {
                std::cerr << "Error: failed to allocate ACLSHMEM buffers, alloc_size=" << alloc_size << std::endl;
                result = 1;
                goto cleanup;
            }

            int trans_size = static_cast<int>(logical_size / sizeof(T));
            size_t alloc_elems = alloc_size / sizeof(T);

            std::vector<T> src_input(alloc_elems, static_cast<T>(pe_id + 10));
            std::vector<T> dst_input(alloc_elems, static_cast<T>(pe_id + 100));

            auto stage = [&](uint8_t* host, uint8_t* hbm, bool to_host) {
                launch_local_stage(stream, host, hbm, static_cast<uint32_t>(alloc_size), to_host);
                check_transfer(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "local MTE staging");
            };
            if (cross_memory) {
                // Initialize Host DRAM through HBM before loading HBM's own test data.
                auto load_hbm = [&](uint8_t* hbm, const std::vector<T>& input) {
                    check_transfer(
                        aclrtMemcpy(hbm, alloc_size, input.data(), alloc_size, ACL_MEMCPY_HOST_TO_DEVICE) ==
                            ACL_SUCCESS,
                        "initialize HBM");
                };
                if (direction == TransferDirection::D2H) {
                    load_hbm(src_ptr, dst_input);
                    stage(dst_ptr, src_ptr, true);
                    load_hbm(src_ptr, src_input);
                } else {
                    load_hbm(dst_ptr, src_input);
                    stage(src_ptr, dst_ptr, true);
                    load_hbm(dst_ptr, dst_input);
                }
            } else {
                status = aclrtMemcpy(src_ptr, alloc_size, src_input.data(), alloc_size, ACL_MEMCPY_HOST_TO_DEVICE);
                check_transfer(status == ACL_SUCCESS, "initialize source");
                status = aclrtMemcpy(dst_ptr, alloc_size, dst_input.data(), alloc_size, ACL_MEMCPY_HOST_TO_DEVICE);
                check_transfer(status == ACL_SUCCESS, "initialize destination");
            }

            // PUT writes the remote destination. GET reads the remote source.
            auto* remote = put ? dst_ptr : src_ptr;
            auto* local = put ? src_ptr : dst_ptr;
            launch_mte_perf_kernel(
                block_size, stream, fftsAddr, remote, local, trans_size, frame_id, static_cast<int>(test_mode),
                static_cast<int>(data_type_enum), ub_size_kb, prof_pe, loop_count);
            status = aclrtSynchronizeStream(stream);
            check_transfer(status == ACL_SUCCESS, "timed kernel");

            std::vector<T> dst_host(alloc_elems);
            auto* readback = dst_ptr;
            if (direction == TransferDirection::D2H) {
                auto* readback_scratch = src_ptr;
                check_transfer(aclrtMemset(readback_scratch, alloc_size, 0, alloc_size) == ACL_SUCCESS, "clear HBM");
                stage(dst_ptr, readback_scratch, false);
                readback = readback_scratch;
            }
            status = aclrtMemcpy(dst_host.data(), alloc_size, readback, alloc_size, ACL_MEMCPY_DEVICE_TO_HOST);
            check_transfer(status == ACL_SUCCESS, "read back destination");

            // PUT receives from the previous PE. GET reads from the next PE.
            const int prev_pe = pe_id == 0 ? n_pes - 1 : pe_id - 1;
            const int next_pe = (pe_id + 1) % n_pes;
            const int source_pe = put ? prev_pe : next_pe;
            const bool bidirectional =
                test_mode == perftest::TEST_MODE_BI_PUT || test_mode == perftest::TEST_MODE_BI_GET;
            const int initiator_pe = put ? source_pe : pe_id;
            const bool active = bidirectional || initiator_pe == prof_pe;
            const T expected = static_cast<T>(active ? source_pe + 10 : pe_id + 100);
            if (!verify_payload(dst_host, expected, pe_id, block_size, datasize, per_core_stride)) {
                // Keep all PEs in the same collective sequence until cleanup.
                result = 1;
            } else {
                std::cout << "[Verification] SUCCESS: Data transferred correctly!" << std::endl;
            }

            aclshmemx_get_prof(&out_profs, false);
            collect_prof_data_to_csv_v2(
                out_profs, frame_id, datasize, block_size, g_npus, ub_size_kb, loop_count, true, csv_data);

            aclshmemx_free(dst_ptr, dst_type);
            aclshmemx_free(src_ptr, src_type);
            status = aclrtSynchronizeStream(stream);

            frame_id++;
            if (frame_id >= ACLSHMEM_CYCLE_PROF_FRAME_CNT) {
                std::cerr << "警告: frame_id 超过最大值 " << ACLSHMEM_CYCLE_PROF_FRAME_CNT << ", 停止测试" << std::endl;
                break;
            }
        }
        if (frame_id >= ACLSHMEM_CYCLE_PROF_FRAME_CNT) {
            break;
        }
    }
cleanup:
    aclshmemx_get_prof(nullptr, true);

    status = aclshmem_finalize();
    status = aclrtDestroyStream(stream);
    status = aclrtResetDevice(device_id);
    status = aclFinalize();

    return result;
}

int main(int argc, char* argv[])
{
    int status = 0;
    int n_pes = 2;
    int pe_id = 0;
    ipport = "tcp://127.0.0.1:8764";
    g_npus = 2;
    f_pe = 0;
    f_npu = 4;
    const char* test_type = "put";
    fuc_data_type = "float";
    const char* direction_name = "d2d";
    int min_block_size = 32;
    int max_block_size = 32;
    int min_exponent = 3;
    int max_exponent = 17;
    int loop_count = 1000;
    int ub_size_kb = 16;
    std::vector<int> block_sizes;

    static struct option long_options[] = {
        {"pes", required_argument, 0, 0},
        {"pe-id", required_argument, 0, 0},
        {"ipport", required_argument, 0, 0},
        {"gnpus", required_argument, 0, 0},
        {"fpe", required_argument, 0, 0},
        {"fnpu", required_argument, 0, 0},
        {"test-type", required_argument, 0, 't'},
        {"datatype", required_argument, 0, 'd'},
        {"block-size", required_argument, 0, 'b'},
        {"block-range", required_argument, 0, 0},
        {"block-list", required_argument, 0, 0},
        {"exponent", required_argument, 0, 'e'},
        {"exponent-range", required_argument, 0, 0},
        {"loop-count", required_argument, 0, 0},
        {"ub-size", required_argument, 0, 0},
        {"direction", required_argument, 0, 0},
        {0, 0, 0, 0}};

    int opt;
    int option_index = 0;
    while ((opt = getopt_long(argc, argv, "t:d:b:e:", long_options, &option_index)) != -1) {
        switch (opt) {
            case 't':
                test_type = optarg;
                break;
            case 'd':
                fuc_data_type = optarg;
                break;
            case 'b':
                min_block_size = max_block_size = std::atoi(optarg);
                break;
            case 'e':
                min_exponent = max_exponent = std::atoi(optarg);
                break;
            case 0:
                if (strcmp(long_options[option_index].name, "pes") == 0) {
                    n_pes = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "pe-id") == 0) {
                    pe_id = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "ipport") == 0) {
                    ipport = optarg;
                } else if (strcmp(long_options[option_index].name, "gnpus") == 0) {
                    g_npus = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "fpe") == 0) {
                    f_pe = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "fnpu") == 0) {
                    f_npu = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "block-range") == 0) {
                    min_block_size = std::atoi(optarg);
                    if (optind < argc) {
                        max_block_size = std::atoi(argv[optind]);
                        optind++;
                    }
                } else if (strcmp(long_options[option_index].name, "block-list") == 0) {
                    block_sizes = parse_block_list(optarg);
                    if (block_sizes.empty()) {
                        std::cerr << "错误: --block-list 格式无效，示例: --block-list 2,4,6,8" << std::endl;
                        return 1;
                    }
                } else if (strcmp(long_options[option_index].name, "exponent-range") == 0) {
                    min_exponent = std::atoi(optarg);
                    if (optind < argc) {
                        max_exponent = std::atoi(argv[optind]);
                        optind++;
                    }
                } else if (strcmp(long_options[option_index].name, "loop-count") == 0) {
                    loop_count = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "ub-size") == 0) {
                    ub_size_kb = std::atoi(optarg);
                } else if (strcmp(long_options[option_index].name, "direction") == 0) {
                    direction_name = optarg;
                }
                break;
            default:
                std::cerr << "错误: 未知参数" << std::endl;
                std::cerr << "使用方法: " << argv[0]
                          << " --pes <n_pes> --pe-id <pe_id> --ipport <ip:port> --gnpus <gnpu_num> --fpe <first_pe> "
                             "--fnpu <first_npu> [-t <put|bi_put|get|bi_get>] [-d "
                             "<float|int8|int16|int32|int64|uint8|uint16|uint32|uint64|char>] [-b <block_size>] [-e "
                             "<exponent>] [--block-range <min> <max>] [--block-list <b1,b2,...>] [--exponent-range "
                             "<min> <max>] [--loop-count <count>] [--ub-size <size>]"
                             " [--direction <d2d|h2h|d2h|h2d>]"
                          << std::endl;
                return 1;
        }
    }

    if (block_sizes.empty()) {
        if (min_block_size <= 0 || max_block_size < min_block_size) {
            std::cerr << "错误: block-range 无效，min 必须 > 0 且 max >= min" << std::endl;
            return 1;
        }
        for (int block_size = min_block_size; block_size <= max_block_size; block_size++) {
            block_sizes.push_back(block_size);
        }
    }

    TransferDirection direction;
    if (strcmp(direction_name, "d2d") == 0) {
        direction = TransferDirection::D2D;
    } else if (strcmp(direction_name, "h2h") == 0) {
        direction = TransferDirection::H2H;
    } else if (strcmp(direction_name, "d2h") == 0) {
        direction = TransferDirection::D2H;
    } else if (strcmp(direction_name, "h2d") == 0) {
        direction = TransferDirection::H2D;
    } else {
        std::cerr << "--direction requires d2d, h2h, d2h or h2d" << std::endl;
        return 1;
    }

    if (min_exponent < 0 || min_exponent > max_exponent || max_exponent >= std::numeric_limits<uint64_t>::digits) {
        std::cerr << "Error: exponent range must satisfy 0 <= min <= max < " << std::numeric_limits<uint64_t>::digits
                  << std::endl;
        return 1;
    }

    std::cout << "[SUCCESS] demo run start in pe " << pe_id << ", test type: " << test_type
              << ", data type: " << fuc_data_type << std::endl;
    std::cout << "n_pes: " << n_pes << ", pe_id: " << pe_id << ", g_npus: " << g_npus << std::endl;
    print_block_sizes(block_sizes);
    std::cout << "幂数范围: " << min_exponent << "-" << max_exponent << std::endl;
    std::cout << "循环次数: " << loop_count << std::endl;
    std::cout << "UB size (KB): " << ub_size_kb << std::endl;
    std::cout << "Direction: " << direction_name << std::endl;

    fuc_test_type = test_type;
    perftest::mte_mode_t test_mode = get_mte_mode(test_type);
    perftest::perf_data_type_t data_type_enum = get_data_type(fuc_data_type);

    uint64_t max_datasize = (1ULL << max_exponent);
    int max_block_size_cfg = block_sizes.empty() ? 0 : *std::max_element(block_sizes.begin(), block_sizes.end());
    uint64_t max_per_core = (max_datasize < 512) ? 512 : max_datasize;
    // kernel elements 为 int；按最小 dtype(1B) 约束单 buffer 逻辑长度
    uint64_t max_single_buffer_size = 0;
    if (!checked_multiply(
            max_per_core, static_cast<uint64_t>(max_block_size_cfg),
            static_cast<uint64_t>(std::numeric_limits<int>::max()), max_single_buffer_size)) {
        std::cerr << "Error: max(datasize,512)*block_size exceeds int range for kernel elements" << std::endl;
        std::cerr << "Please adjust block-list/block-range or exponent-range parameters" << std::endl;
        return 1;
    }
    uint64_t max_required_size = 0;
    if (!checked_multiply(max_single_buffer_size, 2, std::numeric_limits<uint64_t>::max(), max_required_size)) {
        std::cerr << "Error: required symmetric memory size overflow" << std::endl;
        return 1;
    }
    uint64_t local_mem_size = 1024UL * 1024UL * 1024;
    const uint64_t ONE_GB = 1024UL * 1024UL * 1024;
    const uint64_t MAX_GB = 40;

    if (max_required_size > local_mem_size) {
        uint64_t gb_needed = (max_required_size + ONE_GB - 1) / ONE_GB;
        if (gb_needed > MAX_GB) {
            std::cerr << "Error: Required memory exceeds 40GB! Max need " << gb_needed << " GB" << std::endl;
            std::cerr << "Please adjust block-list/block-range or exponent-range parameters" << std::endl;
            return 1;
        }
        local_mem_size = gb_needed * ONE_GB;
        std::cout << "INFO: Auto-adjust local_mem_size to " << gb_needed << " GB" << std::endl;
    }

    const char* prof_pe_env = std::getenv("SHMEM_CYCLE_PROF_PE");
    int prof_pe = 0;
    if (prof_pe_env != nullptr) {
        prof_pe = std::atoi(prof_pe_env);
    }

    if (g_npus <= 0 || prof_pe < 0 || prof_pe >= n_pes || loop_count <= 0 || ub_size_kb <= 0) {
        std::cerr << "--gnpus, --loop-count and --ub-size must be positive, "
                  << "and SHMEM_CYCLE_PROF_PE must be in [0, n_pes)." << std::endl;
        return 1;
    }
    std::vector<std::vector<std::string>> csv_data = {
        {"DataSize/B", "Npus", "Blocks", "UBsize/KB", "Bandwidth/GB/s (1000)", "Bandwidth/GiB/s (1024)",
         "CoreMaxTime/us", "SingleCoreTime/us"},
    };

#define TEST_IMPL_OP(type)                                                                                            \
    status = test_shmem_mte_perf_test_impl<type>(                                                                     \
        pe_id, n_pes, local_mem_size, block_sizes, min_exponent, max_exponent, loop_count, test_mode, data_type_enum, \
        prof_pe, ub_size_kb, direction, csv_data)

    DISPATCH_BY_TYPE(fuc_data_type, TEST_IMPL_OP);

#undef TEST_IMPL_OP

    if (status != 0)
        return status;
    if (pe_id == prof_pe) {
        const std::string prefix = std::string("output/") + direction_name + "_";
        std::string csv_filename = prefix + std::string(fuc_test_type) + "_" + std::string(fuc_data_type) + "_" +
                                   int_to_string(prof_pe) + ".csv";
        write_csv(csv_filename, csv_data);
    }

    std::cout << "[SUCCESS] demo run success in pe " << pe_id << std::endl;

    return 0;
}
