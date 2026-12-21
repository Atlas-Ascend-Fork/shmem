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
#include <array>
#include <mutex>
#include <new>
#include <vector>

#include "host_device/shmemi_host_meta.h"
#include "dl_acl_api.h"
#include "shmemi_logger.h"

namespace {
struct ModuleSymbol {
    const void* token;
    bool requestsDynamic;
    bool needsClear = false;
    bool registrationFailed = false;
};

struct Registry {
    std::mutex mutex;
    std::vector<ModuleSymbol> symbols;
    // Bounded diagnostic history only; never query or dereference retired tokens.
    std::array<const void*, 64> retiredSymbols{};
    size_t retiredNext = 0;
    uint64_t root = 0;
    int32_t device = -1;
    bool publicationFailed = false;

    auto FindSymbol(const void* token)
    {
        return std::find_if(
            symbols.begin(), symbols.end(), [token](const auto& symbol) { return symbol.token == token; });
    }
};
Registry& State()
{
    // Outlives mixed-code DSO destructors. Registry calls never acquire the
    // SHMEM instance mutex; init/finalize acquire that mutex before this one.
    static Registry* state = new Registry;
    return *state;
}

int ResolveSymbol(const void* symbol, void*& address)
{
    int ret = shm::DlAclApi::AclrtGetSymbolAddress(symbol, &address);
    if (ret != ACL_SUCCESS || address == nullptr) {
        SHM_LOG_ERROR(
            "META_BIND_SYMBOL aclrtGetSymbolAddress failed or returned null: token=" << symbol << ", slot=" << address
                                                                                     << ", ret=" << ret);
        return ret < 0 ? ret : ACLSHMEM_INNER_ERROR;
    }
    return ACL_SUCCESS;
}

int WriteRoot(const void* symbol, void* address, uint64_t root)
{
    int ret = aclrtMemcpy(address, sizeof(root), &root, sizeof(root), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        SHM_LOG_ERROR(
            "META_BIND_SYMBOL aclrtMemcpy failed: token=" << symbol << ", slot=" << address << ", root=0x" << std::hex
                                                          << root << std::dec << ", ret=" << ret);
    } else {
        SHM_LOG_DEBUG(
            "META_BIND_SYMBOL token=" << symbol << ", slot=" << address << ", root=0x" << std::hex << root << std::dec);
    }
    return ret == ACL_SUCCESS ? ACLSHMEM_SUCCESS : ACLSHMEM_INNER_ERROR;
}

int CheckDevice(const Registry& state, int32_t* current)
{
    int ret = aclrtGetDevice(current);
    if (ret != ACL_SUCCESS) {
        SHM_LOG_ERROR("META_DEVICE_QUERY aclrtGetDevice failed: expected=" << state.device << ", ret=" << ret);
        return ACLSHMEM_INNER_ERROR;
    }
    if (*current < 0 || (state.device >= 0 && *current != state.device)) {
        SHM_LOG_ERROR("META_DEVICE_MISMATCH current=" << *current << ", expected=" << state.device);
        return ACLSHMEM_INNER_ERROR;
    }
    return ACL_SUCCESS;
}

int ClearPublishedRoots(Registry& state)
{
    int failure = ACL_SUCCESS;
    for (auto& symbol : state.symbols) {
        if (!symbol.needsClear)
            continue;
        void* address = nullptr;
        int ret = ResolveSymbol(symbol.token, address);
        if (ret == ACL_SUCCESS)
            ret = WriteRoot(symbol.token, address, 0);
        if (ret == ACL_SUCCESS) {
            symbol.needsClear = false;
        } else {
            failure = ret;
        }
    }
    state.symbols.erase(
        std::remove_if(
            state.symbols.begin(), state.symbols.end(),
            [](const auto& symbol) { return symbol.registrationFailed && !symbol.needsClear; }),
        state.symbols.end());
    state.publicationFailed = failure != ACL_SUCCESS;
    if (!state.publicationFailed) {
        state.root = 0;
        state.device = -1;
    }
    return state.publicationFailed ? ACLSHMEM_SMEM_ERROR : ACLSHMEM_SUCCESS;
}
int RegisterModule(const void* symbol, bool requestsDynamic)
{
    if (symbol == nullptr)
        return ACLSHMEM_INVALID_PARAM;
    auto& state = State();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.publicationFailed)
        return ACLSHMEM_SMEM_ERROR;
    if (state.FindSymbol(symbol) != state.symbols.end())
        return ACL_SUCCESS;
    if (std::find(state.retiredSymbols.begin(), state.retiredSymbols.end(), symbol) != state.retiredSymbols.end()) {
        SHM_LOG_WARN(
            "META_MODULE_RELOAD_SUSPECT token="
            << symbol
            << " was previously unregistered; possible compiler-managed module reload. Runtime may retain an old"
               " symbol mapping. This is not proof of a stale slot. Compare META_BIND_SYMBOL with Runtime plog;"
               " for repeated dlclose/dlopen, consider keeping the module resident or linking -Wl,-z,nodelete.");
    }
    void* address = nullptr;
    if (state.root != 0) {
        int32_t device = -1;
        int ret = CheckDevice(state, &device);
        if (ret == ACL_SUCCESS)
            ret = ResolveSymbol(symbol, address);
        if (ret != ACL_SUCCESS)
            return ret;
    }
    try {
        state.symbols.push_back({symbol, requestsDynamic, state.root != 0});
    } catch (const std::bad_alloc&) {
        return ACLSHMEM_MALLOC_FAILED;
    }
    if (state.root != 0) {
        int ret = WriteRoot(symbol, address, state.root);
        if (ret != ACL_SUCCESS) {
            // A failed copy may have changed part of this slot. Other modules still own their roots.
            if (WriteRoot(symbol, address, 0) == ACL_SUCCESS) {
                state.symbols.pop_back();
            } else {
                state.symbols.back().registrationFailed = true;
                state.publicationFailed = true;
                return ACLSHMEM_SMEM_ERROR;
            }
            return ret;
        }
    }
    return ACL_SUCCESS;
}
} // namespace

int aclshmemi_meta_register(const void* symbol) { return RegisterModule(symbol, false); }

int aclshmemi_meta_register_dynamic(const void* symbol) { return RegisterModule(symbol, true); }

int aclshmemi_meta_dynamic_requested(void)
{
    auto& state = State();
    std::lock_guard<std::mutex> lock(state.mutex);
    return std::any_of(state.symbols.begin(), state.symbols.end(), [](const auto& symbol) {
        return symbol.requestsDynamic && !symbol.registrationFailed;
    });
}

void aclshmemi_meta_unregister(const void* symbol)
{
    auto& state = State();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto found = state.FindSymbol(symbol);
    if (found == state.symbols.end())
        return;
    state.retiredSymbols[state.retiredNext] = symbol;
    state.retiredNext = (state.retiredNext + 1) % state.retiredSymbols.size();
    state.symbols.erase(found);
    // Called from DSO destructors, including process exit. Record history only:
    // the logging singleton may already have been destroyed at that point.
}

int aclshmemi_meta_publish(uint64_t root)
{
    auto& state = State();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (root == 0 && state.root == 0 && !state.publicationFailed) {
        state.device = -1;
        return ACL_SUCCESS;
    }
    int32_t device = -1;
    int ret = CheckDevice(state, &device);
    if (ret != ACL_SUCCESS)
        return ret;
    SHM_LOG_DEBUG(
        "META_PUBLISH device=" << device << ", previous_root=0x" << std::hex << state.root << ", root=0x" << root
                               << std::dec << ", symbols=" << state.symbols.size());
    if (root == 0)
        return ClearPublishedRoots(state);
    if (state.publicationFailed)
        return ACLSHMEM_SMEM_ERROR;
    if (state.root != 0)
        return ACLSHMEM_INVALID_PARAM;

    // Query every target before writing any root. An unresolvable module
    // must not leave an arena that cannot be released.
    std::vector<void*> addresses;
    try {
        addresses.resize(state.symbols.size());
    } catch (const std::bad_alloc&) {
        return ACLSHMEM_MALLOC_FAILED;
    }
    for (size_t i = 0; i < state.symbols.size(); ++i) {
        ret = ResolveSymbol(state.symbols[i].token, addresses[i]);
        if (ret != ACL_SUCCESS)
            return ret;
    }

    state.device = device;
    for (size_t i = 0; i < state.symbols.size(); ++i) {
        auto& symbol = state.symbols[i];
        // A failed copy may have written part of the root.
        symbol.needsClear = true;
        ret = WriteRoot(symbol.token, addresses[i], root);
        if (ret != ACL_SUCCESS) {
            const int rollback = ClearPublishedRoots(state);
            if (rollback != ACL_SUCCESS) {
                SHM_LOG_ERROR("META_PUBLISH rollback pending: write status=" << ret << ", cleanup status=" << rollback);
                return rollback;
            }
            return ret;
        }
    }
    state.root = root;
    return ACL_SUCCESS;
}
