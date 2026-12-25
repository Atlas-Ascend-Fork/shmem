#!/usr/bin/env python
# coding=utf-8
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ast
import builtins
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_SRC = REPO_ROOT / "src" / "python"


class LazyTorchImportTest(unittest.TestCase):
    def setUp(self):
        self._saved_modules = {
            name: mod
            for name, mod in sys.modules.items()
            if name == "shmem" or name.startswith("shmem.") or name in ("torch", "torch_npu")
        }
        self._saved_sys_path = list(sys.path)
        for name in list(self._saved_modules):
            sys.modules.pop(name, None)
        if str(PYTHON_SRC) not in sys.path:
            sys.path.append(str(PYTHON_SRC))

    def tearDown(self):
        for name in list(sys.modules):
            if name == "shmem" or name.startswith("shmem.") or name in ("torch", "torch_npu"):
                sys.modules.pop(name, None)
        sys.modules.update(self._saved_modules)
        sys.path[:] = self._saved_sys_path

    def _block_imports(self, *blocked_names):
        real_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            top_level = name.split(".", 1)[0]
            if top_level in blocked_names:
                raise ModuleNotFoundError(f"No module named '{name}'", name=name)
            return real_import(name, globals, locals, fromlist, level)

        return mock.patch("builtins.__import__", side_effect=guarded_import)

    def test_setup_py_has_no_torch_npu_install_requires(self):
        tree = ast.parse((REPO_ROOT / "setup.py").read_text(encoding="utf-8"))
        setup_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setup"
        ]
        self.assertEqual(len(setup_calls), 1)
        keywords = {kw.arg: kw.value for kw in setup_calls[0].keywords}
        if "install_requires" in keywords:
            reqs = ast.literal_eval(keywords["install_requires"])
            self.assertFalse(
                any("torch-npu" in r or "torch_npu" in r for r in reqs),
                f"torch-npu should not be in install_requires: {reqs}",
            )

    def _mock_backend_exists(self):
        real_exists = Path.exists

        def fake_exists(path_obj):
            if path_obj.parent.name == "backends" or path_obj.name == "libshmem.so":
                return True
            return real_exists(path_obj)

        return mock.patch("pathlib.Path.exists", autospec=True, side_effect=fake_exists)

    def test_import_shmem_and_construct_tensor_without_torch(self):
        with self._block_imports("torch", "torch_npu"), \
                self._mock_backend_exists():
            shmem = importlib.import_module("shmem")
            construct_tensor = importlib.import_module("shmem.construct_tensor")

        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("torch_npu", sys.modules)
        self.assertTrue(callable(shmem.aclshmem_create_tensor))
        self.assertTrue(callable(shmem.aclshmem_free_tensor))
        self.assertEqual(construct_tensor.calc_nbytes(None, None), 0)

    def test_create_tensor_raises_clear_error_without_torch_npu_before_malloc(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.dtype = type("FakeDtype", (), {})
        fake_torch.float32 = fake_torch.dtype()

        with self._block_imports("torch_npu"), \
                self._mock_backend_exists():
            shmem = importlib.import_module("shmem")
            sys.modules["torch"] = fake_torch
            with mock.patch.object(shmem, "_ensure_native") as ensure_native:
                with self.assertRaisesRegex(ImportError, "torch_npu"):
                    shmem.aclshmem_create_tensor((4,))
                ensure_native.assert_not_called()

    def test_create_tensor_lazily_imports_torch_and_torch_npu(self):
        class FakeDtype:
            def __init__(self, itemsize):
                self._itemsize = itemsize

        class FakeTensor:
            def __init__(self, itemsize=4):
                self._itemsize = itemsize

            def element_size(self):
                return self._itemsize

        fake_torch = types.ModuleType("torch")
        fake_torch.dtype = FakeDtype
        fake_torch.float32 = FakeDtype(4)
        fake_torch.device = lambda spec: f"device({spec})"
        fake_torch.tensor = lambda data, dtype=None: FakeTensor(dtype._itemsize)

        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu._C = mock.Mock()
        fake_torch_npu._C._construct_storage_from_data_pointer.return_value = "fake_storage"
        fake_torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata.return_value = "fake_tensor"

        with self._mock_backend_exists():
            shmem = importlib.import_module("shmem")
            construct_tensor = importlib.import_module("shmem.construct_tensor")

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch_npu": fake_torch_npu}), \
                mock.patch.object(shmem, "_ensure_native") as ensure_native:
            shmem.calc_nbytes = construct_tensor.calc_nbytes
            shmem.construct_tensor_from_ptr = construct_tensor.construct_tensor_from_ptr
            shmem.aclshmem_malloc = mock.Mock(return_value=0x1000)

            result = shmem.aclshmem_create_tensor((2, 3), device_id=1)

        self.assertEqual(result, "fake_tensor")
        ensure_native.assert_called_once_with()
        shmem.aclshmem_malloc.assert_called_once_with(24)
        fake_torch_npu._C._construct_storage_from_data_pointer.assert_called_once_with(
            0x1000, "device(npu:1)", 24
        )
        metadata, storage = (
            fake_torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata.call_args[0]
        )
        self.assertEqual(storage, "fake_storage")
        self.assertEqual(metadata["data_ptr"], 0x1000)
        self.assertEqual(metadata["device"], "device(npu:1)")
        self.assertEqual(metadata["nbytes"], 24)
        self.assertIs(metadata["dtype"], fake_torch.float32)
        self.assertEqual(metadata["size"], (2, 3))
        self.assertEqual(metadata["stride"], (3, 1))
        self.assertEqual(metadata["storage_offset"], 0)


if __name__ == "__main__":
    unittest.main()
