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

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


SOC_MODULE_PATH = Path(__file__).resolve().parents[2] / "src" / "python" / "shmem" / "_soc.py"
SOC_SPEC = importlib.util.spec_from_file_location("shmem_soc_under_test", SOC_MODULE_PATH)
soc = importlib.util.module_from_spec(SOC_SPEC)
SOC_SPEC.loader.exec_module(soc)


class BackendSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.package_root = Path(self.temp_dir.name)
        self.rdma_class = self.package_root / "infiniband"
        self.rdma_class.mkdir()
        env = mock.patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        probe = mock.patch.object(soc, "_rdma_probe", None)
        probe.start()
        self.addCleanup(probe.stop)
        sysfs = mock.patch.object(soc, "_INFINIBAND_CLASS", self.rdma_class)
        sysfs.start()
        self.addCleanup(sysfs.stop)
        selections = mock.patch.object(soc, "_backend_selections", {})
        selections.start()
        self.addCleanup(selections.stop)

    def _create_dual_backend_package(self):
        backends = self.package_root / "backends"
        (backends / "950").mkdir(parents=True)
        (backends / "950_hns1825").mkdir()
        (backends / "950_xscale").mkdir()

    def test_950_defaults_to_packaged_default_without_provider_setting(self):
        self._create_dual_backend_package()
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["package_default"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "package_default")
        self.assertEqual(selection["probe_status"], "sysfs_no_devices")

    def test_hrn_provider_selects_hns1825_backend(self):
        self._create_dual_backend_package()
        os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libhrn5-rdmav34.so"
        (self.rdma_class / "xscale_0").mkdir()
        with mock.patch.object(soc, "detect_soc", return_value="950"), \
                mock.patch.object(soc, "_detect_sysfs_provider") as probe:
            selection = soc._get_backend_selection(self.package_root)

        probe.assert_not_called()
        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "IBV_EXTEND_DRIVERS")
        self.assertEqual(selection["probe_status"], "unique")

    def test_xscale_provider_selects_xscale_backend(self):
        self._create_dual_backend_package()
        os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libxscale_nda.so:/lib/libxscale_nda.so.1"
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_xscale")
        self.assertEqual(selection["selection_source"], "IBV_EXTEND_DRIVERS")
        self.assertEqual(selection["probe_status"], "unique")

    def test_mixed_providers_fall_back_to_package_default(self):
        self._create_dual_backend_package()
        os.environ["IBV_EXTEND_DRIVERS"] = (
            "/lib/libhrn5-rdmav34.so:/lib/libxscale_nda.so"
        )
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "package_default")
        self.assertEqual(selection["probe_status"], "mixed")

    def test_unrecognized_provider_falls_back_to_package_default(self):
        self._create_dual_backend_package()
        (self.rdma_class / "xscale_0").mkdir()
        for value in ("", "/lib/libxscale_nda.so.bak", "/lib/libxscale_nda.so/other.so"):
            with self.subTest(value=value):
                os.environ["IBV_EXTEND_DRIVERS"] = value
                with mock.patch.object(soc, "detect_soc", return_value="950"), \
                        mock.patch.object(soc, "_rdma_probe", None), \
                        mock.patch.object(soc, "_backend_selections", {}), \
                        mock.patch.object(soc, "_detect_sysfs_provider") as probe:
                    selection = soc._get_backend_selection(self.package_root)

                probe.assert_not_called()
                self.assertEqual(selection["selected_backend"], "950_hns1825")
                self.assertEqual(selection["probe_status"], "unrecognized")

    def test_known_provider_with_unknown_entry_is_incomplete(self):
        self._create_dual_backend_package()
        os.environ["IBV_EXTEND_DRIVERS"] = (
            "/lib/libxscale_nda.so:/lib/unknown_provider.so"
        )
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "package_default")
        self.assertEqual(selection["probe_status"], "incomplete")

    def test_missing_requested_variant_falls_back_to_available_backend(self):
        (self.package_root / "backends" / "950_hns1825").mkdir(parents=True)
        os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libxscale_nda.so"
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "package_default")
        self.assertEqual(selection["probe_status"], "provider_not_packaged")

    def test_legacy_950_package_keeps_existing_backend_directory(self):
        (self.package_root / "backends" / "950").mkdir(parents=True)
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950")
        self.assertEqual(Path(selection["backend_dir"]), Path("backends") / "950")

    def test_non_950_keeps_existing_soc_backend(self):
        with mock.patch.object(soc, "detect_soc", return_value="910"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "910")
        self.assertEqual(selection["selection_source"], "soc_default")
        self.assertEqual(selection["probe_status"], "not_applicable")

    def test_sysfs_selects_hrn(self):
        self._create_dual_backend_package()
        (self.rdma_class / "hrn5_0").mkdir()
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "sysfs")
        self.assertEqual(selection["probe_status"], "unique")

    def test_sysfs_deduplicates_devices_and_pins_selection(self):
        self._create_dual_backend_package()
        (self.rdma_class / "xscale_0").mkdir()
        (self.rdma_class / "xscale_1").mkdir()
        with mock.patch.object(soc, "detect_soc", return_value="950"), \
                mock.patch.object(soc, "_detect_sysfs_provider", wraps=soc._detect_sysfs_provider) as probe:
            first = soc._get_backend_selection(self.package_root)
            (self.rdma_class / "hrn5_0").mkdir()
            second = soc._get_backend_selection(self.package_root)

        self.assertEqual(first["selected_backend"], "950_xscale")
        self.assertEqual(first["selection_source"], "sysfs")
        self.assertIs(first, second)
        probe.assert_called_once_with()

    @unittest.skipIf(os.name == "nt", "requires Linux sysfs symlinks")
    def test_sysfs_uses_driver_for_generic_rdma_name(self):
        self._create_dual_backend_package()
        device = self.rdma_class / "roce0" / "device"
        device.mkdir(parents=True)
        driver = self.package_root / "drivers" / "xscale"
        driver.mkdir(parents=True)
        (device / "driver").symlink_to(driver, target_is_directory=True)

        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_xscale")
        self.assertEqual(selection["selection_source"], "sysfs")

    def test_sysfs_mixed_devices_fall_back(self):
        self._create_dual_backend_package()
        (self.rdma_class / "hrn5_0").mkdir()
        (self.rdma_class / "xscale_0").mkdir()
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["selection_source"], "package_default")
        self.assertEqual(selection["probe_status"], "sysfs_mixed")

    @unittest.skipIf(os.name == "nt", "requires Linux sysfs symlinks")
    def test_sysfs_known_and_unknown_devices_fall_back(self):
        self._create_dual_backend_package()
        (self.rdma_class / "xscale_0").mkdir()
        generic_device = self.rdma_class / "roce0" / "device"
        generic_device.mkdir(parents=True)
        generic_driver = self.package_root / "drivers" / "hns_roce"
        generic_driver.mkdir(parents=True)
        (generic_device / "driver").symlink_to(generic_driver, target_is_directory=True)
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["probe_status"], "sysfs_incomplete")

    @unittest.skipIf(os.name == "nt", "requires Linux sysfs symlinks")
    def test_sysfs_missing_device_target_falls_back(self):
        self._create_dual_backend_package()
        (self.rdma_class / "xscale_0").mkdir()
        (self.rdma_class / "xscale_1").symlink_to(self.package_root / "missing", target_is_directory=True)
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["probe_status"], "sysfs_incomplete")

    def test_sysfs_unavailable_falls_back(self):
        self._create_dual_backend_package()
        with mock.patch.object(soc, "detect_soc", return_value="950"), \
                mock.patch.object(soc.os, "scandir", side_effect=PermissionError):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["probe_status"], "sysfs_unavailable")

    def test_sysfs_device_limit_falls_back(self):
        self._create_dual_backend_package()
        (self.rdma_class / "xscale_0").mkdir()
        (self.rdma_class / "xscale_1").mkdir()
        with mock.patch.object(soc, "detect_soc", return_value="950"), \
                mock.patch.object(soc, "_MAX_RDMA_DEVICES", 1):
            selection = soc._get_backend_selection(self.package_root)

        self.assertEqual(selection["selected_backend"], "950_hns1825")
        self.assertEqual(selection["probe_status"], "sysfs_device_limit")

    def test_selection_is_pinned_for_the_process(self):
        self._create_dual_backend_package()
        os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libhrn5-rdmav34.so"
        with mock.patch.object(soc, "detect_soc", return_value="950"):
            first = soc._get_backend_selection(self.package_root)
            os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libxscale_nda.so"
            second = soc._get_backend_selection(self.package_root)

        self.assertEqual(first["selected_backend"], "950_hns1825")
        self.assertIs(first, second)

    def test_cli_distinguishes_soc_from_selected_backend_directory(self):
        self._create_dual_backend_package()
        os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libxscale_nda.so"
        expected_dir = self.package_root / "backends" / "950_xscale"
        cli_spec = importlib.util.spec_from_file_location(
            "shmem.shmem_config", SOC_MODULE_PATH.with_name("shmem_config.py")
        )
        cli = importlib.util.module_from_spec(cli_spec)
        package = mock.Mock(spec=["_ensure_native"])
        with mock.patch.dict(sys.modules, {"shmem": package, "shmem._soc": soc}), \
                mock.patch.object(soc, "detect_soc", return_value="950"), \
                mock.patch.object(soc, "_read_proc_maps", return_value=[]):
            cli_spec.loader.exec_module(cli)
            with mock.patch.object(cli, "_PKG_ROOT", self.package_root):
                outputs = {}
                for flag in ("--backend", "--lib", "--ldflags", "--rpath", "--diagnose"):
                    stdout = io.StringIO()
                    with mock.patch.object(sys, "argv", ["shmem-config", flag]), redirect_stdout(stdout):
                        cli.main()
                    outputs[flag] = stdout.getvalue().strip()

        diagnosis = json.loads(outputs["--diagnose"])
        self.assertEqual(outputs["--backend"], "950")
        self.assertEqual(Path(outputs["--lib"]), expected_dir)
        self.assertIn(f"-L{expected_dir} ", outputs["--ldflags"])
        self.assertEqual(outputs["--rpath"], f"-Wl,-rpath,{expected_dir}")
        self.assertEqual(diagnosis["backend"]["selected"], "950")
        self.assertEqual(diagnosis["backend"]["selected_backend"], "950_xscale")
        self.assertEqual(Path(diagnosis["backend"]["backend_dir"]), expected_dir.relative_to(self.package_root))

    def test_check_only_passes_backend_dir_for_a_detected_soc(self):
        self._create_dual_backend_package()
        (self.package_root / "backends" / "910").mkdir()
        check_script = self.package_root / "scripts" / "preinstall_check.sh"
        check_script.parent.mkdir()
        check_script.touch()
        os.environ["IBV_EXTEND_DRIVERS"] = "/lib/libxscale_nda.so"
        cli_spec = importlib.util.spec_from_file_location(
            "shmem.shmem_config", SOC_MODULE_PATH.with_name("shmem_config.py")
        )
        cli = importlib.util.module_from_spec(cli_spec)
        with mock.patch.dict(sys.modules, {"shmem": mock.Mock(), "shmem._soc": soc}):
            cli_spec.loader.exec_module(cli)

        for detected_soc, backend_dir in (
            (None, None), ("950", "950_xscale"), ("910", "910")
        ):
            with self.subTest(detected_soc=detected_soc):
                args = [str(check_script), "--package", str(self.package_root)]
                if backend_dir:
                    args += ["--backend-dir", str(self.package_root / "backends" / backend_dir)]
                with mock.patch.object(cli, "_PKG_ROOT", self.package_root), \
                        mock.patch.object(soc, "_backend_selections", {}), \
                        mock.patch.object(soc, "detect_soc", return_value=detected_soc) as detect, \
                        mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)) as run:
                    soc._get_backend_selection(self.package_root)  # Populated during package import.
                    with self.assertRaises(SystemExit) as exit_status:
                        cli.cmd_check()

                self.assertEqual(exit_status.exception.code, 0)
                run.assert_called_once_with(args)
                detect.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
