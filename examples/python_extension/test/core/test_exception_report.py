# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import unittest
from unittest import mock

import shmem
import shmem.core as core
from shmem.core.utils import AclshmemError, AclshmemInvalid


class TestExceptionReport(unittest.TestCase):
    def test_enable_levels_and_invalid_type(self):
        self.assertIs(core.ExceptionReportLevel, shmem.ExceptionReportLevel)
        with mock.patch.object(shmem._pyshmem, 'aclshmemx_enable_exception_report', return_value=0) as native:
            for level in (core.ExceptionReportLevel.INFO, core.ExceptionReportLevel.DEBUG):
                with self.subTest(level=level):
                    self.assertIsNone(core.enable_exception_report(level))
                    native.assert_called_with(level)
            native.reset_mock()
            with self.assertRaises(AclshmemInvalid):
                core.enable_exception_report('INFO')
            native.assert_not_called()

    def test_status_conversion(self):
        cases = (
            ('aclshmemx_enable_exception_report', core.enable_exception_report, (core.ExceptionReportLevel.INFO,)),
            ('aclshmemx_report_exception', core.report_exception, ()),
        )
        for name, call, args in cases:
            with self.subTest(name=name), mock.patch.object(shmem._pyshmem, name, return_value=0) as native:
                self.assertIsNone(call(*args))
                native.assert_called_once_with(*args)
                native.return_value = -73
                with self.assertRaisesRegex(AclshmemError, r'ret=-73'):
                    call(*args)


if __name__ == '__main__':
    unittest.main()
