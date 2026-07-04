# -*- coding: utf-8 -*-
# Copyright (c) 2024 Huawei Technologies Co., Ltd
# Copyright 2026 Tsinghua University and ByteDance.
# SPDX-License-Identifier: MIT
#
# This file has been modified by Tsinghua University and ByteDance on 2026-06-02.
#
# Original file was released under the MIT License, with the full license text
# available at LICENSE.
#
# This modified file is released under the same license.
#

from __future__ import absolute_import

from ts_benchmark.report import report_dash, report_csv


def report(report_config: dict, report_method: str = "csv") -> None:
    if report_method == "dash":
        report_dash.report(report_config)
    elif report_method == "csv":
        report_csv.report(report_config)
    else:
        raise ValueError(f"Unknown report method {report_method}")
