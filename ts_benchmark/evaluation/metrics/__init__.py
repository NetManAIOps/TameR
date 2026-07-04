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
from ts_benchmark.evaluation.metrics import regression_metrics

REGRESSION_METRICS = {
    k: getattr(regression_metrics, k) for k in regression_metrics.__all__
}
METRICS = {
    **REGRESSION_METRICS,
}