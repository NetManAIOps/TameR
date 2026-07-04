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
from typing import NoReturn

from ts_benchmark.data.data_pool_impl_base import DataPoolImpl
from ts_benchmark.utils.design_pattern import Singleton


class DataPool(metaclass=Singleton):
    """
    The global interface of data pools
    """

    def __init__(self):
        self.pool = None

    def set_pool(self, pool: DataPoolImpl) -> NoReturn:
        """
        Set the global data pool object

        :param pool: a DataPoolImpl object.
        """
        self.pool = pool

    def get_pool(self) -> DataPoolImpl:
        """
        Get the global data pool object
        """
        return self.pool
