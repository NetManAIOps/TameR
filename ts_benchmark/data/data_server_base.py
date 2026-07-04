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
import abc
from typing import NoReturn

from ts_benchmark.data.data_source import DataSource


class DataServer(metaclass=abc.ABCMeta):
    """
    Base class for data servers

    Data servers are responsible for sharing data to the workers
    through shared storage, message queue, etc.
    """

    @abc.abstractmethod
    def start_async(self) -> NoReturn:
        """
        Start the data server in non-blocking mode
        """
