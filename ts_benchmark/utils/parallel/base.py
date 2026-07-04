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

import abc
from typing import Any, NoReturn


class TaskResult(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def result(self) -> Any:
        """
        block until result is available
        """

    @abc.abstractmethod
    def put(self, value: Any) -> NoReturn:
        """
        set value of the result
        """


class SharedStorage(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    def put(self, name: str, value: Any) -> NoReturn:
        """
        store variable into storage
        """

    @abc.abstractmethod
    def get(self, name: str, default_value: Any = None) -> Any:
        """
        get variable from storage
        """
