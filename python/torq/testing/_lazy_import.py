# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from importlib import import_module
from types import ModuleType
from typing import Any


class _LazyModule:
    def __init__(self, name: str) -> None:
        self._name = name
        self._module: ModuleType | None = None

    def __getattr__(self, attr: str) -> Any:
        if attr == "_pytestfixturefunction":
            # Pytest probes every plugin global for this marker during registration.
            raise AttributeError(attr)

        module = self._module
        if module is None:
            module = import_module(self._name)
            self._module = module
        return getattr(module, attr)


def lazy_import(name: str) -> _LazyModule:
    return _LazyModule(name)
