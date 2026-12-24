"""Package exports that are imported on first use (PEP 562)."""

import sys
from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from types import ModuleType
from typing import Any


def lazy_exports(
    package: str, exports: Mapping[str, Sequence[str]]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return the ``__getattr__`` and ``__dir__`` of a package.

    ``exports`` lists the names each module provides, so importing the package
    does not load a module, or its dependencies, before one of them is used.
    Submodules stay reachable as attributes without importing them explicitly,
    except one that has the name of an export, such as ``vector_core.settings``.
    """
    origins = {name: module for module, names in exports.items() for name in names}
    namespace = vars(sys.modules[package])

    class Package(ModuleType):
        def __setattr__(self, name: str, value: Any) -> None:
            # An import stores the submodule here, which must not replace the export.
            if name not in origins or not isinstance(value, ModuleType):
                super().__setattr__(name, value)

    sys.modules[package].__class__ = Package

    def __getattr__(name: str) -> Any:
        if name in origins:
            value = getattr(import_module(origins[name]), name)
            namespace[name] = value  # Later lookups no longer come here.
            return value
        submodule = f"{package}.{name}"
        if not name.startswith("_"):
            try:
                return import_module(submodule)
            except ModuleNotFoundError as error:
                if error.name != submodule:
                    raise
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted({*namespace, *origins})

    return __getattr__, __dir__
