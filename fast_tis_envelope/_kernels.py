"""Shared loader for packaged CUDA (.cuh/.cu) and Metal (.metal) kernel sources."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=64)
def load_kernel(package: str, filename: str, *, subdir: str = "kernels") -> str:
    """Read a UTF-8 kernel source file packaged alongside a backend module."""
    resource = files(package)
    if subdir:
        resource = resource.joinpath(subdir)
    return resource.joinpath(filename).read_text(encoding="utf-8")


__all__ = ["load_kernel"]
