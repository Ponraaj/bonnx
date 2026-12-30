"""Build helper that tags wheels as platform-specific when libbonnx is bundled."""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel

LIB_DIR = Path(__file__).resolve().parent / "src" / "bonnx" / "_lib"


def _has_bundled_lib() -> bool:
    return LIB_DIR.is_dir() and any(
        p.suffix in {".so", ".dylib", ".dll"} for p in LIB_DIR.iterdir()
    )


class BinaryWheel(bdist_wheel):
    """Emit `py3-none-<platform>` wheels when a native shared library is staged."""

    def finalize_options(self) -> None:
        super().finalize_options()
        if _has_bundled_lib():
            self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        python, abi, plat = super().get_tag()
        if not _has_bundled_lib():
            return python, abi, plat
        override = os.environ.get("BONNX_WHEEL_PLAT")
        return "py3", "none", override or plat


setup(cmdclass={"bdist_wheel": BinaryWheel})
