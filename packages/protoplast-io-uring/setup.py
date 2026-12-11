#   Copyright 2026 DataXight, Inc.
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

"""Builds the two C files, _fastread.c (io_uring reads) and _inflate.c (threaded unpacking), into one shared library,
_native.so, inside the package.

The library is loaded with ctypes, so the wheel is tied to Linux and the CPU but not to a Python version: it is tagged
py3-none-<platform>. Set LIBDEFLATE_STATIC to a libdeflate.a (built with -fPIC) to link it in, as the release wheels do;
otherwise a system libdeflate is used when present, and zlib when not (about half the unpacking speed).
"""
import ctypes.util
import os
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

PKG = "protoplast_io_uring"


class BuildNative(build_py):
    def run(self):
        super().run()
        if not sys.platform.startswith("linux"):
            raise RuntimeError("protoplast-io-uring needs Linux (io_uring)")
        if self.editable_mode:
            return                                          # the package compiles on first use instead
        src = [os.path.join("src", PKG, f) for f in ("_fastread.c", "_inflate.c")]
        out = os.path.join(self.build_lib, PKG, "_native.so")
        cc = [os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", *src, "-o", out]
        static, inc = os.environ.get("LIBDEFLATE_STATIC"), os.environ.get("LIBDEFLATE_INCLUDE")
        dyn = ctypes.util.find_library("deflate")
        if static:
            tries = [cc + ["-DHAVE_LIBDEFLATE", *([f"-I{inc}"] if inc else []), static, "-lz", "-lpthread"]]
        else:
            tries = ([cc + ["-DHAVE_LIBDEFLATE", f"-l:{dyn}", "-lz", "-lpthread"]] if dyn else []) + [cc + ["-lz", "-lpthread"]]
        for i, cmd in enumerate(tries):
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0:
                break
            if i == len(tries) - 1:
                raise RuntimeError("could not compile the reader:\n" + r.stderr.decode())


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class BinaryDistribution(Distribution):
    def has_ext_modules(self):                              # the library goes to platlib, which auditwheel requires
        return True


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildNative, "bdist_wheel": PlatformWheel})
