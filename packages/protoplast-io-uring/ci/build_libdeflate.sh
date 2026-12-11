#!/bin/bash
# Runs once inside the manylinux build container: a static, position-independent libdeflate to link into the wheel.
set -euo pipefail
V=1.25
(yum install -y zlib-devel || dnf install -y zlib-devel) >/dev/null 2>&1 || true
cd /tmp && curl -sSL https://github.com/ebiggers/libdeflate/archive/refs/tags/v$V.tar.gz | tar xz
cmake -S libdeflate-$V -B ld-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DLIBDEFLATE_BUILD_SHARED_LIB=OFF -DLIBDEFLATE_BUILD_GZIP=OFF -DCMAKE_INSTALL_PREFIX=/opt/libdeflate -DCMAKE_INSTALL_LIBDIR=lib64 >/dev/null
cmake --build ld-build -j >/dev/null && cmake --install ld-build >/dev/null
ls -l /opt/libdeflate/lib64/libdeflate.a
