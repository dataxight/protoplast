#!/bin/bash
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
# Runs once inside the manylinux build container: a static, position-independent libdeflate to link into the wheel.
set -euo pipefail
V=1.25
(yum install -y zlib-devel || dnf install -y zlib-devel) >/dev/null 2>&1 || true
cd /tmp && curl -sSL https://github.com/ebiggers/libdeflate/archive/refs/tags/v$V.tar.gz | tar xz
cmake -S libdeflate-$V -B ld-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DLIBDEFLATE_BUILD_SHARED_LIB=OFF -DLIBDEFLATE_BUILD_GZIP=OFF -DCMAKE_INSTALL_PREFIX=/opt/libdeflate -DCMAKE_INSTALL_LIBDIR=lib64 >/dev/null
cmake --build ld-build -j >/dev/null && cmake --install ld-build >/dev/null
ls -l /opt/libdeflate/lib64/libdeflate.a
