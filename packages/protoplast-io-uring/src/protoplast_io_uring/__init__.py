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

"""Stream cells from gzip-compressed .h5ad files to the GPU without converting the files first.

Installed by `pip install protoplast[io_uring]` and imported as `protoplast.io_uring_reader`:

    from protoplast.io_uring_reader import H5ad, Loader
    files = [H5ad(p, obs=["drug", "cell_line"]) for p in paths]
    for x, obs, cells in Loader(files, batch_size=256, genes=my_genes, normalize=1e4):
        ...   # x: (256, len(my_genes)) float32 on the GPU, obs: {"drug": codes, ...}, cells: global cell numbers

Linux only. It does not depend on the rest of PROTOplast and can be used alone.
"""
from .reader import H5ad, Loader, backend

__version__ = "0.1.0"
__all__ = ["H5ad", "Loader", "backend"]
