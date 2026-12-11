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

"""The io_uring data loader, an optional part of PROTOplast: `pip install protoplast[io_uring]` (Linux).

    from protoplast.io_uring_reader import H5ad, Loader
    files = [H5ad(p, obs=["drug", "cell_line"]) for p in paths]
    for x, obs, cells in Loader(files, batch_size=256, genes=my_genes, normalize=1e4):
        ...   # x: (256, len(my_genes)) float32 on the GPU

It reads gzip-compressed .h5ad files from a local drive with io_uring, unpacks them on many threads and builds the
batches on the GPU. It is a loader of its own and does not go through DistributedAnnDataset, Lightning or Ray.
"""

try:
    from protoplast_io_uring import H5ad, Loader, __version__, backend
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "protoplast.io_uring_reader needs the optional io_uring loader: pip install 'protoplast[io_uring]' (Linux only)"
    ) from e

__all__ = ["H5ad", "Loader", "backend"]
