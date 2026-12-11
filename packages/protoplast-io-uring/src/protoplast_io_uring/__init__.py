#   Copyright 2025 DataXight, Inc.
#   Licensed under the Apache License, Version 2.0; see LICENSE.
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
