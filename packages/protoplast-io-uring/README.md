# protoplast-io-uring

The fast `.h5ad` data loader of PROTOplast, shipped as its own small package so that only the people who want it
install it:

```
pip install "protoplast[io_uring]"
```

```python
from protoplast.io_uring_reader import H5ad, Loader

files = [H5ad(p, obs=["drug", "cell_line"]) for p in paths]
for x, obs, cells in Loader(files, batch_size=256, genes=my_genes, normalize=1e4):
    ...   # x: (256, len(my_genes)) float32 on the GPU, obs: {"drug": codes, ...}, cells: global cell numbers
```

It reads gzip-compressed `.h5ad` files as they are, with no conversion step: compressed pieces are read from a local
drive with io_uring, unpacked on many threads, and the batches are built on the GPU. It is a loader of its own and
does not go through `DistributedAnnDataset`, Lightning or Ray. It can also be installed and used without PROTOplast
(`import protoplast_io_uring`).

Requirements: Linux 5.1 or later, a file whose `X` is a CSR matrix stored in gzip chunks (what `anndata` writes with
`compression="gzip"`), on a local filesystem. Anything else raises an error that says what is wrong.

## Wheels

The C code (two files, about 220 lines) is loaded with `ctypes`, so one wheel per CPU architecture serves every Python
version (`py3-none-manylinux_2_17_x86_64`, about 36 KB). libdeflate is linked in statically; the only libraries
needed at run time are libc and zlib.

```
pipx run cibuildwheel --platform linux packages/protoplast-io-uring      # what the release workflow runs
```

From a source checkout (`pip install -e packages/protoplast-io-uring`) the C files are compiled on first use instead,
into `~/.cache/protoplast_io_uring`; that needs a C compiler and zlib headers, and uses the system libdeflate when
there is one.
