# protoplast-io-uring

The fast `.h5ad` data loader of PROTOplast. It reads gzip-compressed `.h5ad` files as they are, with no conversion
step, and hands your training loop batches that are already on the GPU. On one Tahoe-100M plate (26 GB, 8 million
cells, 62,710 genes) it delivers about 300,000 cells a second as dense batches from one NVMe drive.

It ships as its own small package, so only the people who want it install it:

```
pip install "protoplast[io_uring]"
```

- [What you need](#what-you-need)
- [Train a model](#train-a-model)
- [With Lightning](#with-lightning)
- [Choosing the options](#choosing-the-options)
- [More than one GPU](#more-than-one-gpu)
- [When something does not work](#when-something-does-not-work)
- [How it works](#how-it-works)
- [Wheels and building](#wheels-and-building)

## What you need

- Linux 5.1 or later (io_uring). x86-64 and ARM wheels are published; no compiler is needed.
- Files on a local drive. `s3://` and other remote paths are not read; copy the file to local disk first.
- Files whose `X` is a sparse CSR matrix stored in gzip chunks. This is what `anndata` writes with
  `adata.write_h5ad(path, compression="gzip")`, and what Tahoe-100M and most published files use.
- A GPU for the speeds quoted here. `device="cpu"` works and is useful for tests.

## Train a model

The loader replaces the Dataset, the DataLoader and the `.to(device)` call. Three steps: open the files, choose the
cells, loop.

```python
import numpy as np
import torch
from torch import nn
from protoplast.io_uring_reader import H5ad, Loader

# 1. Open the files and name the label columns you want from obs.
files = [H5ad(p, obs=["cell_line"]) for p in paths]
n_cells = sum(len(f) for f in files)

# 2. Split by cell number. Cells are numbered across all files: file 0 first, then file 1, and so on.
block = np.arange(n_cells) // 4096                      # hold out whole blocks of neighbours: reading stays fast
held_out = np.random.default_rng(0).random(block.max() + 1) < 0.1
train = Loader(files, batch_size=256, cells=np.flatnonzero(~held_out[block]), normalize=1e4, drop_last=True)
val = Loader(files, batch_size=1024, cells=np.flatnonzero(held_out[block]), normalize=1e4, shuffle=False)

# 3. Loop. Every pass over the loader is one epoch, in a new random order.
model = nn.Linear(files[0].n_genes, n_classes).cuda()
optim = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(10):
    for x, obs, cells in train:
        loss = nn.functional.cross_entropy(model(x), obs["cell_line"].long())
        optim.zero_grad(); loss.backward(); optim.step()
```

What a batch holds:

| | |
|---|---|
| `x` | `float32` tensor on the GPU, `(batch_size, genes)`. Raw counts, or `log1p(count / cell total * s)` with `normalize=s` |
| `obs` | a dict, one entry per column you asked for. Numbers and categories arrive as tensors on the GPU; text stays a NumPy array |
| `cells` | NumPy array of the global cell numbers of the rows, to look up anything else about them |

Labels. A categorical column (`cell_line`, `drug`, ...) arrives as integer codes, and `f.categories["cell_line"]`
gives the names. **The codes are numbered per file.** With several files, map them onto one shared list first, as
[`examples/train_classifier.py`](examples/train_classifier.py) does:

```python
names = sorted(set(np.concatenate([f.categories["cell_line"] for f in files])))
position = {name: i for i, name in enumerate(names)}
for f in files:
    f.obs["cell_line"] = np.array([position[n] for n in f.categories["cell_line"]])[f.obs["cell_line"]]
```

Run the complete example, with a held-out check after every epoch:

```
python examples/train_classifier.py /data/tahoe/plate10.h5ad
```

On our workstation (RTX 3080) it reaches 97% held-out accuracy on 50 cell lines after 2,000 steps, training at about
140,000 cells a second. The model, not the loader, sets that speed.

## With Lightning

Pass the loader where a DataLoader would go. Batches are already on the GPU, so Lightning has nothing to move.
See [`examples/train_lightning.py`](examples/train_lightning.py).

```python
class Classifier(pl.LightningModule):
    def training_step(self, batch, batch_idx):
        x, obs, cells = batch
        loss = nn.functional.cross_entropy(self.net(x), obs["cell_line"].long())
        self.log("loss", loss, batch_size=len(cells))
        return loss

trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=10)
trainer.fit(model, train_dataloaders=Loader(files, batch_size=256, normalize=1e4, drop_last=True))
```

This loader is separate from `DistributedAnnDataset`, `AnnDataModule` and `RayTrainRunner`; it does not plug into
them.

## Choosing the options

| option | default | what it does | when to change it |
|---|---|---|---|
| `batch_size` | 256 | cells per batch | as your model needs |
| `genes` | all | gene names or column numbers to keep, in your order | always, if the model uses a gene subset: less GPU memory, faster |
| `normalize` | off | `s` gives `log1p(count / cell total * s)`; the total is over all genes, before `genes` is applied | `1e4` for the usual normalisation |
| `cells` | all | global cell numbers to read | train / validation splits, one shard per GPU |
| `block_size` | 64 | neighbouring cells drawn together | see below |
| `fetch_cells` | 16384 | cells shuffled together before cutting batches | lower it if the GPU runs out of memory |
| `output` | `"dense"` | `"csr"` gives torch sparse CSR batches | models that take sparse input |
| `shuffle` | on | off reads in file order | validation, inference |
| `drop_last` | off | drop a short last batch | training with batch norm or fixed shapes |
| `workers`, `threads` | 3, 16 | reading threads, and unpacking threads for each | fewer on a small machine: about `workers * threads` cores are used |
| `device` | `"cuda"` | where batches are built | `"cuda:1"`, or `"cpu"` for tests |
| `seed` | 0 | the random order | |

**How random is a batch?** The file stores cells in compressed pieces of about 60. Reading one cell means unpacking
its whole piece, so the loader draws random *blocks* of `block_size` neighbouring cells, gathers `fetch_cells` of
them, shuffles those cells together and cuts batches. With the defaults a batch of 256 mixes cells from about 160
places in the file. If your file is sorted (all cells of one drug together) and your batches must be more mixed,
lower `block_size`; `block_size=1` is fully random and several times slower. Larger blocks are faster: 64 gives about
320,000 cells a second on our drive, 4,096 about 470,000.

**GPU memory.** A dense batch is `batch_size * genes * 4` bytes: 64 MB for 256 cells and all 62,710 Tahoe genes. The
loader also keeps one fetch on the GPU; with the defaults on Tahoe it used about 1.5 GB in all. Pick `genes` and
lower `fetch_cells` to shrink both.

**Host memory.** A few page-locked buffers of one fetch each (well under 1 GB together with the defaults on Tahoe),
plus 8 bytes a cell for the index and whatever `obs` columns you ask for. The first time a file is opened its index
is built and cached in
`~/.cache/protoplast_io_uring` (move it with `PROTOPLAST_IO_URING_CACHE`).

**Is the loader your bottleneck?** Time one pass that does nothing: `for x, obs, cells in loader: pass`. If that is
much faster than your training loop, the model is the slow part and no loader will help.

## More than one GPU

Give each process its own share of the cells and its own device. Split by blocks, not by single cells:

```python
block = train_cells // 4096
mine = train_cells[block % world_size == rank]
loader = Loader(files, cells=mine, device=f"cuda:{rank}", seed=rank, batch_size=256, drop_last=True)
```

Each process then starts its own reading and unpacking threads, so divide `threads` by the number of processes on
one machine. We have tested the loader on one GPU only.

## When something does not work

| message | meaning |
|---|---|
| `protoplast.io_uring_reader needs the optional io_uring loader` | install the extra: `pip install "protoplast[io_uring]"` |
| `X is ...; only csr_matrix is supported` | the matrix is dense or CSC. Rewrite the file with `X` as `scipy.sparse.csr_matrix` |
| `X/data must be chunked gzip without other filters` | the file is uncompressed or uses another codec. Rewrite with `adata.write_h5ad(path, compression="gzip")` |
| `io_uring is not available` | the kernel is too old, or io_uring is blocked. Docker blocks it by default: run the container with `--security-opt seccomp=unconfined`, or with a profile that allows `io_uring_setup`, `io_uring_enter` and `io_uring_register` |
| `files differ in value type or number of genes` | all files given to one loader must have the same genes in the same order |

`from protoplast.io_uring_reader import backend; backend()` should print `libdeflate`. `zlib` means a source build
without libdeflate, which unpacks at about half the speed.

Speed varies from run to run by 10 to 20% on our two-socket machine, and is usually lower in a process that has
imported Lightning (about 270,000 to 300,000 cells a second, against 330,000 to 350,000 alone). We have not found
the cause.

## How it works

An `.h5ad` stores the count matrix as three long arrays: the non-zero values, their gene columns, and where each
cell starts. HDF5 cuts the first two into pieces and writes every piece as a gzip stream. The HDF5 library reads
pieces one at a time and unpacks them on one thread; that is the whole bottleneck of ordinary loaders.

1. **Index once.** Ask HDF5 where every piece sits in the file, and load the cell-start array.
2. **Read around the library.** For a fetch of about 16,000 cells, merge neighbouring pieces into long reads and
   issue them all at once with io_uring, straight from the drive (`_fastread.c`).
3. **Unpack on many threads** with libdeflate (`_inflate.c`), then pack only the wanted cells into page-locked
   memory.
4. **Finish on the GPU**: one copy, then normalise, keep the wanted genes, shuffle the fetch and cut the batches.

`H5ad(path).read(a, b)` returns cells `[a, b)` as a SciPy CSR matrix, for checks and small reads.

## Wheels and building

The C code is two files, about 220 lines together: `_fastread.c` (the io_uring reads) and `_inflate.c` (unpacking and
gathering on many threads). They are built into one library, `_native.so`, which is loaded with `ctypes`, so one wheel per CPU architecture serves every
Python version (`py3-none-manylinux_2_17_x86_64` and `..._aarch64`, about 35 KB each). libdeflate is linked in
statically; the only libraries needed at run time are libc and zlib.

```
pipx run cibuildwheel --platform linux packages/protoplast-io-uring      # what the release workflow runs
```

`.github/workflows/io-uring-wheels.yml` builds both wheels, tests them on Python 3.10 and 3.13, and publishes when a
tag `io-uring-v*` is pushed. The tests run on the runner, not in the build container, because Docker blocks
io_uring by default.

From a source checkout (`pip install -e packages/protoplast-io-uring`) `_fastread.c` and `_inflate.c` are compiled on first use
into the cache folder; that needs a C compiler and zlib headers, and uses the system libdeflate when there is one.
The package can also be used without PROTOplast: `from protoplast_io_uring import H5ad, Loader`.
