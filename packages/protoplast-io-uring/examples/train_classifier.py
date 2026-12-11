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

"""Train a cell-line classifier straight from gzip-compressed .h5ad files.

    python train_classifier.py /data/tahoe/plate10.h5ad [more.h5ad ...]

A plain PyTorch loop. The loader hands over batches that are already on the GPU, so there is no DataLoader, no
worker processes and no .to(device) for the data.
"""
import sys
import time

import numpy as np
import torch
from torch import nn

from protoplast.io_uring_reader import H5ad, Loader

LABEL = "cell_line"
paths = sys.argv[1:]

# 1. Open the files. This reads the index of each file (cached after the first time) and the label column.
files = [H5ad(p, obs=[LABEL]) for p in paths]
n_cells, n_genes = sum(len(f) for f in files), files[0].n_genes

# A categorical column comes back as integer codes, numbered per file. With several files, map every file's codes
# onto one shared list of names, so that the same number means the same cell line everywhere.
names = sorted(set(np.concatenate([f.categories[LABEL] for f in files])))
position = {name: i for i, name in enumerate(names)}
for f in files:
    lookup = np.array([position[name] for name in f.categories[LABEL]])
    f.obs[LABEL] = lookup[f.obs[LABEL]]

# 2. Split by cell number. Cells are numbered across all files: file 0 first, then file 1, and so on.
#    Whole blocks of neighbouring cells go to one side, so that reading stays fast.
rng = np.random.default_rng(0)
block = np.arange(n_cells) // 4096
held_out = rng.random(block.max() + 1) < 0.1
val_cells = np.flatnonzero(held_out[block])
train_cells = np.flatnonzero(~held_out[block])

# 3. One loader per split. normalize=1e4 gives log1p(counts per 10,000), computed on the GPU.
train = Loader(files, batch_size=256, cells=train_cells, normalize=1e4, drop_last=True)
val = Loader(files, batch_size=1024, cells=val_cells, normalize=1e4, shuffle=False, block_size=4096)

model = nn.Linear(n_genes, len(names)).cuda()
optim = torch.optim.Adam(model.parameters(), lr=1e-3)
max_steps = 2000                                            # a short demonstration; remove to train on everything

for epoch in range(2):                                      # every pass over the loader draws a new random order
    model.train()
    seen, t0 = 0, time.time()
    for step, (x, obs, cells) in enumerate(train):
        loss = nn.functional.cross_entropy(model(x), obs[LABEL].long())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        seen += len(cells)
        if step % 500 == 0:
            print(f"epoch {epoch} step {step}: loss {loss.item():.3f}, {seen / (time.time() - t0):,.0f} cells/s", flush=True)
        if step + 1 >= max_steps:
            break

    model.eval()
    right = total = 0
    with torch.no_grad():
        for step, (x, obs, cells) in enumerate(val):
            right += (model(x).argmax(1) == obs[LABEL]).sum().item()
            total += len(cells)
            if step >= 100:
                break
    print(f"epoch {epoch}: held-out accuracy {right / total:.3f} on {total:,} cells", flush=True)
