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

import numpy as np
import pytest
import scipy.sparse as sp
import torch

anndata = pytest.importorskip("anndata")
from protoplast_io_uring import H5ad, Loader


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("h5")
    rng = np.random.default_rng(0)
    out = []
    for i, n in enumerate([3000, 1777]):
        x = sp.random(n, 500, density=0.1, format="csr", random_state=i, dtype=np.float32)
        x.data = np.ceil(x.data * 20).astype(np.float32)
        x[5] = 0                                               # an empty cell
        x.eliminate_zeros()
        a = anndata.AnnData(x)
        a.obs["drug"] = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
        a.obs["drug"] = a.obs["drug"].astype("category")
        a.obs["dose"] = rng.random(n).astype(np.float32)
        a.var_names = [f"g{j}" for j in range(500)]
        p = str(d / f"f{i}.h5ad")
        a.write_h5ad(p, compression="gzip")
        import h5py
        with h5py.File(p, "r+") as f:                          # small chunks, different for data and indices, as in Tahoe
            for k, c in (("data", 997), ("indices", 499)):
                v = f["X"][k][:]
                del f["X"][k]
                f["X"].create_dataset(k, data=v, chunks=(c,), compression="gzip", compression_opts=4)
        out.append((p, x))
    return out


def test_read_matches(files):
    p, x = files[0]
    h = H5ad(p, cache=False)
    for a, b in [(0, 3000), (4, 7), (1234, 2345), (2999, 3000)]:
        assert (h.read(a, b) != x[a:b]).nnz == 0


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("output", ["dense", "csr"])
def test_loader_every_cell_once(files, device, output):
    hs = [H5ad(p, obs=["drug", "dose"], cache=False) for p, _ in files]
    full = sp.vstack([x for _, x in files]).toarray()
    seen = []
    for x, obs, cells in Loader(hs, batch_size=100, block_size=16, fetch_cells=1000, device=device, output=output):
        x = (x.to_dense() if output == "csr" else x).cpu().numpy()
        assert np.array_equal(x, full[cells])
        fi = (cells >= 3000).astype(int)
        want = np.array([hs[f].obs["drug"][c - 3000 * f] for f, c in zip(fi, cells)])
        assert np.array_equal(obs["drug"].cpu().numpy(), want)
        seen.append(cells)
    seen = np.concatenate(seen)
    assert len(seen) == 4777 and np.array_equal(np.sort(seen), np.arange(4777))
    assert not np.array_equal(seen, np.arange(4777))


def test_genes_normalize_subset_order(files):
    hs = [H5ad(p, cache=False) for p, _ in files]
    full = sp.vstack([x for _, x in files]).toarray()
    genes = ["g7", "g3", "g499", "g0"]
    cols = [7, 3, 499, 0]
    keep = np.r_[10:90, 3100:3150, 4776]
    seen = []
    for x, _, cells in Loader(hs, batch_size=32, block_size=8, fetch_cells=64, genes=genes, normalize=1e4, cells=keep, device="cpu"):
        depth = full[cells].sum(1, keepdims=True)
        want = np.log1p(full[cells][:, cols] / np.maximum(depth, 1e-30) * 1e4)
        assert np.allclose(x.numpy(), want, rtol=1e-5, atol=1e-6)
        seen.append(cells)
    assert np.array_equal(np.sort(np.concatenate(seen)), keep)
    order = np.concatenate([c for _, _, c in Loader(hs, batch_size=50, shuffle=False, device="cpu")])
    assert np.array_equal(order, np.arange(4777))
