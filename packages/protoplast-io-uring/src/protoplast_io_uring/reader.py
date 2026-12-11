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

"""Read CSR .h5ad files chunk by chunk, around the HDF5 library, and hand torch batches to the GPU.

How an .h5ad stores a sparse matrix. `X` is three one-dimensional datasets: `data` (the non-zero values), `indices`
(their gene columns) and `indptr` (where each cell starts). HDF5 cuts `data` and `indices` into chunks of a fixed
number of values and writes each chunk as one gzip stream somewhere in the file. The library reads them one at a
time, through the page cache, and inflates on one thread.

What this module does instead.
  1. Once per file: ask HDF5 where every chunk is (byte offset, compressed size) and load `indptr`. Cached.
  2. Per fetch (a few thousand cells, as runs of adjacent cells): work out which chunks hold them, merge neighbouring
     chunks into long reads and read them with io_uring and O_DIRECT (_fastread.c).
  3. Inflate all chunks on many threads (_inflate.c), then copy just the wanted cells' values and gene columns,
     packed end to end, into page-locked memory. Columns are narrowed to 16 bits when there are at most 65,536 genes,
     so a non-zero travels as 6 bytes instead of the file's 12.
  4. Copy the page-locked buffer to the GPU, and do the rest there: normalise, keep the wanted genes, shuffle, and
     cut into dense (or CSR) batches.

Sampling. True random cells would inflate a whole chunk (about 60 cells) for each cell. Like scDataset and annbatch,
the loader draws random *blocks* of adjacent cells, gathers many blocks into one fetch and shuffles the cells of the
fetch before cutting batches. block_size=1 gives true random sampling at a large cost.

Supported files: `X` as csr_matrix, `data` and `indices` chunked, gzip, no shuffle filter. Anything else raises.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import mmap
import os
import queue
import subprocess
import threading

import numpy as np

BLOCK = 4096                                                # alignment of direct reads
MAXREAD = 1 << 20                                           # longest single read; longer runs are split


def _compile(here):
    """Source checkout or editable install: build _fastread.c and _inflate.c once into the cache folder."""
    srcs = [os.path.join(here, f) for f in ("_fastread.c", "_inflate.c")]
    deflate = ctypes.util.find_library("deflate")
    tag = hashlib.sha256(b"".join(open(s, "rb").read() for s in srcs) + str(deflate).encode()).hexdigest()[:12]
    so = os.path.join(_cache_dir(), f"native-{tag}.so")
    if not os.path.exists(so):
        os.makedirs(_cache_dir(), exist_ok=True)
        tmp = f"{so}.{os.getpid()}.{threading.get_ident()}"
        cc = [os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", *srcs, "-o", tmp]
        tries = ([cc + ["-DHAVE_LIBDEFLATE", f"-l:{deflate}", "-lz", "-lpthread"]] if deflate else []) + [cc + ["-lz", "-lpthread"]]
        for i, cmd in enumerate(tries):
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0:
                break
            if i == len(tries) - 1:
                raise RuntimeError("could not compile the reader:\n" + r.stderr.decode())
        os.replace(tmp, so)
    return so


def _cache_dir():
    return os.environ.get("PROTOPLAST_IO_URING_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "protoplast_io_uring"))


def _lib():
    here = os.path.dirname(os.path.abspath(__file__))
    so = os.path.join(here, "_native.so")                   # built into the wheel; missing only in a source checkout
    if not os.path.exists(so):
        so = _compile(here)
    L = ctypes.CDLL(so, use_errno=True)
    L.fr_open.argtypes, L.fr_open.restype = [ctypes.c_char_p, ctypes.c_int], ctypes.c_int
    L.fr_ring.argtypes, L.fr_ring.restype = [ctypes.c_uint], ctypes.c_void_p
    L.fr_close_ring.argtypes = [ctypes.c_void_p]
    L.fr_read.argtypes, L.fr_read.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long] + [ctypes.c_void_p] * 4, ctypes.c_long
    L.fr_inflate.argtypes, L.fr_inflate.restype = [ctypes.c_long] + [ctypes.c_void_p] * 6 + [ctypes.c_int], ctypes.c_long
    L.fr_inflate_backend.restype = ctypes.c_int
    L.fr_gather.argtypes, L.fr_gather.restype = [ctypes.c_long] + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4, None
    return L


_L = None


def lib():
    global _L
    if _L is None:
        _L = _lib()
    return _L


def backend():
    """Name of the inflate library the reader was built with."""
    return "libdeflate" if lib().fr_inflate_backend() else "zlib"


def _aligned(nbytes):
    return np.frombuffer(mmap.mmap(-1, max(int(nbytes), BLOCK)), dtype=np.uint8)


def _c(a):
    return np.ascontiguousarray(a, np.int64)


class H5ad:
    """One .h5ad file: its chunk index, indptr, gene names and the obs columns asked for (as integer codes).

    obs: names of obs columns to keep in memory. A categorical column gives its codes, and `categories[name]` its
    labels; any other column is kept as it is."""

    def __init__(self, path, obs=(), cache=True):
        import h5py
        self.path = os.path.abspath(path)
        st = os.stat(self.path)
        self.size = st.st_size
        key = hashlib.sha1(f"{self.path}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
        cdir = _cache_dir()
        cfile = os.path.join(cdir, f"index-{key}.npz")
        with h5py.File(self.path, "r") as f:
            if cache and os.path.exists(cfile):
                z = np.load(cfile)
                meta = json.loads(str(z["meta"]))
                self.indptr = z["indptr"]
                self.ds = {k: dict(meta[k], off=z[k + "_off"], size=z[k + "_size"]) for k in ("data", "indices")}
                self.n, self.n_genes = meta["shape"]
            else:
                X = f["X"]
                enc = X.attrs.get("encoding-type", "") if isinstance(X, h5py.Group) else "array"
                if enc != "csr_matrix":
                    raise ValueError(f"{path}: X is {enc!r}; only csr_matrix is supported")
                self.n, self.n_genes = (int(v) for v in X.attrs["shape"])
                self.ds = {}
                for k in ("data", "indices"):
                    d = X[k]
                    if d.chunks is None or d.compression != "gzip" or d.shuffle or d.fletcher32 or d.scaleoffset is not None:
                        raise ValueError(f"{path}: X/{k} must be chunked gzip without other filters "
                                         f"(chunks={d.chunks}, compression={d.compression}, shuffle={d.shuffle})")
                    C = d.chunks[0]
                    nch = -(-d.shape[0] // C)
                    off, size = np.full(nch, -1, np.int64), np.zeros(nch, np.int64)

                    def cb(info, off=off, size=size, C=C):
                        if info.filter_mask:
                            raise ValueError(f"{path}: a chunk of X was written with its filter skipped")
                        off[info.chunk_offset[0] // C], size[info.chunk_offset[0] // C] = info.byte_offset, info.size
                    d.id.chunk_iter(cb)
                    if (off < 0).any():
                        raise ValueError(f"{path}: X/{k} has unallocated chunks")
                    self.ds[k] = {"dtype": d.dtype.str, "chunk": int(C), "len": int(d.shape[0]), "off": off, "size": size}
                self.indptr = X["indptr"][:].astype(np.int64)
                if cache:
                    os.makedirs(cdir, exist_ok=True)
                    meta = {k: {q: v[q] for q in ("dtype", "chunk", "len")} for k, v in self.ds.items()}
                    meta["shape"] = [self.n, self.n_genes]
                    tmp = f"{cfile}.{os.getpid()}.npz"
                    np.savez(tmp, indptr=self.indptr, meta=json.dumps(meta),
                             **{f"{k}_{q}": v[q] for k, v in self.ds.items() for q in ("off", "size")})
                    os.replace(tmp, cfile)
            var = f["var"]
            self.var_names = np.array([s.decode() if isinstance(s, bytes) else s for s in var[var.attrs.get("_index", "_index")][:]])
            self.obs, self.categories = {}, {}
            for name in obs:
                col = f["obs"][name]
                if isinstance(col, h5py.Group):
                    self.obs[name] = col["codes"][:]
                    self.categories[name] = np.array([s.decode() if isinstance(s, bytes) else s for s in col["categories"][:]])
                else:
                    self.obs[name] = col[:]
        self._fd, self._direct = None, True

    def __len__(self):
        return self.n

    def fd(self):
        if self._fd is None:
            fd = lib().fr_open(self.path.encode(), 1)
            if fd < 0:                                      # a filesystem without direct reads (tmpfs, some network mounts)
                fd, self._direct = lib().fr_open(self.path.encode(), 0), False
            if fd < 0:
                raise OSError(f"cannot open {self.path}")
            self._fd = fd
        return self._fd

    def plan(self, a, b):
        """Runs of cells [a[i], b[i]) (sorted, not overlapping) -> everything needed to read and place them."""
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
        p0, p1 = self.indptr[a], self.indptr[b]
        offs, sizes, raws, starts, nout = [], [], [], {}, {}
        for k, d in self.ds.items():
            C, n, item = d["chunk"], d["len"], np.dtype(d["dtype"]).itemsize
            last = len(d["off"]) - 1
            lo = np.minimum(p0 // C, last)
            hi = np.clip((p1 - 1) // C, lo, last)
            cnt = hi - lo + 1
            ch = np.unique(np.repeat(lo - (np.cumsum(cnt) - cnt), cnt) + np.arange(int(cnt.sum())))
            starts[k] = np.searchsorted(ch, lo) * C + p0 - lo * C       # first value of each run in the inflated buffer
            offs.append(d["off"][ch]); sizes.append(d["size"][ch]); raws.append(np.full(len(ch), C * item))      # HDF5 stores the last chunk at full size too
            nout[k] = (len(ch), len(ch) * C * item)
        off, size, raw = np.concatenate(offs), np.concatenate(sizes), np.concatenate(raws)
        nd = nout["data"][0]
        odst = np.concatenate([np.arange(nd) * (self.ds["data"]["chunk"] * np.dtype(self.ds["data"]["dtype"]).itemsize),
                               nout["data"][1] + (-nout["data"][1]) % 8
                               + np.arange(len(off) - nd) * (self.ds["indices"]["chunk"] * np.dtype(self.ds["indices"]["dtype"]).itemsize)])
        # merge chunks that sit next to each other in the file into long aligned reads
        order = np.argsort(off, kind="stable")
        s = off[order] // BLOCK * BLOCK
        e = np.maximum.accumulate(-(-(off[order] + size[order]) // BLOCK) * BLOCK)
        new = np.concatenate([[True], s[1:] > e[:-1]])
        g = np.cumsum(new) - 1
        gs, ge = s[new], e[np.concatenate([new[1:], [True]])]
        gdst = np.cumsum(ge - gs) - (ge - gs)
        src = np.empty(len(off), np.int64)
        src[order] = gdst[g] + off[order] - gs[g]
        npiece = -(-(ge - gs) // MAXREAD)
        piece = np.arange(int(npiece.sum())) - np.repeat(np.cumsum(npiece) - npiece, npiece)
        ra = np.repeat(gs, npiece) + piece * MAXREAD
        rl = np.minimum(MAXREAD, np.repeat(ge, npiece) - ra)
        rd = np.repeat(gdst, npiece) + piece * MAXREAD
        return {"read": (_c(ra), _c(rl), _c(rd)), "nin": int((ge - gs).sum()), "src": _c(src), "size": _c(size), "raw": _c(raw),
                "odst": _c(odst), "nout": int(odst[-1] + raw[-1]) if len(off) else 0, "idx_at": int(odst[nd]) if len(off) > nd else 0,
                "start": starts, "len": p1 - p0, "a": a, "b": b}

    def cell_nnz(self, a, b):
        """Non-zeros of every cell of the runs, in run order (the last cell of a run does not see the next run)."""
        cells = np.repeat(a - (np.cumsum(b - a) - (b - a)), b - a) + np.arange(int((b - a).sum()))
        return cells, self.indptr[cells + 1] - self.indptr[cells]

    def read(self, a, b, threads=16):
        """Cells [a, b) as a scipy CSR matrix. For checks and small reads; training goes through Loader."""
        import scipy.sparse as sp
        p = self.plan([a], [b])
        buf, out = _aligned(p["nin"]), np.empty(p["nout"] + 8, np.uint8)
        ring = lib().fr_ring(128)
        try:
            _fill(self, p, ring, buf, out.ctypes.data, threads)
        finally:
            lib().fr_close_ring(ring)
        n = int(p["len"][0])
        dd, di = np.dtype(self.ds["data"]["dtype"]), np.dtype(self.ds["indices"]["dtype"])
        s = int(p["start"]["data"][0]) * dd.itemsize
        val = out[s:s + n * dd.itemsize].view(dd).copy()
        s = p["idx_at"] + int(p["start"]["indices"][0]) * di.itemsize
        col = out[s:s + n * di.itemsize].view(di).copy()
        return sp.csr_matrix((val, col, self.indptr[a:b + 1] - self.indptr[a]), shape=(b - a, self.n_genes))


def _fill(h, p, ring, buf, out_addr, threads):
    """Read the plan's chunks of file h into buf, inflate them to out_addr."""
    L = lib()
    ra, rl, rd = p["read"]
    fd = h.fd()
    tail = ra + rl > h.size                                 # a direct read may not run past the end of the file
    if tail.any():
        with open(h.path, "rb", buffering=0) as f:
            for o, n, d in zip(ra[tail], rl[tail], rd[tail]):
                f.seek(int(o))
                f.readinto(memoryview(buf)[int(d):int(d + min(n, h.size - o))])
        ra, rl, rd = _c(ra[~tail]), _c(rl[~tail]), _c(rd[~tail])
    got = L.fr_read(ring, fd, len(ra), ra.ctypes.data, rl.ctypes.data, rd.ctypes.data, buf.ctypes.data)
    if got != int(rl.sum()):
        raise OSError(-got if got < 0 else 5, f"read of {h.path} failed ({os.strerror(-got) if got < 0 else 'short read'})")
    bad = L.fr_inflate(len(p["src"]), p["src"].ctypes.data, p["size"].ctypes.data, p["odst"].ctypes.data, p["raw"].ctypes.data,
                       buf.ctypes.data, out_addr, threads)
    if bad:
        raise OSError(f"{bad} chunks of {h.path} did not inflate")


class Loader:
    """Iterate (x, obs, cells) batches over one or more H5ad files.

    files        H5ad or a list of them (same genes in the same order). Cell numbers are global: file 0 first.
    batch_size   cells per batch; the last batch of a fetch may be smaller unless drop_last.
    block_size   adjacent cells drawn together. Larger is faster and less random.
    fetch_cells  cells gathered, shuffled together and then cut into batches. Bounded by GPU memory.
    genes        gene names or column numbers to keep, in the order wanted; None keeps all.
    normalize    None for raw counts, or a scale s for log1p(count / cell total * s). The total is over all genes.
    output       "dense" -> float32 (batch, genes); "csr" -> torch sparse CSR tensor.
    cells        optional array of global cell numbers to restrict to (e.g. a training split). Sorted internally.
    shuffle      False reads blocks in file order and keeps cell order.
    workers      threads that read and inflate fetches ahead of the GPU; threads: inflate threads per worker.
    """

    def __init__(self, files, batch_size=256, block_size=64, fetch_cells=16384, genes=None, normalize=None, output="dense",
                 cells=None, shuffle=True, seed=0, device="cuda", workers=3, threads=16, drop_last=False, epochs=1):
        self.files = [files] if isinstance(files, H5ad) else list(files)
        self.base = np.concatenate([[0], np.cumsum([f.n for f in self.files])])
        self.n_genes = self.files[0].n_genes
        self.batch_size, self.block_size, self.fetch_cells = batch_size, block_size, max(fetch_cells, block_size)
        self.normalize, self.output, self.shuffle, self.device = normalize, output, shuffle, device
        self.workers, self.threads, self.drop_last, self.epochs = workers, threads, drop_last, epochs
        self.rng = np.random.default_rng(seed)
        dts = {f.ds["data"]["dtype"] for f in self.files}
        if len(dts) != 1 or len({f.n_genes for f in self.files}) != 1:
            raise ValueError("files differ in value type or number of genes")
        self._vdtype = np.dtype(dts.pop())
        self._odtype = np.dtype(np.uint16 if self.n_genes <= 65536 else np.int32)
        self._slabs = None
        self.gene_cols = None
        if genes is not None:
            g = np.asarray(genes)
            if g.dtype.kind in "US":
                pos = {v: i for i, v in enumerate(self.files[0].var_names)}
                g = np.array([pos[v] for v in g])
            self.gene_cols = g.astype(np.int64)
        self.n_out = self.n_genes if self.gene_cols is None else len(self.gene_cols)
        # blocks: runs of adjacent cells inside one file, (file, first, last + 1)
        if cells is None:
            blocks = [np.stack([np.full(len(s), i), s, np.minimum(s + block_size, f.n)], 1)
                      for i, f in enumerate(self.files) for s in [np.arange(0, f.n, block_size)]]
        else:
            c = np.unique(np.asarray(cells, np.int64))
            fi = np.searchsorted(self.base, c, side="right") - 1
            loc = c - self.base[fi]
            brk = np.concatenate([[True], (np.diff(c) != 1) | (np.diff(fi) != 0)])
            run = np.cumsum(brk) - 1
            first = np.flatnonzero(brk)
            within = np.arange(len(c)) - first[run]
            start = np.concatenate([[True], brk[1:] | (within[1:] % block_size == 0)])
            s = np.flatnonzero(start)
            e = np.concatenate([s[1:], [len(c)]])
            blocks = [np.stack([fi[s], loc[s], loc[e - 1] + 1], 1)]
        self.blocks = np.concatenate(blocks)
        self.n_cells = int((self.blocks[:, 2] - self.blocks[:, 1]).sum())

    def __len__(self):
        return self.n_cells // self.batch_size if self.drop_last else -(-self.n_cells // self.batch_size)

    def _fetches(self):
        for _ in range(self.epochs):
            order = self.rng.permutation(len(self.blocks)) if self.shuffle else np.arange(len(self.blocks))
            size = (self.blocks[:, 2] - self.blocks[:, 1])[order]
            cut = np.searchsorted(np.cumsum(size), np.arange(self.fetch_cells, int(size.sum()), self.fetch_cells), side="left") + 1
            for part in np.split(order, cut):
                if len(part):
                    yield np.sort(part)

    def _prepare(self, ids, state):
        """Worker: read and inflate one fetch, pack its cells into a page-locked slab. Returns what the GPU step needs."""
        import torch
        blk = self.blocks[ids]
        if state.get("ring") is None:
            state["ring"] = lib().fr_ring(128)
            if not state["ring"]:
                raise OSError("io_uring is not available")
        parts, cells, nnz, total = [], [], [], 0
        for fi in np.unique(blk[:, 0]):
            m = blk[:, 0] == fi
            h = self.files[fi]
            p = h.plan(blk[m, 1], blk[m, 2])
            p["file"], p["dst"] = fi, _c(total + np.cumsum(p["len"]) - p["len"])
            total += int(p["len"].sum())
            c, z = h.cell_nnz(p["a"], p["b"])
            cells.append(c + self.base[fi]); nnz.append(z); parts.append(p)
        vsize, osize = self._vdtype.itemsize, self._odtype.itemsize
        idx_at = total * vsize + (-total * vsize) % 8
        need = idx_at + total * osize + 8
        slab = self._slabs.get()
        if slab is None or slab.numel() < need:
            slab = torch.empty(int(need * 1.25), dtype=torch.uint8)
            if self._pin:
                slab = slab.pin_memory()
        for p in parts:
            h = self.files[p["file"]]
            if state.get("buf") is None or len(state["buf"]) < p["nin"]:
                state["buf"] = _aligned(int(p["nin"] * 1.25))
            if state.get("raw") is None or len(state["raw"]) < p["nout"]:
                state["raw"] = _aligned(int(p["nout"] * 1.25))
            _fill(h, p, state["ring"], state["buf"], state["raw"].ctypes.data, self.threads)
            isize = np.dtype(h.ds["indices"]["dtype"]).itemsize
            vsrc, isrc = _c(p["start"]["data"] * vsize), _c(p["idx_at"] + p["start"]["indices"] * isize)
            ln = _c(p["len"])
            lib().fr_gather(len(ln), vsrc.ctypes.data, isrc.ctypes.data, ln.ctypes.data, p["dst"].ctypes.data, state["raw"].ctypes.data,
                            slab.data_ptr(), slab.data_ptr() + idx_at, vsize, isize, osize, self.threads)
        return {"slab": slab, "used": need, "idx_at": idx_at, "total": total, "cells": np.concatenate(cells), "nnz": np.concatenate(nnz)}

    def _work(self, it, lock, out):
        state = {}
        try:
            while not self._stop.is_set():
                with lock:
                    ids = next(it, None)
                if ids is None:
                    break
                out.put(self._prepare(ids, state))
        except BaseException as e:                          # hand the error to the consumer
            out.put(e)
        finally:
            if state.get("ring"):
                lib().fr_close_ring(state["ring"])
            out.put(None)

    def _decode(self, fetch):
        """GPU step: inflated chunks -> shuffled batches."""
        import torch
        dev = self.device
        slab = fetch["slab"][:fetch["used"]]
        slab = slab.to(dev) if self._pin else slab.clone()      # the slab goes back to the workers: never alias it
        self._slabs.put(fetch["slab"])
        total, at = fetch["total"], fetch["idx_at"]
        val = slab[:total * self._vdtype.itemsize].view(getattr(torch, self._vdtype.name)).float()
        col = slab[at:at + total * self._odtype.itemsize].view(getattr(torch, self._odtype.name)).long()
        del slab
        n = len(fetch["cells"])
        perm = self.rng.permutation(n) if self.shuffle else np.arange(n)      # cell i of the fetch goes to row perm[i]
        cells = np.empty(n, np.int64)
        cells[perm] = fetch["cells"]
        row = torch.repeat_interleave(torch.as_tensor(perm, device=dev), torch.as_tensor(fetch["nnz"], device=dev))
        if self.normalize is not None:
            depth = torch.zeros(n, device=dev).index_add_(0, row, val)
            val = torch.log1p(val / depth[row] * self.normalize)
        if self.gene_cols is not None:
            lut = torch.full((self.n_genes,), -1, dtype=torch.long, device=dev)
            lut[torch.as_tensor(self.gene_cols, device=dev)] = torch.arange(self.n_out, device=dev)
            col = lut[col]
            keep = col >= 0
            row, col, val = row[keep], col[keep], val[keep]
        row, order = torch.sort(row)
        col, val = col[order], val[order]
        B = self.batch_size
        edges = torch.searchsorted(row, torch.arange(0, n + B, B, device=dev)).tolist()
        for k in range(-(-n // B)):
            m = min(B, n - k * B)
            if m < B and self.drop_last:
                break
            s, e = edges[k], edges[k + 1]
            r = row[s:e] - k * B
            if self.output == "dense":
                x = torch.zeros((m, self.n_out), device=dev)
                x[r, col[s:e]] = val[s:e]
            else:
                crow = torch.zeros(m + 1, dtype=torch.long, device=dev)
                crow[1:] = torch.cumsum(torch.bincount(r, minlength=m), 0)
                x = torch.sparse_csr_tensor(crow, col[s:e], val[s:e], size=(m, self.n_out))
            ids = cells[k * B:k * B + m]
            fi = np.searchsorted(self.base, ids, side="right") - 1
            obs = {}
            for name in self.files[0].obs:
                v = np.empty(m, self.files[0].obs[name].dtype)
                for f in np.unique(fi):
                    v[fi == f] = self.files[f].obs[name][ids[fi == f] - self.base[f]]
                obs[name] = torch.as_tensor(v, device=dev) if v.dtype.kind in "iufb" else v
            yield x, obs, ids

    def __iter__(self):
        import torch
        self._pin = str(self.device).startswith("cuda") and torch.cuda.is_available()
        self._stop = threading.Event()
        if self._slabs is None or self._slabs.qsize() != self.workers + 1:      # page-locked slabs are kept between epochs
            self._slabs = queue.Queue()
            for _ in range(self.workers + 1):
                self._slabs.put(None)
        out = queue.Queue()
        it, lock = self._fetches(), threading.Lock()
        threads = [threading.Thread(target=self._work, args=(it, lock, out), daemon=True) for _ in range(self.workers)]
        for t in threads:
            t.start()
        live = len(threads)
        try:
            while live:
                item = out.get()
                if item is None:
                    live -= 1
                elif isinstance(item, BaseException):
                    raise item
                else:
                    yield from self._decode(item)
        finally:
            self._stop.set()
            if live:                                         # stopped early: the next epoch starts with fresh slabs
                for _ in range(self.workers + 1):
                    self._slabs.put(None)
                self._slabs = None
