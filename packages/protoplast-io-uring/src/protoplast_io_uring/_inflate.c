/*
 *   Copyright 2026 DataXight, Inc.
 *
 *   Licensed under the Apache License, Version 2.0 (the "License");
 *   you may not use this file except in compliance with the License.
 *   You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 *   Unless required by applicable law or agreed to in writing, software
 *   distributed under the License is distributed on an "AS IS" BASIS,
 *   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *   See the License for the specific language governing permissions and
 *   limitations under the License.
 */

/* Inflate many zlib streams (HDF5 gzip chunks) at once, each to its own place in one caller-owned buffer.
 *
 *   long fr_inflate(long n, const long *src, const long *slen, const long *dst, const long *dlen,
 *                   const char *in, char *out, int threads)
 *        stream i is slen[i] bytes at in + src[i] and must inflate to exactly dlen[i] bytes at out + dst[i];
 *        returns the number of streams that failed (0 = all good)
 *   int fr_inflate_backend(void)   -> 1 when built with libdeflate, 0 for zlib
 *   void fr_gather(long n, const long *vsrc, const long *isrc, const long *len, const long *dst, const char *in,
 *                  char *vout, char *iout, int vsize, int isize, int osize, int threads)
 *        run i is len[i] values of vsize bytes at in + vsrc[i] and len[i] column numbers of isize bytes (4 or 8) at
 *        in + isrc[i]; copies the values to vout + dst[i] * vsize and the columns, narrowed to osize bytes (2 or 4),
 *        to iout + dst[i] * osize. This packs the wanted cells of the inflated chunks into what goes to the GPU.
 *
 * Threads take streams from a shared counter. Built with -DHAVE_LIBDEFLATE when libdeflate is installed (about
 * 2.3x faster per thread than zlib); its three prototypes are declared here so that its header is not needed. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <zlib.h>

#ifdef HAVE_LIBDEFLATE
struct libdeflate_decompressor;
struct libdeflate_decompressor *libdeflate_alloc_decompressor(void);
void libdeflate_free_decompressor(struct libdeflate_decompressor *);
int libdeflate_zlib_decompress(struct libdeflate_decompressor *, const void *, size_t, void *, size_t, size_t *);
int fr_inflate_backend(void) { return 1; }
#else
int fr_inflate_backend(void) { return 0; }
#endif

typedef struct { long n; const long *src, *slen, *dst, *dlen; const char *in; char *out; atomic_long next, bad; } job_t;

static void *work(void *p) {
    job_t *j = p;
#ifdef HAVE_LIBDEFLATE
    struct libdeflate_decompressor *dc = libdeflate_alloc_decompressor();
#endif
    for (;;) {
        long i = atomic_fetch_add(&j->next, 1);
        if (i >= j->n) break;
#ifdef HAVE_LIBDEFLATE
        size_t got = 0;
        if (!dc || libdeflate_zlib_decompress(dc, j->in + j->src[i], j->slen[i], j->out + j->dst[i], j->dlen[i], &got)
            || got != (size_t)j->dlen[i]) atomic_fetch_add(&j->bad, 1);
#else
        uLongf got = (uLongf)j->dlen[i];
        if (uncompress((Bytef *)j->out + j->dst[i], &got, (const Bytef *)j->in + j->src[i], (uLong)j->slen[i]) != Z_OK
            || got != (uLongf)j->dlen[i]) atomic_fetch_add(&j->bad, 1);
#endif
    }
#ifdef HAVE_LIBDEFLATE
    if (dc) libdeflate_free_decompressor(dc);
#endif
    return 0;
}

long fr_inflate(long n, const long *src, const long *slen, const long *dst, const long *dlen, const char *in, char *out, int threads) {
    job_t j = {n, src, slen, dst, dlen, in, out, 0, 0};
    pthread_t t[256];
    int made = 0;
    if (threads > 256) threads = 256;
    if (threads > n) threads = (int)n;
    for (int k = 1; k < threads; k++) if (pthread_create(&t[made], 0, work, &j) == 0) made++;
    work(&j);                                         /* the calling thread works too */
    for (int k = 0; k < made; k++) pthread_join(t[k], 0);
    return j.bad;
}

typedef struct { long n; const long *vsrc, *isrc, *len, *dst; const char *in; char *vout, *iout; int vsize, isize, osize; atomic_long next; } gather_t;

static void *gather(void *p) {
    gather_t *g = p;
    for (;;) {
        long i = atomic_fetch_add(&g->next, 1);
        if (i >= g->n) break;
        long n = g->len[i];
        memcpy(g->vout + g->dst[i] * g->vsize, g->in + g->vsrc[i], (size_t)n * g->vsize);
        const char *src = g->in + g->isrc[i];
        char *out = g->iout + g->dst[i] * g->osize;
        if (g->isize == g->osize) memcpy(out, src, (size_t)n * g->osize);
        else if (g->isize == 8 && g->osize == 2) for (long k = 0; k < n; k++) ((uint16_t *)out)[k] = (uint16_t)((const int64_t *)src)[k];
        else if (g->isize == 8 && g->osize == 4) for (long k = 0; k < n; k++) ((int32_t *)out)[k] = (int32_t)((const int64_t *)src)[k];
        else if (g->isize == 4 && g->osize == 2) for (long k = 0; k < n; k++) ((uint16_t *)out)[k] = (uint16_t)((const int32_t *)src)[k];
    }
    return 0;
}

void fr_gather(long n, const long *vsrc, const long *isrc, const long *len, const long *dst, const char *in,
               char *vout, char *iout, int vsize, int isize, int osize, int threads) {
    gather_t g = {n, vsrc, isrc, len, dst, in, vout, iout, vsize, isize, osize, 0};
    pthread_t t[256];
    int made = 0;
    if (threads > 256) threads = 256;
    if (threads > n) threads = (int)n;
    for (int k = 1; k < threads; k++) if (pthread_create(&t[made], 0, gather, &g) == 0) made++;
    gather(&g);
    for (int k = 0; k < made; k++) pthread_join(t[k], 0);
}
