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

/* Batched direct reads with io_uring: many (file offset, length) extents into one caller-owned buffer.
 *
 *   int fr_open(const char *path, int direct)              -> file descriptor (O_DIRECT when direct)
 *   void *fr_ring(unsigned depth)                          -> ring handle, or NULL
 *   long fr_read(void *ring, int fd, long n, const long *off, const long *len, const long *dst, char *buf)
 *        reads extent i (len[i] bytes at off[i]) to buf + dst[i]; returns bytes read, or -errno
 *   void fr_close_ring(void *ring)
 *
 * No liburing: io_uring_setup and io_uring_enter are called directly, plus mmap. One ring per reader thread. With O_DIRECT every offset,
 * length and destination must be a multiple of the device's logical block size (the store pads rows to 4,096 bytes).
 * Short reads are resubmitted. The call releases nothing and holds no lock: call it from Python through ctypes,
 * which drops the interpreter lock for the duration. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef struct {
    int fd;
    unsigned depth, *sq_head, *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_len, cq_len, sqe_len;
    long *left;                                   /* per in-flight slot: extent index */
} ring_t;

static int sys_setup(unsigned n, struct io_uring_params *p) { return (int)syscall(__NR_io_uring_setup, n, p); }
static int sys_enter(int fd, unsigned submit, unsigned wait, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, submit, wait, flags, NULL, 0);
}

int fr_open(const char *path, int direct) { return open(path, O_RDONLY | (direct ? O_DIRECT : 0)); }

void fr_close_ring(void *h) {
    ring_t *r = h;
    if (!r) return;
    if (r->sqes) munmap(r->sqes, r->sqe_len);
    if (r->cq_ptr && r->cq_ptr != r->sq_ptr) munmap(r->cq_ptr, r->cq_len);
    if (r->sq_ptr) munmap(r->sq_ptr, r->sq_len);
    if (r->fd >= 0) close(r->fd);
    free(r);
}

void *fr_ring(unsigned depth) {
    struct io_uring_params p;
    memset(&p, 0, sizeof p);
    ring_t *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->fd = sys_setup(depth, &p);
    if (r->fd < 0) { free(r); return NULL; }
    r->depth = p.sq_entries;
    r->sq_len = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_len = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) { if (r->cq_len > r->sq_len) r->sq_len = r->cq_len; r->cq_len = r->sq_len; }
    r->sq_ptr = mmap(0, r->sq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
    if (r->sq_ptr == MAP_FAILED) { r->sq_ptr = NULL; fr_close_ring(r); return NULL; }
    if (p.features & IORING_FEAT_SINGLE_MMAP) r->cq_ptr = r->sq_ptr;
    else {
        r->cq_ptr = mmap(0, r->cq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_CQ_RING);
        if (r->cq_ptr == MAP_FAILED) { r->cq_ptr = NULL; fr_close_ring(r); return NULL; }
    }
    r->sqe_len = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(0, r->sqe_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) { r->sqes = NULL; fr_close_ring(r); return NULL; }
    char *s = r->sq_ptr, *c = r->cq_ptr;
    r->sq_head = (unsigned *)(s + p.sq_off.head); r->sq_tail = (unsigned *)(s + p.sq_off.tail);
    r->sq_mask = (unsigned *)(s + p.sq_off.ring_mask); r->sq_array = (unsigned *)(s + p.sq_off.array);
    r->cq_head = (unsigned *)(c + p.cq_off.head); r->cq_tail = (unsigned *)(c + p.cq_off.tail);
    r->cq_mask = (unsigned *)(c + p.cq_off.ring_mask); r->cqes = (struct io_uring_cqe *)(c + p.cq_off.cqes);
    return r;
}

long fr_read(void *h, int fd, long n, const long *off, const long *len, const long *dst, char *buf) {
    ring_t *r = h;
    long next = 0, inflight = 0, total = 0, err = 0;
    long *done = calloc(n > 0 ? n : 1, sizeof(long));      /* bytes already read per extent */
    long *retry = malloc((n > 0 ? n : 1) * sizeof(long));  /* extents to resubmit after a short read */
    long nretry = 0;
    if (!done || !retry) { free(done); free(retry); return -ENOMEM; }
    while ((next < n || nretry || inflight) && !err) {
        unsigned tail = *r->sq_tail, queued = 0;
        while ((next < n || nretry) && inflight + queued < r->depth) {
            long i = nretry ? retry[--nretry] : next++;
            unsigned k = tail & *r->sq_mask;
            struct io_uring_sqe *e = &r->sqes[k];
            memset(e, 0, sizeof *e);
            e->opcode = IORING_OP_READ; e->fd = fd;
            e->addr = (unsigned long)(buf + dst[i] + done[i]);
            e->len = (unsigned)(len[i] - done[i]); e->off = (unsigned long long)(off[i] + done[i]);
            e->user_data = (unsigned long long)i;
            r->sq_array[k] = k; tail++; queued++;
        }
        atomic_store_explicit((_Atomic unsigned *)r->sq_tail, tail, memory_order_release);
        int rc = sys_enter(r->fd, queued, (inflight + queued) ? 1 : 0, IORING_ENTER_GETEVENTS);
        if (rc < 0) { if (errno == EINTR) continue; err = -errno; break; }
        inflight += queued;
        unsigned head = *r->cq_head, ctail = atomic_load_explicit((_Atomic unsigned *)r->cq_tail, memory_order_acquire);
        for (; head != ctail; head++) {
            struct io_uring_cqe *c = &r->cqes[head & *r->cq_mask];
            long i = (long)c->user_data;
            inflight--;
            if (c->res < 0) { if (c->res == -EAGAIN || c->res == -EINTR) retry[nretry++] = i; else err = c->res; continue; }
            done[i] += c->res; total += c->res;
            if (done[i] < len[i]) { if (c->res == 0) err = -EIO; else retry[nretry++] = i; }
        }
        atomic_store_explicit((_Atomic unsigned *)r->cq_head, head, memory_order_release);
    }
    while (inflight > 0) {                                  /* drain after an error, so the buffer is not written later */
        if (sys_enter(r->fd, 0, 1, IORING_ENTER_GETEVENTS) < 0 && errno != EINTR) break;
        unsigned head = *r->cq_head, ctail = atomic_load_explicit((_Atomic unsigned *)r->cq_tail, memory_order_acquire);
        for (; head != ctail; head++) inflight--;
        atomic_store_explicit((_Atomic unsigned *)r->cq_head, head, memory_order_release);
    }
    free(done); free(retry);
    return err ? err : total;
}
