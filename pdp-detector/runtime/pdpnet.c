#include "pdpnet.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PDPNET_NEON 1
#endif

enum {
    PDPNET_OK = 0,
    PDPNET_E_IO = -1,
    PDPNET_E_MAGIC = -2,
    PDPNET_E_VERSION = -3,
    PDPNET_E_TRUNC = -4,
    PDPNET_E_LAYERS = -5,
    PDPNET_E_SHAPE = -6,
    PDPNET_E_MEM = -7
};

const char *pdpnet_strerror(int code)
{
    switch (code) {
    case PDPNET_OK:        return "ok";
    case PDPNET_E_IO:      return "cannot read blob";
    case PDPNET_E_MAGIC:   return "bad magic (not a PDPN blob)";
    case PDPNET_E_VERSION: return "unsupported blob format version";
    case PDPNET_E_TRUNC:   return "blob truncated";
    case PDPNET_E_LAYERS:  return "too many layers";
    case PDPNET_E_SHAPE:   return "unsupported layer shape";
    case PDPNET_E_MEM:     return "out of memory";
    default:               return "unknown error";
    }
}

static uint32_t rd_u32(const uint8_t *p) /* blob is little-endian */
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

int pdpnet_load_mem(pdpnet *net, const void *data, size_t size)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0;
    uint32_t i;

    memset(net, 0, sizeof(*net));
    if (size < 4 + 8 * 4) return PDPNET_E_TRUNC;
    if (memcmp(p, PDPNET_MAGIC, 4) != 0) return PDPNET_E_MAGIC;
    off = 4;
    if (rd_u32(p + off) != PDPNET_FORMAT_VERSION) return PDPNET_E_VERSION;
    off += 4;

    net->downscale   = rd_u32(p + off); off += 4;
    net->in_channels = rd_u32(p + off); off += 4;
    net->input_h     = rd_u32(p + off); off += 4;
    net->input_w     = rd_u32(p + off); off += 4;
    net->feat_h      = rd_u32(p + off); off += 4;
    net->feat_w      = rd_u32(p + off); off += 4;
    net->n_layers    = rd_u32(p + off); off += 4;

    if (net->n_layers == 0 || net->n_layers > PDPNET_MAX_LAYERS)
        return PDPNET_E_LAYERS;
    if (net->downscale == 0 || net->feat_h == 0 || net->feat_w == 0 ||
        net->in_channels == 0 || net->input_h == 0 || net->input_w == 0)
        return PDPNET_E_SHAPE;

    /* The blob declares both the input size and the feature-map size, and
     * space_to_depth derives its own output extent from input/downscale.  If
     * those disagree, every convolution afterwards indexes a buffer sized for
     * one shape using strides from another.  Check rather than trust: a blob
     * is a file, and files can be truncated, stale, or from another build. */
    if (net->input_h % net->downscale || net->input_w % net->downscale ||
        net->input_h / net->downscale != net->feat_h ||
        net->input_w / net->downscale != net->feat_w)
        return PDPNET_E_SHAPE;

    net->blob = malloc(size);
    if (!net->blob) return PDPNET_E_MEM;
    memcpy(net->blob, data, size);
    net->blob_size = size;
    p = (const uint8_t *)net->blob;

    for (i = 0; i < net->n_layers; ++i) {
        pdpnet_layer *l = &net->layers[i];
        size_t nw, nb;

        if (off + 6 * 4 > size) { pdpnet_free(net); return PDPNET_E_TRUNC; }
        l->cin      = rd_u32(p + off); off += 4;
        l->cout     = rd_u32(p + off); off += 4;
        l->ksize    = rd_u32(p + off); off += 4;
        l->dilation = rd_u32(p + off); off += 4;
        l->pad      = rd_u32(p + off); off += 4;
        l->relu     = rd_u32(p + off); off += 4;

        if (l->cin == 0 || l->cout == 0 ||
            (l->ksize != 3 && l->ksize != 1)) {
            pdpnet_free(net);
            return PDPNET_E_SHAPE;
        }
        /* Every layer is 'same'-padded and stride 1, which for a 3x3 means
         * pad == dilation.  Anything else would silently change the output
         * geometry, so refuse it here rather than produce a wrong answer. */
        if (l->ksize == 3 && l->pad != l->dilation) {
            pdpnet_free(net);
            return PDPNET_E_SHAPE;
        }
        if (l->ksize == 1 && l->pad != 0) {
            pdpnet_free(net);
            return PDPNET_E_SHAPE;
        }

        nw = (size_t)l->cout * l->cin * l->ksize * l->ksize * sizeof(float);
        nb = (size_t)l->cout * sizeof(float);
        if (off + nw + nb > size) { pdpnet_free(net); return PDPNET_E_TRUNC; }

        /* Weights are read as float through pointers into the blob, so the
         * offsets must be float-aligned.  The format keeps them so by
         * construction (every field is 4 bytes), but a hand-edited or
         * mis-generated blob would otherwise be undefined behaviour rather
         * than an error. */
        if (off % sizeof(float)) { pdpnet_free(net); return PDPNET_E_SHAPE; }

        /* The first layer consumes the space-to-depth output, so its input
         * channel count is pinned by the header. */
        if (i == 0 &&
            l->cin != net->in_channels * net->downscale * net->downscale) {
            pdpnet_free(net);
            return PDPNET_E_SHAPE;
        }
        if (i > 0 && l->cin != net->layers[i - 1].cout) {
            pdpnet_free(net);
            return PDPNET_E_SHAPE;
        }

        /* Alias into the owned copy: no per-layer allocation, and the weights
         * stay in one contiguous region so the prefetcher sees a linear walk. */
        l->weight = (const float *)(p + off); off += nw;
        l->bias   = (const float *)(p + off); off += nb;
    }

    {   /* Ping-pong buffers sized for the widest activation. */
        size_t max_c = net->in_channels * net->downscale * net->downscale;
        for (i = 0; i < net->n_layers; ++i)
            if (net->layers[i].cout > max_c) max_c = net->layers[i].cout;
        net->scratch_elems = max_c * (size_t)net->feat_h * net->feat_w;
        net->scratch_a = (float *)malloc(net->scratch_elems * sizeof(float));
        net->scratch_b = (float *)malloc(net->scratch_elems * sizeof(float));
        if (!net->scratch_a || !net->scratch_b) {
            pdpnet_free(net);
            return PDPNET_E_MEM;
        }
    }
    return PDPNET_OK;
}

int pdpnet_load(pdpnet *net, const char *path)
{
    FILE *f = fopen(path, "rb");
    long size;
    void *data;
    int rc;

    memset(net, 0, sizeof(*net));
    if (!f) return PDPNET_E_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return PDPNET_E_IO; }
    size = ftell(f);
    if (size <= 0) { fclose(f); return PDPNET_E_IO; }
    rewind(f);

    data = malloc((size_t)size);
    if (!data) { fclose(f); return PDPNET_E_MEM; }
    if (fread(data, 1, (size_t)size, f) != (size_t)size) {
        free(data); fclose(f); return PDPNET_E_IO;
    }
    fclose(f);

    rc = pdpnet_load_mem(net, data, (size_t)size);
    free(data);
    return rc;
}

void pdpnet_free(pdpnet *net)
{
    if (!net) return;
    pdpnet_set_threads(net, 1);
    free(net->blob);
    free(net->scratch_a);
    free(net->scratch_b);
    memset(net, 0, sizeof(*net));
}

size_t pdpnet_output_elems(const pdpnet *net)
{
    if (!net || net->n_layers == 0) return 0;
    return (size_t)net->layers[net->n_layers - 1].cout * net->feat_h * net->feat_w;
}

/* out[c*r^2 + dy*r + dx][h][w] = in[c][h*r+dy][w*r+dx]
 * Matches torch.nn.functional.pixel_unshuffle exactly; the channel order is
 * load-bearing because the first convolution's weights are laid out for it. */
void pdpnet_space_to_depth(const float *src, float *dst, uint32_t c,
                           uint32_t h, uint32_t w, uint32_t r)
{
    const uint32_t oh = h / r, ow = w / r;
    uint32_t ci, dy, dx, y, x;

    for (ci = 0; ci < c; ++ci) {
        for (dy = 0; dy < r; ++dy) {
            for (dx = 0; dx < r; ++dx) {
                const uint32_t oc = ci * r * r + dy * r + dx;
                float *o = dst + (size_t)oc * oh * ow;
                for (y = 0; y < oh; ++y) {
                    const float *s = src + (size_t)ci * h * w +
                                     (size_t)(y * r + dy) * w + dx;
                    for (x = 0; x < ow; ++x)
                        o[(size_t)y * ow + x] = s[(size_t)x * r];
                }
            }
        }
    }
}

/* 3x3 'same' convolution with dilation, stride 1.
 *
 * Loop order and blocking are the whole story here.  The obvious ordering --
 * accumulate straight into the destination plane, one input channel at a time
 * -- makes the output tensor the hot data: for cin=cout=48 it reads and writes
 * a 30x30 plane 48*48*3 times, about 50 MB of traffic for 18 MMAC of work.
 * That is an arithmetic intensity of well under one MAC per byte, and on any
 * machine it means the convolution runs at memory speed, not FLOP speed.
 *
 * Instead:
 *
 *   - Accumulate one output ROW at a time in a small stack buffer.  A row is
 *     `w` floats (120 bytes at 30 wide), so it stays in L1 across the entire
 *     input-channel loop and the destination plane is written exactly once.
 *
 *   - Block output channels by OC_BLOCK.  Every input value loaded is then
 *     used by OC_BLOCK output channels before being evicted, cutting input
 *     traffic by the same factor.
 *
 *   - Keep `ox` innermost and contiguous over the interior span, where all
 *     three taps are in bounds, so the compiler vectorises it cleanly and no
 *     tap is branch-tested per pixel.  Edges are handled separately.
 */
#define PDPNET_OC_BLOCK 4
#define PDPNET_MAX_W 512

static void pdpnet_conv3x3_range(const pdpnet_layer *l, const float *src,
                                 float *dst, uint32_t h, uint32_t w,
                                 uint32_t oc_begin, uint32_t oc_end)
{
    const int d = (int)l->dilation;
    const size_t plane = (size_t)h * w;
    const int iw = (int)w;
    float acc[PDPNET_OC_BLOCK][PDPNET_MAX_W];
    uint32_t oc0, ic;
    int oy, ox, ky, j;

    /* Interior span where every tap is in bounds. */
    int x0 = d < iw ? d : iw;
    int x1 = iw - d > 0 ? iw - d : 0;
    if (x1 < x0) x1 = x0;

    if (iw > PDPNET_MAX_W) {          /* refuse rather than smash the stack */
        return;
    }

    for (oc0 = oc_begin; oc0 < oc_end; oc0 += PDPNET_OC_BLOCK) {
        const uint32_t ocb = (oc_end - oc0) < PDPNET_OC_BLOCK
                             ? (oc_end - oc0) : PDPNET_OC_BLOCK;

        for (oy = 0; oy < (int)h; ++oy) {
            for (j = 0; j < (int)ocb; ++j) {
                const float b = l->bias[oc0 + j];
                for (ox = 0; ox < iw; ++ox) acc[j][ox] = b;
            }

            for (ic = 0; ic < l->cin; ++ic) {
                const float *in = src + (size_t)ic * plane;

                for (ky = 0; ky < 3; ++ky) {
                    const int row = oy + (ky - 1) * d;
                    const float *ir;
                    if (row < 0 || row >= (int)h) continue;
                    ir = in + (size_t)row * iw;

                    for (j = 0; j < (int)ocb; ++j) {
                        const float *wt = l->weight +
                            ((size_t)(oc0 + j) * l->cin + ic) * 9u + ky * 3;
                        const float w0 = wt[0], w1 = wt[1], w2 = wt[2];
                        float *a = acc[j];

                        for (ox = 0; ox < x0; ++ox) {
                            float v = a[ox] + w1 * ir[ox];
                            if (ox - d >= 0) v += w0 * ir[ox - d];
                            if (ox + d < iw) v += w2 * ir[ox + d];
                            a[ox] = v;
                        }
#ifdef PDPNET_NEON
                        {
                            const float32x4_t v0 = vdupq_n_f32(w0);
                            const float32x4_t v1 = vdupq_n_f32(w1);
                            const float32x4_t v2 = vdupq_n_f32(w2);
                            for (ox = x0; ox + 3 < x1; ox += 4) {
                                float32x4_t t = vld1q_f32(a + ox);
                                t = vfmaq_f32(t, v0, vld1q_f32(ir + ox - d));
                                t = vfmaq_f32(t, v1, vld1q_f32(ir + ox));
                                t = vfmaq_f32(t, v2, vld1q_f32(ir + ox + d));
                                vst1q_f32(a + ox, t);
                            }
                        }
#else
                        ox = x0;
#endif
                        for (; ox < x1; ++ox)
                            a[ox] += w0 * ir[ox - d] + w1 * ir[ox]
                                   + w2 * ir[ox + d];

                        for (; ox < iw; ++ox) {
                            float v = a[ox] + w1 * ir[ox];
                            if (ox - d >= 0) v += w0 * ir[ox - d];
                            if (ox + d < iw) v += w2 * ir[ox + d];
                            a[ox] = v;
                        }
                    }
                }
            }

            for (j = 0; j < (int)ocb; ++j) {
                float *o = dst + (size_t)(oc0 + j) * plane + (size_t)oy * iw;
                if (l->relu) {
                    for (ox = 0; ox < iw; ++ox)
                        o[ox] = acc[j][ox] > 0.0f ? acc[j][ox] : 0.0f;
                } else {
                    for (ox = 0; ox < iw; ++ox) o[ox] = acc[j][ox];
                }
            }
        }
    }
}

static void pdpnet_conv1x1_range(const pdpnet_layer *l, const float *src,
                                 float *dst, uint32_t h, uint32_t w,
                                 uint32_t oc_begin, uint32_t oc_end)
{
    const size_t plane = (size_t)h * w;
    uint32_t oc, ic;
    size_t i;

    for (oc = oc_begin; oc < oc_end; ++oc) {
        float *out = dst + (size_t)oc * plane;
        const float bias = l->bias[oc];
        for (i = 0; i < plane; ++i) out[i] = bias;

        for (ic = 0; ic < l->cin; ++ic) {
            const float *in = src + (size_t)ic * plane;
            const float wv = l->weight[(size_t)oc * l->cin + ic];
#ifdef PDPNET_NEON
            const float32x4_t vw = vdupq_n_f32(wv);
            for (i = 0; i + 3 < plane; i += 4)
                vst1q_f32(out + i,
                          vfmaq_f32(vld1q_f32(out + i), vw, vld1q_f32(in + i)));
            for (; i < plane; ++i) out[i] += wv * in[i];
#else
            for (i = 0; i < plane; ++i) out[i] += wv * in[i];
#endif
        }
        if (l->relu) {
            for (i = 0; i < plane; ++i)
                if (out[i] < 0.0f) out[i] = 0.0f;
        }
    }
}

void pdpnet_conv3x3(const pdpnet_layer *l, const float *src, float *dst,
                    uint32_t h, uint32_t w)
{
    pdpnet_conv3x3_range(l, src, dst, h, w, 0, l->cout);
}

void pdpnet_conv1x1(const pdpnet_layer *l, const float *src, float *dst,
                    uint32_t h, uint32_t w)
{
    pdpnet_conv1x1_range(l, src, dst, h, w, 0, l->cout);
}

static void pdpnet_conv_range(const pdpnet_layer *l, const float *src,
                              float *dst, uint32_t h, uint32_t w,
                              uint32_t oc_begin, uint32_t oc_end)
{
    if (l->ksize == 3)
        pdpnet_conv3x3_range(l, src, dst, h, w, oc_begin, oc_end);
    else
        pdpnet_conv1x1_range(l, src, dst, h, w, oc_begin, oc_end);
}

/* ---------------------------------------------------------------- threads
 *
 * Split by output channel rather than by image rows.  Rows would need a halo
 * above and below each strip, and at 30x30 with dilation up to 8 the halo is
 * most of the tensor; channels partition with no overlap at all, and cout
 * (32-48) divides sensibly over four cores.
 */

typedef struct {
    const pdpnet_layer *layer;
    const float *src;
    float *dst;
    uint32_t h, w, oc_begin, oc_end;
    int ready;                 /* 1 = this slot has work its owner has not taken */
} pdpnet_job;

struct pdpnet_pool {
    pthread_t threads[PDPNET_MAX_THREADS];
    pthread_mutex_t mutex;
    pthread_cond_t work_ready, work_done;
    pdpnet_job jobs[PDPNET_MAX_THREADS];
    int n_threads, n_pending, shutdown;
};

typedef struct { pdpnet_pool *pool; int id; } pdpnet_worker_arg;

static void *pdpnet_worker(void *arg)
{
    pdpnet_worker_arg *wa = (pdpnet_worker_arg *)arg;
    pdpnet_pool *p = wa->pool;
    int id = wa->id;

    free(wa);

    /* Each worker waits on its OWN slot flag.  An earlier version had workers
     * latch a shared generation counter at start-up and wait for it to
     * change; that races with dispatch -- a worker not yet scheduled when the
     * first job was posted would record that generation as already seen, skip
     * the job, and the main thread would wait forever for n_pending to reach
     * zero.  A per-slot flag has no start-up state to get wrong: whenever the
     * worker is finally scheduled, the flag is either already set or not yet,
     * and both are handled by the same predicate.
     */
    for (;;) {
        pdpnet_job job;

        pthread_mutex_lock(&p->mutex);
        while (!p->shutdown && !p->jobs[id].ready)
            pthread_cond_wait(&p->work_ready, &p->mutex);
        if (p->shutdown) { pthread_mutex_unlock(&p->mutex); return NULL; }
        job = p->jobs[id];
        p->jobs[id].ready = 0;
        pthread_mutex_unlock(&p->mutex);

        if (job.oc_end > job.oc_begin)
            pdpnet_conv_range(job.layer, job.src, job.dst, job.h, job.w,
                              job.oc_begin, job.oc_end);

        pthread_mutex_lock(&p->mutex);
        if (--p->n_pending == 0) pthread_cond_signal(&p->work_done);
        pthread_mutex_unlock(&p->mutex);
    }
}

int pdpnet_set_threads(pdpnet *net, int n)
{
    pdpnet_pool *p;
    int i;

    if (!net) return PDPNET_E_SHAPE;
    if (net->pool) {
        pdpnet_pool *old = net->pool;
        pthread_mutex_lock(&old->mutex);
        old->shutdown = 1;
        pthread_cond_broadcast(&old->work_ready);
        pthread_mutex_unlock(&old->mutex);
        for (i = 1; i < old->n_threads; ++i)
            pthread_join(old->threads[i], NULL);
        pthread_mutex_destroy(&old->mutex);
        pthread_cond_destroy(&old->work_ready);
        pthread_cond_destroy(&old->work_done);
        free(old);
        net->pool = NULL;
    }
    if (n <= 1) return PDPNET_OK;
    if (n > PDPNET_MAX_THREADS) n = PDPNET_MAX_THREADS;

    p = (pdpnet_pool *)calloc(1, sizeof(*p));
    if (!p) return PDPNET_E_MEM;
    p->n_threads = n;
    pthread_mutex_init(&p->mutex, NULL);
    pthread_cond_init(&p->work_ready, NULL);
    pthread_cond_init(&p->work_done, NULL);
    for (i = 1; i < n; ++i) {
        pdpnet_worker_arg *wa = (pdpnet_worker_arg *)malloc(sizeof(*wa));
        if (!wa) { p->n_threads = i; break; }
        wa->pool = p; wa->id = i;
        if (pthread_create(&p->threads[i], NULL, pdpnet_worker, wa) != 0) {
            free(wa);
            p->n_threads = i;
            break;
        }
    }
    net->pool = p;
    return PDPNET_OK;
}

static void pdpnet_layer_run(pdpnet *net, const pdpnet_layer *l,
                             const float *src, float *dst)
{
    pdpnet_pool *p = net->pool;
    uint32_t per, i;

    if (!p || p->n_threads <= 1 || l->cout < (uint32_t)p->n_threads * 2) {
        pdpnet_conv_range(l, src, dst, net->feat_h, net->feat_w, 0, l->cout);
        return;
    }

    /* Round the split up to whole OC_BLOCK groups so no thread is handed a
     * ragged block and the blocked kernel stays on its fast path. */
    per = (l->cout + (uint32_t)p->n_threads - 1) / (uint32_t)p->n_threads;
    per = ((per + PDPNET_OC_BLOCK - 1) / PDPNET_OC_BLOCK) * PDPNET_OC_BLOCK;

    pthread_mutex_lock(&p->mutex);
    for (i = 0; i < (uint32_t)p->n_threads; ++i) {
        uint32_t b = i * per, e = b + per;
        if (b > l->cout) b = l->cout;
        if (e > l->cout) e = l->cout;
        p->jobs[i].layer = l; p->jobs[i].src = src; p->jobs[i].dst = dst;
        p->jobs[i].h = net->feat_h; p->jobs[i].w = net->feat_w;
        p->jobs[i].oc_begin = b; p->jobs[i].oc_end = e;
        p->jobs[i].ready = (i > 0);      /* slot 0 belongs to the caller */
    }
    p->n_pending = p->n_threads - 1;
    pthread_cond_broadcast(&p->work_ready);
    pthread_mutex_unlock(&p->mutex);

    /* The calling thread takes slot 0 rather than idling. */
    if (p->jobs[0].oc_end > p->jobs[0].oc_begin)
        pdpnet_conv_range(l, src, dst, net->feat_h, net->feat_w,
                          p->jobs[0].oc_begin, p->jobs[0].oc_end);

    pthread_mutex_lock(&p->mutex);
    while (p->n_pending > 0) pthread_cond_wait(&p->work_done, &p->mutex);
    pthread_mutex_unlock(&p->mutex);
}

int pdpnet_run(pdpnet *net, const float *input, float *output)
{
    float *cur, *nxt, *tmp;
    uint32_t i;

    if (!net || !net->blob || net->n_layers == 0) return PDPNET_E_SHAPE;

    cur = net->scratch_a;
    nxt = net->scratch_b;

    pdpnet_space_to_depth(input, cur, net->in_channels,
                          net->input_h, net->input_w, net->downscale);

    for (i = 0; i < net->n_layers; ++i) {
        const pdpnet_layer *l = &net->layers[i];
        float *dst = (i + 1 == net->n_layers) ? output : nxt;

        pdpnet_layer_run(net, l, cur, dst);

        if (i + 1 != net->n_layers) {
            tmp = cur; cur = nxt; nxt = tmp;
        }
    }
    return PDPNET_OK;
}
