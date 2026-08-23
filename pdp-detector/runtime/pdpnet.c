#include "pdpnet.h"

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
 * Loop order is oc -> oy -> ic -> ox with the 3x3 taps unrolled.  Hoisting the
 * input-channel loop above the x loop lets the accumulator row stay in L1 while
 * each input row is streamed once per (oc, ic) pair; the vertical bounds are
 * resolved before the inner loop so no tap is ever branch-tested per pixel. */
void pdpnet_conv3x3(const pdpnet_layer *l, const float *src, float *dst,
                    uint32_t h, uint32_t w)
{
    const int d = (int)l->dilation;
    const size_t plane = (size_t)h * w;
    uint32_t oc, ic;
    int oy, ox, ky;

    for (oc = 0; oc < l->cout; ++oc) {
        float *out = dst + (size_t)oc * plane;
        const float bias = l->bias[oc];

        for (ox = 0; ox < (int)plane; ++ox) out[ox] = bias;

        for (ic = 0; ic < l->cin; ++ic) {
            const float *in = src + (size_t)ic * plane;
            const float *wt = l->weight +
                              ((size_t)oc * l->cin + ic) * 9u;

            for (oy = 0; oy < (int)h; ++oy) {
                float *o = out + (size_t)oy * w;

                for (ky = 0; ky < 3; ++ky) {
                    const int row = oy + (ky - 1) * d;
                    const float *ir;
                    float w0, w1, w2;
                    int x0, x1;

                    if (row < 0 || row >= (int)h) continue;
                    ir = in + (size_t)row * w;
                    w0 = wt[ky * 3 + 0];
                    w1 = wt[ky * 3 + 1];
                    w2 = wt[ky * 3 + 2];

                    /* Interior span where all three taps are in bounds, so the
                     * hot loop carries no per-pixel branches. */
                    x0 = d;
                    x1 = (int)w - d;
                    if (x0 > (int)w) x0 = (int)w;
                    if (x1 < x0) x1 = x0;

                    /* Left edge. */
                    for (ox = 0; ox < x0 && ox < (int)w; ++ox) {
                        float acc = o[ox];
                        if (ox - d >= 0)      acc += w0 * ir[ox - d];
                        acc += w1 * ir[ox];
                        if (ox + d < (int)w)  acc += w2 * ir[ox + d];
                        o[ox] = acc;
                    }

#ifdef PDPNET_NEON
                    {
                        const float32x4_t v0 = vdupq_n_f32(w0);
                        const float32x4_t v1 = vdupq_n_f32(w1);
                        const float32x4_t v2 = vdupq_n_f32(w2);
                        for (; ox + 3 < x1; ox += 4) {
                            float32x4_t a = vld1q_f32(o + ox);
                            a = vfmaq_f32(a, v0, vld1q_f32(ir + ox - d));
                            a = vfmaq_f32(a, v1, vld1q_f32(ir + ox));
                            a = vfmaq_f32(a, v2, vld1q_f32(ir + ox + d));
                            vst1q_f32(o + ox, a);
                        }
                    }
#endif
                    for (; ox < x1; ++ox)
                        o[ox] += w0 * ir[ox - d] + w1 * ir[ox] + w2 * ir[ox + d];

                    /* Right edge. */
                    for (; ox < (int)w; ++ox) {
                        float acc = o[ox];
                        if (ox - d >= 0)     acc += w0 * ir[ox - d];
                        acc += w1 * ir[ox];
                        if (ox + d < (int)w) acc += w2 * ir[ox + d];
                        o[ox] = acc;
                    }
                }
            }
        }

        if (l->relu) {
            size_t i;
            for (i = 0; i < plane; ++i)
                if (out[i] < 0.0f) out[i] = 0.0f;
        }
    }
}

void pdpnet_conv1x1(const pdpnet_layer *l, const float *src, float *dst,
                    uint32_t h, uint32_t w)
{
    const size_t plane = (size_t)h * w;
    uint32_t oc, ic;
    size_t i;

    for (oc = 0; oc < l->cout; ++oc) {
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

        if (l->ksize == 3)
            pdpnet_conv3x3(l, cur, dst, net->feat_h, net->feat_w);
        else
            pdpnet_conv1x1(l, cur, dst, net->feat_h, net->feat_w);

        if (i + 1 != net->n_layers) {
            tmp = cur; cur = nxt; nxt = tmp;
        }
    }
    return PDPNET_OK;
}
