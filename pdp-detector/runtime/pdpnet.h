/* PDPNet reference inference: FP32, NCHW, stride-1 dense convolutions.
 *
 * Target is a quad-core Cortex-A53 at 1.6 GHz with a ~5 ms budget across
 * four cores.  Two structural choices follow from that and are worth stating
 * up front, because both look wrong if you are used to server inference:
 *
 *  - Direct convolution, not im2col.  At 30x30 spatial the im2col buffer is
 *    a 9x blow-up of the activation for a GEMM whose M and N are far too
 *    small to amortise building it.  The packing cost alone exceeds the
 *    arithmetic it enables.
 *
 *  - Dense 3x3 rather than depthwise-separable.  The A53's NEON datapath is
 *    64 bits wide with a 2-cycle FMLA, so this model is memory bound long
 *    before it is FLOP bound.  Dense convolution reuses each loaded
 *    activation across every output channel; depthwise reuses it across
 *    none, and loses on wall clock despite winning on paper.
 */
#ifndef PDPNET_H
#define PDPNET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PDPNET_MAGIC "PDPN"
#define PDPNET_FORMAT_VERSION 1u
#define PDPNET_MAX_LAYERS 16

typedef struct {
    uint32_t cin, cout, ksize, dilation, pad, relu;
    const float *weight; /* [cout][cin][k][k] */
    const float *bias;   /* [cout] */
} pdpnet_layer;

#ifndef PDPNET_MAX_THREADS
#define PDPNET_MAX_THREADS 8
#endif

typedef struct pdpnet_pool pdpnet_pool;

typedef struct {
    uint32_t downscale, in_channels, input_h, input_w, feat_h, feat_w;
    uint32_t n_layers;
    pdpnet_layer layers[PDPNET_MAX_LAYERS];
    pdpnet_pool *pool;   /* NULL = run single-threaded */

    void *blob;       /* owned; layer pointers alias into it */
    size_t blob_size;
    float *scratch_a; /* owned ping-pong activation buffers */
    float *scratch_b;
    size_t scratch_elems;
} pdpnet;

/* Returns 0 on success, negative on error. */
int  pdpnet_load(pdpnet *net, const char *path);

/* Spin up `n` worker threads (1 = single-threaded).  The deployment budget is
 * stated across four cores, so this is what a benchmark has to exercise.
 * Work is split by output channel: each thread owns a disjoint set of output
 * planes, so there is no sharing inside a layer and only one barrier between
 * layers.  Call once after load; pdpnet_free tears the pool down. */
int  pdpnet_set_threads(pdpnet *net, int n);
int  pdpnet_load_mem(pdpnet *net, const void *data, size_t size);
void pdpnet_free(pdpnet *net);

/* input:  [in_channels][input_h][input_w]
 * output: [head_cout][feat_h][feat_w]   (3 x 30 x 30 by default)
 * Returns 0 on success. */
int pdpnet_run(pdpnet *net, const float *input, float *output);

size_t pdpnet_output_elems(const pdpnet *net);
const char *pdpnet_strerror(int code);

/* Exposed for testing. */
void pdpnet_space_to_depth(const float *src, float *dst, uint32_t c,
                           uint32_t h, uint32_t w, uint32_t r);
void pdpnet_conv3x3(const pdpnet_layer *l, const float *src, float *dst,
                    uint32_t h, uint32_t w);
void pdpnet_conv1x1(const pdpnet_layer *l, const float *src, float *dst,
                    uint32_t h, uint32_t w);

#ifdef __cplusplus
}
#endif
#endif /* PDPNET_H */
