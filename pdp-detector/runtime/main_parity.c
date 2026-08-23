/* Parity harness: run a blob over raw f32 inputs and dump raw f32 outputs.
 *
 *   pdpnet_parity <model.bin> <input.f32> <output.f32> [n_frames]
 *
 * Input file holds n_frames consecutive [in_channels][input_h][input_w]
 * frames; output holds n_frames consecutive [cout][feat_h][feat_w].  The
 * Python side compares against PyTorch -- see pdp/export/cli.py --verify.
 */
/* clock_gettime is POSIX, not ISO C99, and -std=c99 hides it. */
#define _POSIX_C_SOURCE 199309L

#include "pdpnet.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    pdpnet net;
    FILE *fi, *fo;
    float *in, *out;
    size_t in_elems, out_elems;
    long n_frames = 1, i;
    int n_threads = 1;
    int rc;
    double t0, t1, best = 1e30, total = 0.0;

    if (argc < 4) {
        fprintf(stderr,
                "usage: %s <model.bin> <input.f32> <output.f32> "
                "[n_frames] [n_threads]\n", argv[0]);
        return 2;
    }
    if (argc > 4) n_frames = strtol(argv[4], NULL, 10);
    if (n_frames < 1) n_frames = 1;
    if (argc > 5) n_threads = (int)strtol(argv[5], NULL, 10);
    if (n_threads < 1) n_threads = 1;

    rc = pdpnet_load(&net, argv[1]);
    if (rc != 0) {
        fprintf(stderr, "load failed: %s\n", pdpnet_strerror(rc));
        return 1;
    }

    in_elems = (size_t)net.in_channels * net.input_h * net.input_w;
    out_elems = pdpnet_output_elems(&net);

    fprintf(stderr, "model: %ux%u -> %u ch %ux%u, %u layers, downscale %u\n",
            net.input_h, net.input_w, net.layers[net.n_layers - 1].cout,
            net.feat_h, net.feat_w, net.n_layers, net.downscale);

    if (n_threads > 1 && pdpnet_set_threads(&net, n_threads) != 0) {
        fprintf(stderr, "warning: could not start %d threads\n", n_threads);
        n_threads = 1;
    }

    in = (float *)malloc(in_elems * sizeof(float));
    out = (float *)malloc(out_elems * sizeof(float));
    if (!in || !out) { fprintf(stderr, "oom\n"); return 1; }

    fi = fopen(argv[2], "rb");
    fo = fopen(argv[3], "wb");
    if (!fi || !fo) { fprintf(stderr, "cannot open io files\n"); return 1; }

    for (i = 0; i < n_frames; ++i) {
        if (fread(in, sizeof(float), in_elems, fi) != in_elems) {
            fprintf(stderr, "input truncated at frame %ld\n", i);
            return 1;
        }
        t0 = now_ms();
        rc = pdpnet_run(&net, in, out);
        t1 = now_ms();
        if (rc != 0) {
            fprintf(stderr, "run failed: %s\n", pdpnet_strerror(rc));
            return 1;
        }
        total += (t1 - t0);
        if (t1 - t0 < best) best = t1 - t0;
        if (fwrite(out, sizeof(float), out_elems, fo) != out_elems) {
            fprintf(stderr, "short write\n");
            return 1;
        }
    }

    fprintf(stderr, "%ld frames: mean %.3f ms, best %.3f ms (%d thread%s)\n",
            n_frames, total / (double)n_frames, best, n_threads,
            n_threads == 1 ? "" : "s");

    fclose(fi);
    fclose(fo);
    free(in);
    free(out);
    pdpnet_free(&net);
    return 0;
}
