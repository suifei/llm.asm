#include <stdio.h>
#include <math.h>
extern void matmul_q8_tiled(const signed char *, const signed char *, const float *,
                            const float *, float *, long, long, long);
int main(void) {
    long K = 64, rows = 3, B = 4;
    static signed char W[3*64], X[4*64];
    static float xs[4*2], ws[2], out[4*3];
    for (long i = 0; i < 3*64; i++) W[i] = (i%5)-2;
    for (long i = 0; i < 4*64; i++) X[i] = (i%7)-3;
    for (int b = 0; b < 4; b++) for (int k = 0; k < 2; k++) xs[b*2+k] = 0.1f*(k+1);
    ws[0]=0.2f; ws[1]=0.3f;
    matmul_q8_tiled(W, X, xs, ws, out, K, rows, B);
    int ok = 1;
    for (int b = 0; b < 4; b++) for (int r = 0; r < 3; r++) {
        float sum = 0;
        for (int blk = 0; blk < 2; blk++) {
            int d = 0;
            for (int j = 0; j < 32; j++) d += W[r*64 + blk*32 + j] * X[b*64 + blk*32 + j];
            sum += (float)d * ws[blk] * xs[b*2+blk];
        }
        if (fabsf(out[b*3+r] - sum) > 1e-4f) ok = 0;
    }
    printf("arm64 matmul_q8_tiled vs C ref %s (out0=%f)\n", ok?"PASS":"FAIL", out[0]);
    return ok?0:1;
}
