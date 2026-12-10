#include <stdio.h>
#include <math.h>
extern int g_has_dotprod;
extern signed char q8_xq[];
extern void quantize_x_q8_0(const float *, long);
extern void matmul_q8_0_range(const signed char *, const signed char *, float *, long, long, long);
int main(void){
    long DIM=32, ROWS=4;
    static signed char W[4*32]; float x[32];
    for(long i=0;i<4*32;i++) W[i]=(i%3==0)?2:1;
    for(int i=0;i<32;i++) x[i]=(i%2)?2.0f:1.0f;
    quantize_x_q8_0(x, DIM);                 /* xq -> q8_xq global */
    float out_sd[4], out_ss[4];
    g_has_dotprod=1; matmul_q8_0_range(W,q8_xq,out_sd,DIM,0,ROWS);   /* SDOT path */
    g_has_dotprod=0; matmul_q8_0_range(W,q8_xq,out_ss,DIM,0,ROWS);   /* sshll path */
    int ok=1; for(int r=0;r<4;r++) if(out_sd[r]!=out_ss[r]) ok=0;
    printf("sdot-vs-sshll matmul %s (sd[0]=%f ss[0]=%f)\n", ok?"PASS":"FAIL", out_sd[0], out_ss[0]);
    return ok?0:1;
}
