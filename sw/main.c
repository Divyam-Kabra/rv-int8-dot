/* Bare-metal RV32IM int8 CNN inference.
 *
 * Built twice from this one file:
 *   default      : dot() is a plain scalar C loop      (baseline)
 *   -DUSE_CUSTOM : dot() uses the custom mac4.i8 instruction
 *
 * Everything else (im2col, requantization, pooling, control flow) is identical,
 * so the measured difference is purely the effect of the new instruction.
 * Instruction counts come from the minstret CSR; outputs go out over HTIF.
 */
#include <stdint.h>
#include "gen/model_data.h"
#include "gen/test_data.h"

#ifndef N_RUN            /* number of test images to run (default: all embedded) */
#define N_RUN N_TEST
#endif

typedef uint32_t __attribute__((may_alias, aligned(4))) u32a;

/* ------------------------------------------------------------ dot product */
#ifdef USE_CUSTOM
/* mac4.i8 rd, rs1, rs2 : custom-0 (0x0b), funct3=0, funct7=0
 * rd += sum_{i<4} int8(rs1[i]) * int8(rs2[i]) */
#define MAC4(acc, x, y) __asm__ volatile(".insn r 0x0b, 0, 0, %0, %1, %2" : "+r"(acc) : "r"(x), "r"(y))
static inline __attribute__((always_inline))
int32_t dot(const int8_t *a, const int8_t *b, int k, int32_t acc)
{
    const u32a *pa = (const u32a *)a, *pb = (const u32a *)b;
    int i = 0, w = k / 4;
#ifdef UNROLL4                      /* hand-unrolled: 4 mac4 per loop iteration */
    for (; i + 4 <= w; i += 4) {
        uint32_t a0 = pa[i], a1_ = pa[i + 1], a2_ = pa[i + 2], a3 = pa[i + 3];
        uint32_t b0 = pb[i], b1_ = pb[i + 1], b2_ = pb[i + 2], b3 = pb[i + 3];
        MAC4(acc, a0, b0); MAC4(acc, a1_, b1_); MAC4(acc, a2_, b2_); MAC4(acc, a3, b3);
    }
#endif
    for (; i < w; i++) MAC4(acc, pa[i], pb[i]);
    return acc;
}
#else
static inline __attribute__((always_inline))
int32_t dot(const int8_t *a, const int8_t *b, int k, int32_t acc)
{
    int i = 0;
#ifdef UNROLL4                      /* hand-unrolled: 4 MACs per loop iteration */
    for (; i + 4 <= k; i += 4)
        acc += (int32_t)a[i] * b[i] + (int32_t)a[i + 1] * b[i + 1]
             + (int32_t)a[i + 2] * b[i + 2] + (int32_t)a[i + 3] * b[i + 3];
#endif
    for (; i < k; i++)
        acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}
#endif

/* ------------------------------------------------------------ buffers */
static int8_t  p1[64 * 12]  __attribute__((aligned(4)));   /* conv1 im2col */
static int8_t  a1[64 * 8]   __attribute__((aligned(4)));   /* conv1 out    */
static int8_t  p2[36 * 72]  __attribute__((aligned(4)));   /* conv2 im2col */
static int8_t  a2[36 * 16]  __attribute__((aligned(4)));   /* conv2 out    */
static int8_t  feat[144]    __attribute__((aligned(4)));   /* pooled       */
static int32_t logits[10];
static const int8_t *img;

static inline int8_t requant(int32_t acc, int32_t m)
{
    int64_t r = ((int64_t)acc * m + (1 << (REQ_SHIFT - 1))) >> REQ_SHIFT;
    return r < 0 ? 0 : (r > 127 ? 127 : (int8_t)r);        /* ReLU + int8 clamp */
}

/* ------------------------------------------------------------ layers */
__attribute__((noinline)) static void im2col1(void)
{
    for (int oy = 0; oy < 8; oy++)
        for (int ox = 0; ox < 8; ox++) {
            int8_t *row = p1 + (oy * 8 + ox) * 12;
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++) {
                    int y = oy + ky - 1, x = ox + kx - 1;
                    row[ky * 3 + kx] = (y >= 0 && y < 8 && x >= 0 && x < 8) ? img[y * 8 + x] : 0;
                }
            row[9] = row[10] = row[11] = 0;
        }
}

__attribute__((noinline)) static void conv1(void)
{
    for (int pos = 0; pos < 64; pos++)
        for (int oc = 0; oc < 8; oc++) {
            int32_t acc = dot(p1 + pos * 12, w1 + oc * 12, 12, b1[oc]);
            a1[pos * 8 + oc] = requant(acc, m1[oc]);
        }
}

__attribute__((noinline)) static void im2col2(void)
{
    for (int oy = 0; oy < 6; oy++)
        for (int ox = 0; ox < 6; ox++)
            for (int ky = 0; ky < 3; ky++) {
                const u32a *s = (const u32a *)(a1 + ((oy + ky) * 8 + ox) * 8);  /* 3 px x 8 ch */
                u32a *d = (u32a *)(p2 + (oy * 6 + ox) * 72 + ky * 24);
                for (int i = 0; i < 6; i++) d[i] = s[i];
            }
}

__attribute__((noinline)) static void conv2(void)
{
    for (int pos = 0; pos < 36; pos++)
        for (int oc = 0; oc < 16; oc++) {
            int32_t acc = dot(p2 + pos * 72, w2 + oc * 72, 72, b2[oc]);
            a2[pos * 16 + oc] = requant(acc, m2[oc]);
        }
}

__attribute__((noinline)) static void pool(void)
{
    for (int py = 0; py < 3; py++)
        for (int px = 0; px < 3; px++)
            for (int c = 0; c < 16; c++) {
                int8_t v0 = a2[((2 * py) * 6 + 2 * px) * 16 + c];
                int8_t v1 = a2[((2 * py) * 6 + 2 * px + 1) * 16 + c];
                int8_t v2 = a2[((2 * py + 1) * 6 + 2 * px) * 16 + c];
                int8_t v3 = a2[((2 * py + 1) * 6 + 2 * px + 1) * 16 + c];
                int8_t m = v0 > v1 ? v0 : v1;
                int8_t n = v2 > v3 ? v2 : v3;
                feat[(py * 3 + px) * 16 + c] = m > n ? m : n;
            }
}

__attribute__((noinline)) static void fc(void)
{
    for (int oc = 0; oc < 10; oc++)
        logits[oc] = dot(feat, w3 + oc * 144, 144, b3[oc]);
}

/* ------------------------------------------------------------ HTIF output */
extern volatile uint64_t tohost, fromhost;
static char obuf[8192];
static int olen;

static void sys_write(const char *p, int n)
{
    volatile uint64_t mm[8] __attribute__((aligned(64)));
    mm[0] = 64; mm[1] = 1; mm[2] = (uintptr_t)p; mm[3] = (uint64_t)n;   /* SYS_write(1,p,n) */
    __asm__ volatile("fence" ::: "memory");
    tohost = (uintptr_t)mm;
    while (fromhost == 0) {}
    fromhost = 0;
    __asm__ volatile("fence" ::: "memory");
}
static void flush(void) { if (olen) { sys_write(obuf, olen); olen = 0; } }
static void putch(char c) { if (olen == (int)sizeof obuf) flush(); obuf[olen++] = c; }
static void putu(uint32_t v) { char t[12]; int n = 0; do { t[n++] = '0' + v % 10; v /= 10; } while (v); while (n) putch(t[--n]); }
static void puti(int32_t v) { if (v < 0) { putch('-'); putu(0u - (uint32_t)v); } else putu((uint32_t)v); }
static void puts_(const char *s) { while (*s) putch(*s++); }

static inline uint32_t instret(void)
{
    uint32_t x;
    __asm__ volatile("csrr %0, 0xb02" : "=r"(x));                    /* minstret */
    return x;
}

/* ------------------------------------------------------------ main */
int main(void)
{
    static const char *names[6] = {"im2col1", "conv1", "im2col2", "conv2", "pool", "fc"};
    uint32_t stage_total[6] = {0};
    uint32_t t[7];

    { uint32_t a = instret(); uint32_t b = instret(); t[0] = b - a; }
    const uint32_t ovh = t[0];                                       /* cost of one counter read */

    puts_("VARIANT "); puts_(
#ifdef USE_CUSTOM
        "custom"
#else
        "scalar"
#endif
    ); putch('\n');
    puts_("OVH "); putu(ovh); putch('\n');

    for (int n = 0; n < N_RUN; n++) {
        img = test_x + n * 64;
        t[0] = instret(); im2col1();
        t[1] = instret(); conv1();
        t[2] = instret(); im2col2();
        t[3] = instret(); conv2();
        t[4] = instret(); pool();
        t[5] = instret(); fc();
        t[6] = instret();
        uint32_t total = 0;
        for (int s = 0; s < 6; s++) { uint32_t d = t[s + 1] - t[s] - ovh; stage_total[s] += d; total += d; }

        int pred = 0;
        for (int i = 1; i < 10; i++) if (logits[i] > logits[pred]) pred = i;
        puts_("IMG "); putu(n); putch(' '); putu(test_y[n]); putch(' '); putu(pred); putch(' '); putu(total);
        for (int i = 0; i < 10; i++) { putch(' '); puti(logits[i]); }
        putch('\n');
    }
    for (int s = 0; s < 6; s++) { puts_("STAGE "); puts_(names[s]); putch(' '); putu(stage_total[s]); putch('\n'); }
    puts_("DONE\n");
    flush();
    return 0;
}
