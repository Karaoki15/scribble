/* Scribble: a language whose programs are ten pen strokes.
 *
 *   cc -O2 -std=c11 -ffp-contract=off scribble.c -lm -o scribble
 *   ./scribble program < images     (28 x 28 grey bytes each; one answer per line)
 *
 * A program of n bytes is one big-endian integer. Its ten lowest digits in base
 * floor(256^(n/10)) number ten random-looking pen strokes. Stroke k is "class k".
 * An image gets the class of the stroke it looks most like.
 *
 * There is no trained data in this file, and nothing in it depends on which class
 * is which. The similarity metric is estimated from this program's own scribbles.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.h" /* analytic settings, listed one by one */

#define DIM (SEG + 1)
#define PI 3.14159265358979323846
enum { N = 28, R = 24, PTS = 40, NF = G1 * G1 * K1 + G2 * G2 * K2 + 5 * GC * GC };
typedef double Img[N][N];

static double clip(double x, double a, double b) { return x < a ? a : x > b ? b : x; }

/* SplitMix64 and Box-Muller: fixed seed 0, never searched. */
static uint64_t state = 0;
static double uniform(void) {
    uint64_t z = (state += 0x9E3779B97F4A7C15u);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}
static double normal(void) {
    double r = sqrt(-2 * log(1 - uniform()));
    return r * cos(2 * PI * uniform());
}

/* A pen that starts in direction u[0] and turns at SEG constant rates. */
static void draw(const double *u, const double *len, double pen, Img out) {
    double end[SEG], sum = 0, a = 2 * PI * u[0], x = 0, y = 0, X[PTS], Y[PTS];
    for (int i = 0; i < SEG; ++i) sum += len[i];
    for (int i = 0; i < SEG; ++i) end[i] = (i ? end[i - 1] : 0) + len[i] / sum;
    double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (int j = 0; j < PTS; ++j) {
        int i = 0;
        while (i < SEG - 1 && (double)j / (PTS - 1) >= end[i] - 1e-9) ++i;
        double t = 2 * u[i + 1] - 1;
        a += copysign(pow(fabs(t), TURN_POWER), t) * TURN / PTS;
        X[j] = x += cos(a) / PTS;
        Y[j] = y += sin(a) / PTS;
        x0 = fmin(x0, x); x1 = fmax(x1, x); y0 = fmin(y0, y); y1 = fmax(y1, y);
    }
    double s = 20 / fmax(fmax(x1 - x0, y1 - y0), .05);
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            double d = 1e9;
            for (int j = 0; j < PTS; ++j) {
                double dx = (X[j] - (x0 + x1) / 2) * s + 13.5 - c, dy = (Y[j] - (y0 + y1) / 2) * s + 13.5 - r;
                d = fmin(d, dx * dx + dy * dy);
            }
            out[r][c] = 255 * clip(pen + .5 - sqrt(d), 0, 1);
        }
}

static double tent(double x) { return fmax(0, 1 - fabs(x)); }

/* Histograms of gradient direction in a deslanted, scale-free frame. */
static double *gradients(Img p, const double *fr, int G, int K, int full, double step, double wide, double gain, double *f) {
    double cx = fr[0], cy = fr[1], sl = fr[2], sx = fr[3], sy = fr[4], total = 0;
    int n = G * G * K;
    for (int i = 0; i < n; ++i) f[i] = 0;
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
#define P(r, c) ((r) < 0 || (r) >= N || (c) < 0 || (c) >= N ? 0 : p[r][c])
            double dx = P(y, x + 1) - P(y, x - 1), dy = P(y + 1, x) - P(y - 1, x);
            double gx = dx * sx, gy = (dy + sl * dx) * sy, m = sqrt(gx * gx + gy * gy);
            if (m == 0) continue;
            double per = full ? 2 * PI : PI, a = fmod(atan2(gy, gx) + 2 * PI, per) * K / per;
            double v = y - cy, h = (x - cx - sl * v) / sx;
            v /= sy;
            for (int i = 0; i < G; ++i)
                for (int j = 0; j < G; ++j) {
                    double w = m * tent((v - (i - (G - 1) / 2.) * step) / wide) * tent((h - (j - (G - 1) / 2.) * step) / wide);
                    if (w == 0) continue;
                    for (int k = 0; k < K; ++k) {
                        double d = fmod(a - k + K, K);
                        f[(i * G + j) * K + k] += w * tent(fmin(d, K - d));
                    }
                }
        }
    for (int i = 0; i < n; ++i) total += f[i];
    for (int i = 0; i < n; ++i) f[i] = gain * pow(f[i] / fmax(total, 1e-6), GRAD_POWER);
    return f + n;
}

/* Where is the background enclosed by ink on all sides, or on all but one? */
static void hollows(Img p, const double *fr, double *f) {
    double I[R][R], s[4][R][R];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < R; ++c) {
            double v = ((r + .5) / R * 2 - 1) * EXTENT * fr[4], u = ((c + .5) / R * 2 - 1) * EXTENT * fr[3];
            double x = u + fr[2] * v + fr[0], y = v + fr[1], a = floor(x), b = floor(y), z = 0;
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    z += P((int)b + i, (int)a + j) * (i ? y - b : 1 - y + b) * (j ? x - a : 1 - x + a);
            I[r][c] = clip(z / 255 * INK, 0, 1);
        }
    for (int i = 0; i < R; ++i) {
        double l = 0, r = 0, u = 0, d = 0;
        for (int j = 0; j < R; ++j) {
            s[0][i][j] = l = fmax(l, I[i][j]);
            s[1][i][R - 1 - j] = r = fmax(r, I[i][R - 1 - j]);
            s[2][j][i] = u = fmax(u, I[j][i]);
            s[3][R - 1 - j][i] = d = fmax(d, I[R - 1 - j][i]);
        }
    }
    for (int k = 0; k < 5; ++k)
        for (int i = 0; i < GC; ++i)
            for (int j = 0; j < GC; ++j) {
                double sum = 0;
                for (int r = 0; r < R; ++r)
                    for (int c = 0; c < R; ++c) {
                        double w = 1 - I[r][c];
                        for (int q = 0; q < 4; ++q) w *= k == q + 1 ? 1 - s[q][r][c] : s[q][r][c];
                        double y = ((r + .5) / R * 2 - 1) * EXTENT, x = ((c + .5) / R * 2 - 1) * EXTENT;
                        sum += w * tent((y - (i - (GC - 1) / 2.) * HOLLOW_STEP) / HOLLOW_WIDE) * tent((x - (j - (GC - 1) / 2.) * HOLLOW_STEP) / HOLLOW_WIDE);
                    }
                *f++ = HOLLOW_GAIN * pow(sum / 144, HOLLOW_POWER);
            }
}

/* A slight Gaussian blur, 7 taps each way. */
static void blur(Img in, Img out) {
    double t[7], sum = 0;
    Img h;
    for (int i = 0; i < 7; ++i) sum += t[i] = exp(-.5 * (i - 3) * (i - 3) / (BLUR * BLUR));
    for (int pass = 0; pass < 2; ++pass)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                double v = 0;
                for (int i = 0; i < 7; ++i) {
                    int q = (pass ? y : x) + i - 3;
                    if (q >= 0 && q < N) v += t[i] / sum * (pass ? h[q][x] : in[y][q]);
                }
                (pass ? out : h)[y][x] = v;
            }
}

/* Everything the interpreter knows about an image: NF numbers. */
static void look(Img image, double *f) {
    Img p;
    blur(image, p);
    double m = 0, mx = 0, my = 0, xx = 0, xy = 0, yy = 0;
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            double v = p[y][x];
            m += v; mx += v * x; my += v * y; xx += v * x * x; xy += v * x * y; yy += v * y * y;
        }
    m = fmax(m, 1); mx /= m; my /= m;
    double vy = fmax(yy / m - my * my, 1), c = xy / m - mx * my, s = SHEAR * c / vy;
    double fr[5] = {mx, my, s, sqrt(fmax(xx / m - mx * mx - 2 * s * c + s * s * vy, FLOOR)), sqrt(vy)};
    f = gradients(p, fr, G1, K1, 0, STEP1, WIDE1, 1, f);
    f = gradients(p, fr, G2, K2, 1, STEP2, WIDE2, GAIN2, f);
    hollows(p, fr, f);
}

static double metric[NF][NF]; /* inverse covariance of how scribbles wobble */

static void learn_metric(void) {
    static double S[NF][NF], a[NF], b[NF];
    double u[DIM], w[DIM], one[SEG], len[SEG], trace = 0;
    Img p;
    for (int n = 0; n < SCRIBBLES; ++n) {
        for (int i = 0; i < DIM; ++i) w[i] = (u[i] = uniform()) + WOBBLE * normal();
        for (int i = 0; i < SEG; ++i) one[i] = 1, len[i] = exp(WOBBLE_LEN * normal());
        draw(u, one, PEN, p); look(p, a);
        draw(w, len, fmax(PEN + WOBBLE_PEN * normal(), .5), p); look(p, b);
        for (int i = 0; i < NF; ++i)
            for (int j = 0; j <= i; ++j) S[i][j] += (a[i] - b[i]) * (a[j] - b[j]) / (2. * SCRIBBLES);
    }
    for (int i = 0; i < NF; ++i) trace += S[i][i];
    for (int i = 0; i < NF; ++i) {
        for (int j = 0; j < i; ++j) S[j][i] = S[i][j];
        S[i][i] += RIDGE * trace / NF;
        metric[i][i] = 1;
    }
    for (int c = 0; c < NF; ++c) { /* Gauss-Jordan; S is positive definite */
        double d = 1 / S[c][c];
        for (int j = 0; j < NF; ++j) S[c][j] *= d, metric[c][j] *= d;
        for (int i = 0; i < NF; ++i) {
            double t = S[i][c];
            if (i != c && t != 0)
                for (int j = 0; j < NF; ++j) S[i][j] -= t * S[c][j], metric[i][j] -= t * metric[c][j];
        }
    }
}

/* Stroke number n: a golden-ratio sequence spreads strokes evenly, no table. */
static double shake[SHAKES][DIM];
static void stroke(uint32_t n, double *f) {
    double g = 2, one[SEG], u[DIM], h[NF];
    Img p;
    for (int i = 0; i < 60; ++i) g = pow(1 + g, 1. / (DIM + 1));
    for (int i = 0; i < SEG; ++i) one[i] = 1;
    for (int i = 0; i < NF; ++i) f[i] = 0;
    for (int s = 0; s < SHAKES; ++s) {
        for (int i = 0; i < DIM; ++i) u[i] = fmod(n * pow(g, -i - 1) + .5, 1) + shake[s][i];
        draw(u, one, PEN, p); look(p, h);
        for (int i = 0; i < NF; ++i) f[i] += h[i] / SHAKES;
    }
}

static double center[NF];
static void setup(void) {
    double f[NF], u[DIM], one[SEG];
    Img p;
    for (int s = 0; s < SHAKES; ++s)
        for (int i = 0; i < DIM; ++i) shake[s][i] = SHAKE * normal();
    learn_metric();
    for (int i = 0; i < SEG; ++i) one[i] = 1;
    for (int n = 0; n < SCRIBBLES; ++n) {
        for (int i = 0; i < DIM; ++i) u[i] = uniform();
        draw(u, one, PEN, p); look(p, f);
        for (int i = 0; i < NF; ++i) center[i] += f[i] / SCRIBBLES;
    }
}

static int read_image(FILE *in, Img p) {
    unsigned char raw[N * N];
    if (fread(raw, 1, N * N, in) != N * N) return 0;
    for (int i = 0; i < N * N; ++i) p[i / N][i % N] = raw[i];
    return 1;
}

static void put(const double *f) {
    float o[NF];
    for (int i = 0; i < NF; ++i) o[i] = (float)f[i];
    fwrite(o, sizeof o, 1, stdout);
}

int main(int argc, char **argv) {
    static double f[NF];
    Img p;
    if (argc < 2) return 1;
    /* Tools for the search, so that it uses exactly this code. */
    if (!strcmp(argv[1], "--features")) { while (read_image(stdin, p)) look(p, f), put(f); return 0; }
    if (!strcmp(argv[1], "--metric")) {
        setup(); put(center);
        for (int i = 0; i < NF; ++i) put(metric[i]);
        return 0;
    }
    setup();
    if (!strcmp(argv[1], "--strokes") && argc == 4) {
        for (long n = atol(argv[2]); n < atol(argv[3]); ++n) stroke((uint32_t)n, f), put(f);
        return 0;
    }
    unsigned char code[256];
    FILE *file = fopen(argv[1], "rb");
    if (!file) return 1;
    int size = (int)fread(code, 1, sizeof code, file);
    fclose(file);
    if (size < 1 || size > 30) return 1;
    uint32_t base = (uint32_t)floor(pow(256, size / 10.) + 1e-9);
    static double w[10][NF];
    double bias[10] = {0};
    for (int k = 0; k < 10; ++k) { /* long division, class 0 first */
        uint64_t rest = 0;
        for (int i = 0; i < size; ++i) rest = rest << 8 | code[i], code[i] = (unsigned char)(rest / base), rest %= base;
        stroke((uint32_t)rest, f);
        for (int i = 0; i < NF; ++i) f[i] = SHARPEN * (f[i] - center[i]);
        for (int i = 0; i < NF; ++i)
            for (int j = 0; j < NF; ++j) w[k][i] += metric[i][j] * f[j];
        for (int i = 0; i < NF; ++i) bias[k] -= BIAS / 2 * w[k][i] * f[i] + w[k][i] * center[i];
    }
    while (read_image(stdin, p)) {
        look(p, f);
        int best = 0;
        double top = -INFINITY;
        for (int k = 0; k < 10; ++k) {
            double s = bias[k];
            for (int i = 0; i < NF; ++i) s += w[k][i] * f[i];
            if (s > top) top = s, best = k;
        }
        printf("%d\n", best);
    }
    return 0;
}
