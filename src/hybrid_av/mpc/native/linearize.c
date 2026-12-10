/* ZOH linearisation of the blended bicycle model along the horizon: C port of hybrid_av.mpc.linearize
 * (vehicle.dynamics.jacobians, rk4_step and scipy expm). Portable C99; no fast-math, no FMA contraction. */
#include <math.h>
#include <string.h>

#define V_KIN 5.0
#define V_LO 3.0
#define V_EPS 1.0
#define TAU_KIN 0.1
#define SUBSTEPS 5

typedef struct { double m, Iz, a, b, Cf, Cr; } P; /* L = a + b */

static void f_blend(const double *x, const double *u, const P *p, double *out) {
    double vx = x[0], vy = x[1], r = x[2], psi = x[5], delta = u[0], ax = u[1];
    double w = (vx - V_LO) / (V_KIN - V_LO);
    w = w < 0.0 ? 0.0 : (w > 1.0 ? 1.0 : w);
    double c = cos(psi), s = sin(psi), xd = vx * c - vy * s, yd = vx * s + vy * c;
    double v = vx > V_EPS ? vx : V_EPS;
    double fyf = p->Cf * (delta - (vy + p->a * r) / v), fyr = p->Cr * (-(vy - p->b * r) / v), cd = cos(delta);
    double rk = vx * tan(delta) / (p->a + p->b);
    double fd[6] = {ax + r * vy, (fyf * cd + fyr) / p->m - r * vx, (p->a * fyf * cd - p->b * fyr) / p->Iz, xd, yd, r};
    double fk[6] = {ax, (p->b * rk - vy) / TAU_KIN, (rk - r) / TAU_KIN, xd, yd, r};
    for (int i = 0; i < 6; i++) out[i] = (1.0 - w) * fk[i] + w * fd[i];
}

static void rk4(const double *x0, const double *u, const P *p, double dt, double *x) {
    double h = dt / SUBSTEPS, k1[6], k2[6], k3[6], k4[6], t[6];
    memcpy(x, x0, 6 * sizeof(double));
    for (int n = 0; n < SUBSTEPS; n++) {
        f_blend(x, u, p, k1);
        for (int i = 0; i < 6; i++) t[i] = x[i] + 0.5 * h * k1[i];
        f_blend(t, u, p, k2);
        for (int i = 0; i < 6; i++) t[i] = x[i] + 0.5 * h * k2[i];
        f_blend(t, u, p, k3);
        for (int i = 0; i < 6; i++) t[i] = x[i] + h * k3[i];
        f_blend(t, u, p, k4);
        for (int i = 0; i < 6; i++) x[i] = x[i] + h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    }
}

/* A (6x6), B (6x2) of f_blended at (x, u); same case split as vehicle.dynamics.jacobians */
static void jac(const double *x, const double *u, const P *p, double A[6][6], double B[6][2]) {
    double vx = x[0], vy = x[1], r = x[2], psi = x[5], delta = u[0];
    double span = V_KIN - V_LO, w = (vx - V_LO) / span, L = p->a + p->b;
    w = w < 0.0 ? 0.0 : (w > 1.0 ? 1.0 : w);
    double dw = (V_LO < vx && vx < V_KIN) ? 1.0 / span : 0.0;
    double v = vx > V_EPS ? vx : V_EPS, dv = vx > V_EPS ? 1.0 : 0.0;
    double cd = cos(delta), sd = sin(delta);
    double sf = (vy + p->a * r) / v, sr = (vy - p->b * r) / v, fyf = p->Cf * (delta - sf);
    double dfyf[4] = {p->Cf * sf / v * dv, -p->Cf / v, -p->Cf * p->a / v, p->Cf};
    double dfyr[4] = {p->Cr * sr / v * dv, -p->Cr / v, p->Cr * p->b / v, 0.0};
    double Ad[6][6] = {{0}}, Bd[6][2] = {{0}}, Ak[6][6] = {{0}}, Bk[6][2] = {{0}}, r1[4], r2[4];
    Ad[0][1] = r; Ad[0][2] = vy; Bd[0][1] = 1.0;
    for (int j = 0; j < 4; j++) {
        r1[j] = (dfyf[j] * cd + dfyr[j]) / p->m;
        r2[j] = (p->a * dfyf[j] * cd - p->b * dfyr[j]) / p->Iz;
    }
    r1[3] -= fyf * sd / p->m; r2[3] -= p->a * fyf * sd / p->Iz;
    r1[0] -= r; r1[2] -= vx;
    for (int j = 0; j < 3; j++) { Ad[1][j] = r1[j]; Ad[2][j] = r2[j]; }
    Bd[1][0] = r1[3]; Bd[2][0] = r2[3];
    double tn = tan(delta), dtn = 1.0 / (cd * cd);
    Bk[0][1] = 1.0;
    Ak[1][0] = p->b * tn / (L * TAU_KIN); Ak[1][1] = -1.0 / TAU_KIN; Bk[1][0] = p->b * vx * dtn / (L * TAU_KIN);
    Ak[2][0] = tn / (L * TAU_KIN); Ak[2][2] = -1.0 / TAU_KIN; Bk[2][0] = vx * dtn / (L * TAU_KIN);
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) A[i][j] = (1.0 - w) * Ak[i][j] + w * Ad[i][j];
        for (int j = 0; j < 2; j++) B[i][j] = (1.0 - w) * Bk[i][j] + w * Bd[i][j];
    }
    double c = cos(psi), s = sin(psi);
    A[3][0] = c; A[3][1] = -s; A[3][5] = -vx * s - vy * c;
    A[4][0] = s; A[4][1] = c; A[4][5] = vx * c - vy * s;
    A[5][2] = 1.0;
    double xd = vx * c - vy * s, yd = vx * s + vy * c, rk = vx * tn / L, ax = u[1];
    double v2 = v, fyr = p->Cr * (-(vy - p->b * r) / v2), fyf2 = p->Cf * (delta - (vy + p->a * r) / v2);
    double fdv[6] = {ax + r * vy, (fyf2 * cd + fyr) / p->m - r * vx, (p->a * fyf2 * cd - p->b * fyr) / p->Iz, xd, yd, r};
    double fkv[6] = {ax, (p->b * rk - vy) / TAU_KIN, (rk - r) / TAU_KIN, xd, yd, r};
    for (int i = 0; i < 6; i++) A[i][0] += dw * (fdv[i] - fkv[i]);
}

/* expm of the 8x8 M = [[A B],[0 0]] * dt: scaling and squaring around a degree-18 Taylor series */
static void expm8(double M[8][8], double E[8][8]) {
    double nrm = 0.0;
    for (int j = 0; j < 8; j++) { double c = 0.0; for (int i = 0; i < 8; i++) c += fabs(M[i][j]); if (c > nrm) nrm = c; }
    int sq = 0;
    while (nrm > 0.25) { nrm *= 0.5; sq++; }
    double sc = ldexp(1.0, -sq), T[8][8], R[8][8], N[8][8];
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) { T[i][j] = (i == j); R[i][j] = (i == j); M[i][j] *= sc; }
    for (int k = 1; k <= 18; k++) {
        for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
            double s = 0.0; for (int l = 0; l < 8; l++) s += M[i][l] * T[l][j]; N[i][j] = s / k;
        }
        memcpy(T, N, sizeof T);
        for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) R[i][j] += T[i][j];
    }
    while (sq--) {
        for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
            double s = 0.0; for (int l = 0; l < 8; l++) s += R[i][l] * R[l][j]; N[i][j] = s;
        }
        memcpy(R, N, sizeof R);
    }
    memcpy(E, R, sizeof R);
}

/* x (n+1, 6), u (n, 2), prm = [m, Iz, a, b, Cf, Cr]; writes A (n, 6, 6), B (n, 6, 2), c (n, 6), row-major */
void linearize_horizon(int n, const double *x, const double *u, const double *prm, double dt,
                       double *A, double *B, double *c) {
    P p = {prm[0], prm[1], prm[2], prm[3], prm[4], prm[5]};
    for (int k = 0; k < n; k++) {
        const double *xk = x + 6 * k, *uk = u + 2 * k;
        double Ac[6][6], Bc[6][2], M[8][8] = {{0}}, E[8][8], xn[6];
        jac(xk, uk, &p, Ac, Bc);
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) M[i][j] = Ac[i][j] * dt;
            for (int j = 0; j < 2; j++) M[i][6 + j] = Bc[i][j] * dt;
        }
        expm8(M, E);
        rk4(xk, uk, &p, dt, xn);
        for (int i = 0; i < 6; i++) {
            double s = 0.0;
            for (int j = 0; j < 6; j++) { A[36 * k + 6 * i + j] = E[i][j]; s += E[i][j] * xk[j]; }
            for (int j = 0; j < 2; j++) { B[12 * k + 2 * i + j] = E[i][6 + j]; s += E[i][6 + j] * uk[j]; }
            c[6 * k + i] = xn[i] - s;
        }
    }
}
