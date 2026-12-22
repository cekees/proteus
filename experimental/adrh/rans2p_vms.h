// RANS2P on the engine, fast path (C18 engine-2 B1): vms.h's ASGS element and vms_faces.h's exterior face, the same weak form and the
// same generated functors, rearranged so that a call pays for what it returns.
//
// vms.h / vms_faces.h evaluate everything over Dual<nc nD> and accumulate the residual row by row and test function by test function:
// the residual call pays for the Jacobian too, and the Jacobian pays the dual width on every term of every (row, test function)
// pair, including the full a[c][d][I][J] loop (144 entries in 3D of which 15 are stored). Here:
//  * kJ = false (the residual call): the scalar type is double. No derivative is formed.
//  * kJ = true (the Jacobian call): Dual<nc nD> as before, but only for the point quantities. Each row's integrand is collected as the
//    coefficient of the test function, Bw_i, and of its gradient, Bg_iI (the residual is sum_q Bw_i w_a + Bg_iI d_I w_a), so the dual
//    arithmetic is done once per row and point, not once per (row, test function); the derivative is then contracted with the basis
//    values in plain doubles. The diffusion loops run over the functor's stored entries (aStored) only.
// Same terms, same order of the physical factors; only the order of summation differs (differences are rounding, 1e-16 relative).
// The outputs and their layout are vmsElement's and vmsExteriorFace's; J is only written when kJ.
#pragma once
#include <cmath>
#include <type_traits>
#include "portable.h"
#include "dual.h"
#include "spaces.h"
#include "vms.h"
#include "vms_faces.h"
#include "affine.h"

namespace adrh
{
  // A dual number that knows when its derivative is identically zero (k = false: a constant, d[] neither read nor initialized). Most
  // of the template's point quantities are constants in the Jacobian of a lagged state (the subgrid linearization A, tau, the
  // diffusion a, the density), and most entries of the functor's FlowTerms are zero: with Dual<N> each of them costs N operations
  // per use, and the FlowTerms of two evaluations are N + 1 doubles per entry to zero; here a constant costs what a double costs.
  // Where both operands have derivatives the arithmetic is Dual<N>'s; otherwise the zero terms are skipped, and a product with an
  // exact zero is a constant (exact: x + 0 = x, x 0 = 0). (A per-component block mask was tried: the branches cost more than the
  // lanes they skip, 1.4x slower on the 3D Jacobian.)
  template <int N_>
  struct SDual
  {
    static constexpr int N = N_, nB = 1, B = N_;    // one block (the contraction loops are written over blocks)
    double v;
    bool k;
    double d[N_];
    ADRH_FN ADRH_FORCE_INLINE SDual() : v(0.0), k(false) {}
    ADRH_FN ADRH_FORCE_INLINE SDual(double c) : v(c), k(false) {}
    // a copy of a constant is its value and flag (the lanes are not read)
    ADRH_FN ADRH_FORCE_INLINE SDual(const SDual &o) : v(o.v), k(o.k)
    {
      if (k)
        for (int i = 0; i < N_; ++i) d[i] = o.d[i];
    }
    ADRH_FN ADRH_FORCE_INLINE SDual &operator=(const SDual &o)
    {
      v = o.v;
      k = o.k;
      if (k)
        for (int i = 0; i < N_; ++i) d[i] = o.d[i];
      return *this;
    }
  };
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator+(const SDual<N> &a, const SDual<N> &b)
  {
    SDual<N> r(a.v + b.v);
    r.k = a.k || b.k;
    if (a.k && b.k) for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
    else if (a.k) for (int i = 0; i < N; ++i) r.d[i] = a.d[i];
    else if (b.k) for (int i = 0; i < N; ++i) r.d[i] = b.d[i];
    return r;
  }
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator-(const SDual<N> &a)
  {
    SDual<N> r(-a.v);
    r.k = a.k;
    if (a.k) for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
    return r;
  }
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator-(const SDual<N> &a, const SDual<N> &b)
  {
    SDual<N> r(a.v - b.v);
    r.k = a.k || b.k;
    if (a.k && b.k) for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
    else if (a.k) for (int i = 0; i < N; ++i) r.d[i] = a.d[i];
    else if (b.k) for (int i = 0; i < N; ++i) r.d[i] = -b.d[i];
    return r;
  }
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator*(const SDual<N> &a, const SDual<N> &b)
  {
    SDual<N> r(a.v * b.v);
    if (a.k && b.k)
    {
      r.k = true;
      for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    }
    else if (a.k && b.v != 0.0)
    {
      r.k = true;
      for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v;
    }
    else if (b.k && a.v != 0.0)
    {
      r.k = true;
      for (int i = 0; i < N; ++i) r.d[i] = a.v * b.d[i];
    }
    return r;
  }
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator/(const SDual<N> &a, const SDual<N> &b)
  {
    SDual<N> r(a.v / b.v);
    r.k = a.k || b.k;
    if (a.k && b.k) for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] * b.v - a.v * b.d[i]) / (b.v * b.v);
    else if (a.k) for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] * b.v) / (b.v * b.v);
    else if (b.k) for (int i = 0; i < N; ++i) r.d[i] = (-a.v * b.d[i]) / (b.v * b.v);
    return r;
  }
#define ADRH_SDUAL_MIXED(op)                                                                                                     \
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator op(const SDual<N> &a, double b) { return a op SDual<N>(b); } \
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> operator op(double a, const SDual<N> &b) { return SDual<N>(a) op b; }
  ADRH_SDUAL_MIXED(+)
  ADRH_SDUAL_MIXED(-)
  ADRH_SDUAL_MIXED(*)
  ADRH_SDUAL_MIXED(/)
#undef ADRH_SDUAL_MIXED
  // in place: a constant right-hand side touches only the value
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> &operator+=(SDual<N> &a, const SDual<N> &b)
  {
    a.v += b.v;
    if (b.k)
    {
      if (a.k) for (int i = 0; i < N; ++i) a.d[i] += b.d[i];
      else for (int i = 0; i < N; ++i) a.d[i] = b.d[i];
      a.k = true;
    }
    return a;
  }
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> &operator-=(SDual<N> &a, const SDual<N> &b)
  {
    a.v -= b.v;
    if (b.k)
    {
      if (a.k) for (int i = 0; i < N; ++i) a.d[i] -= b.d[i];
      else for (int i = 0; i < N; ++i) a.d[i] = -b.d[i];
      a.k = true;
    }
    return a;
  }
  template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> &operator*=(SDual<N> &a, const SDual<N> &b) { a = a * b; return a; }
#define ADRH_SDUAL_CMP(op)                                                                                                    \
  template <int N> ADRH_FN ADRH_FORCE_INLINE bool operator op(const SDual<N> &a, const SDual<N> &b) { return a.v op b.v; } \
  template <int N> ADRH_FN ADRH_FORCE_INLINE bool operator op(const SDual<N> &a, double b) { return a.v op b; }            \
  template <int N> ADRH_FN ADRH_FORCE_INLINE bool operator op(double a, const SDual<N> &b) { return a op b.v; }
  ADRH_SDUAL_CMP(<)
  ADRH_SDUAL_CMP(>)
  ADRH_SDUAL_CMP(<=)
  ADRH_SDUAL_CMP(>=)
#undef ADRH_SDUAL_CMP
  namespace fn
  {
#define ADRH_SDUAL_FN1(name, stdname, dfun)                                                                                    \
    template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> name(const SDual<N> &a)                                               \
    {                                                                                                                         \
      SDual<N> r(std::stdname(a.v));                                                                                          \
      r.k = a.k;                                                                                                              \
      if (a.k) { const double s = dfun; for (int i = 0; i < N; ++i) r.d[i] = s * a.d[i]; }                                   \
      return r;                                                                                                               \
    }
    ADRH_SDUAL_FN1(sqrt, sqrt, 0.5 / r.v)
    ADRH_SDUAL_FN1(sin, sin, std::cos(a.v))
    ADRH_SDUAL_FN1(cos, cos, -std::sin(a.v))
    ADRH_SDUAL_FN1(tan, tan, 1.0 + r.v * r.v)
    ADRH_SDUAL_FN1(exp, exp, r.v)
    ADRH_SDUAL_FN1(log, log, 1.0 / a.v)
    ADRH_SDUAL_FN1(fabs, fabs, (a.v < 0.0 ? -1.0 : 1.0))
    ADRH_SDUAL_FN1(tanh, tanh, 1.0 - r.v * r.v)
    ADRH_SDUAL_FN1(sinh, sinh, std::cosh(a.v))
    ADRH_SDUAL_FN1(cosh, cosh, std::sinh(a.v))
#undef ADRH_SDUAL_FN1
    template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> pow(const SDual<N> &a, double b)
    {
      SDual<N> r(std::pow(a.v, b));
      r.k = a.k;
      if (a.k) { const double s = b * std::pow(a.v, b - 1.0); for (int i = 0; i < N; ++i) r.d[i] = s * a.d[i]; }
      return r;
    }
    template <int N> ADRH_FN ADRH_FORCE_INLINE SDual<N> sq(const SDual<N> &a) { return a * a; }
  } // namespace fn

  namespace r2p
  {
    // acc += a b (sign +1) or acc -= a b (sign -1) without the temporary product: the accumulations of the template (the convection,
    // the subgrid operator applied to the gradients, the stabilization's test-gradient coefficients) are most of its dual arithmetic
    template <int sign = 1>
    ADRH_FN ADRH_FORCE_INLINE void madd(double &acc, double a, double b) { if (sign > 0) acc += a * b; else acc -= a * b; }
    template <int sign = 1, int N>
    ADRH_FN ADRH_FORCE_INLINE void madd(SDual<N> &acc, const SDual<N> &a, const SDual<N> &b)
    {
      const double p = a.v * b.v;
      if (sign > 0) acc.v += p; else acc.v -= p;
      const bool ta = a.k && b.v != 0.0, tb = b.k && a.v != 0.0;
      if (!ta && !tb) return;
      if (!acc.k)
      {
        for (int i = 0; i < N; ++i) acc.d[i] = 0.0;
        acc.k = true;
      }
      if (ta && tb)
        for (int i = 0; i < N; ++i)
        {
          const double t = a.d[i] * b.v + a.v * b.d[i];
          if (sign > 0) acc.d[i] += t; else acc.d[i] -= t;
        }
      else if (ta)
        for (int i = 0; i < N; ++i)
        {
          const double t = a.d[i] * b.v;
          if (sign > 0) acc.d[i] += t; else acc.d[i] -= t;
        }
      else
        for (int i = 0; i < N; ++i)
        {
          const double t = a.v * b.d[i];
          if (sign > 0) acc.d[i] += t; else acc.d[i] -= t;
        }
    }
    template <int sign = 1, int N>
    ADRH_FN ADRH_FORCE_INLINE void madd(SDual<N> &acc, const SDual<N> &a, double b) { madd<sign>(acc, a, SDual<N>(b)); }

    ADRH_FN ADRH_FORCE_INLINE double val(double x) { return x; }
    template <int N> ADRH_FN ADRH_FORCE_INLINE double val(const Dual<N> &x) { return x.v; }
    template <int N> ADRH_FN ADRH_FORCE_INLINE double val(const SDual<N> &x) { return x.v; }

    // the functor's stored diffusion entries when it says (generated flow functors do), else every entry
    template <class Co, class = void> struct HasAStored : std::false_type {};
    template <class Co> struct HasAStored<Co, std::void_t<decltype(Co::aStored(0, 0, 0, 0))>> : std::true_type {};
    template <class Co> ADRH_FN ADRH_FORCE_INLINE constexpr bool stored(int c, int d, int I, int J)
    {
      if constexpr (HasAStored<Co>::value) return Co::aStored(c, d, I, J);
      else return true;
    }

    // U and gU at a point: values only (double) or seeded on the element's DOFs (Dual)
    template <class S, int nc, int nS, int nD>
    ADRH_FN ADRH_FORCE_INLINE void trace(const double *ue, const double *w, const double (*gw)[nS], S *U, S (*gU)[nS])
    {
      for (int j = 0; j < nc; ++j)
      {
        double u = 0.0, g[nS] = {};
        for (int b = 0; b < nD; ++b)
        {
          u += ue[j * nD + b] * w[b];
          for (int I = 0; I < nS; ++I) g[I] += ue[j * nD + b] * gw[b][I];
        }
        U[j] = S(u);
        for (int I = 0; I < nS; ++I) gU[j][I] = S(g[I]);
        if constexpr (!std::is_same_v<S, double>)
        {
          // d/du_{j,b} = w_b (the value), gw_b (the gradients)
          U[j].k = true;
          for (int I = 0; I < nS; ++I) gU[j][I].k = true;
          for (int i = 0; i < S::N; ++i)
          {
            U[j].d[i] = 0.0;
            for (int I = 0; I < nS; ++I) gU[j][I].d[i] = 0.0;
          }
          for (int b = 0; b < nD; ++b)
          {
            U[j].d[j * nD + b] = w[b];
            for (int I = 0; I < nS; ++I) gU[j][I].d[j * nD + b] = gw[b][I];
          }
        }
      }
    }

    // accumulate Bw w_a dV + Bg_I d_I w_a dV into R (and its derivative into J)
    template <class S, int nc, int nS, int nD>
    ADRH_FN ADRH_FORCE_INLINE void contract(const S *Bw, const S (*Bg)[nS], const double *w_dV, const double (*gw_dV)[nS], double *R, double *J)
    {
      constexpr int N = nc * nD;
      for (int i = 0; i < nc; ++i)
        for (int a = 0; a < nD; ++a)
        {
          double r = val(Bw[i]) * w_dV[a];
          for (int I = 0; I < nS; ++I) r += val(Bg[i][I]) * gw_dV[a][I];
          R[i * nD + a] += r;
          if constexpr (!std::is_same_v<S, double>)
          {
            double *Jr = J + (i * nD + a) * N;
            constexpr int nB = S::nB, Bk = S::B;
            for (int c = 0; c < nB; ++c)
            {
              if (Bw[i].k >> c & 1u)
                for (int k = c * Bk; k < c * Bk + Bk; ++k) Jr[k] += Bw[i].d[k] * w_dV[a];
              for (int I = 0; I < nS; ++I)
                if (Bg[i][I].k >> c & 1u)
                  for (int k = c * Bk; k < c * Bk + Bk; ++k) Jr[k] += Bg[i][I].d[k] * gw_dV[a][I];
            }
          }
        }
    }

    // the test functions' values only: R_ia += Bw_i w_a dV
    template <class S, int nc, int nD>
    ADRH_FN ADRH_FORCE_INLINE void contractW(const S *Bw, const double *w_dV, double *R, double *J)
    {
      constexpr int N = nc * nD;
      for (int i = 0; i < nc; ++i)
        for (int a = 0; a < nD; ++a)
        {
          R[i * nD + a] += val(Bw[i]) * w_dV[a];
          if constexpr (!std::is_same_v<S, double>)
            {
              double *Jr = J + (i * nD + a) * N;
              constexpr int nB = S::nB, Bk = S::B;
              for (int c = 0; c < nB; ++c)
                if (Bw[i].k >> c & 1u)
                  for (int k = c * Bk; k < c * Bk + Bk; ++k) Jr[k] += Bw[i].d[k] * w_dV[a];
            }
        }
    }
    // the gradients only, once per element where they are constant (affine P1): R_ia += (sum_q Bg_iI dV) d_I w_a
    template <class S, int nc, int nS, int nD>
    ADRH_FN ADRH_FORCE_INLINE void contractG(const S (*Bg)[nS], const double (*gw)[nS], double *R, double *J)
    {
      constexpr int N = nc * nD;
      for (int i = 0; i < nc; ++i)
        for (int a = 0; a < nD; ++a)
        {
          double r = 0.0;
          for (int I = 0; I < nS; ++I) r += val(Bg[i][I]) * gw[a][I];
          R[i * nD + a] += r;
          if constexpr (!std::is_same_v<S, double>)
          {
            double *Jr = J + (i * nD + a) * N;
            constexpr int nB = S::nB, Bk = S::B;
            for (int I = 0; I < nS; ++I)
              for (int c = 0; c < nB; ++c)
                if (Bg[i][I].k >> c & 1u)
                  for (int k = c * Bk; k < c * Bk + Bk; ++k) Jr[k] += Bg[i][I].d[k] * gw[a][I];
          }
        }
    }

  } // namespace r2p

  // vmsElement (vms.h), kJ: also J. R (nc, nD) and J (nc, nD, nc, nD) are written.
  template <class Co, class Space, bool kJ>
  ADRH_FN void vmsElementSplit(const Co &C, const VMSParams &P, const double *X, const double *ue, int nQ, const double *qp,
                               const double *qw, const double *fq, double h_e, double *R, double *J, double *q_vel,
                               double *q_numDiff, double *q_cfl)
  {
    using r2p::val;
    constexpr int nS = Space::nS, nD = Space::nDOF, nc = Co::nc, N = nc * nD;
    static_assert(Co::nSpace == nS && nc == nS + 1, "a pressure and nS velocities");
    using S = std::conditional_t<kJ, SDual<N>, double>;
    using V = VMSFields<nS, Co::nFields>;
    constexpr int pr = Co::pressure;
    constexpr bool nonconservative = Co::inertia == Inertia::Nonconservative;
    for (int k = 0; k < nc * nD; ++k) R[k] = 0.0;
    if constexpr (kJ)
      for (int k = 0; k < nc * nD * N; ++k) J[k] = 0.0;
    // affine P1: the basis gradients are the same at every point, so the gradient part is summed over the points first
    constexpr bool affine = IsAffineSpace<Space>::value;
    S BgSum[nc][nS] = {};
    double gwE[nD][nS] = {};
    for (int q = 0; q < nQ; ++q)
    {
      PointGeometry<Space> G;
      G.compute(X, qp + q * nS);
      const double *f = fq + q * V::nFields;
      const double dV = G.adet * qw[q];
      double Gm[nS][nS], G_dd_G = 0.0, tr_G = 0.0;
      for (int I = 0; I < nS; ++I)
        for (int K = 0; K < nS; ++K)
        {
          Gm[I][K] = 0.0;
          for (int L = 0; L < nS; ++L) Gm[I][K] += G.Jinv[L][I] * G.Jinv[L][K];
        }
      for (int I = 0; I < nS; ++I)
      {
        for (int K = 0; K < nS; ++K) G_dd_G += Gm[I][K] * Gm[I][K];
        tr_G += Gm[I][I];
      }
      S U[nc], gU[nc][nS];
      r2p::trace<S, nc, nS, nD>(ue, G.w, G.gw, U, gU);
      double w_dV[nD], gw_dV[nD][nS];
      for (int a = 0; a < nD; ++a)
      {
        w_dV[a] = G.w[a] * dV;
        for (int I = 0; I < nS; ++I) gw_dV[a][I] = G.gw[a][I] * dV;
      }
      FlowTerms<S, nc, nS> T;
      C.template evaluate<S>(f, G.x, U, gU, T);
      S mt[nc];
      for (int k = 0; k < nS; ++k)
      {
        const int c = Co::vel[k];
        S t = (nonconservative ? U[c] : T.m[c]);
        t = t * P.alphaBDF + (f[V::beta + k] * f[V::dV_last] / dV);
        mt[c] = nonconservative ? t * T.dm[c] : t;
      }
      const double inv_cp = 1.0 / val(T.df[pr][Co::vel[0]][0]);
      S H[nc];
      if constexpr (nonconservative)
      {
        S div = S(0.0);
        for (int I = 0; I < nS; ++I)
          for (int d = 0; d < nc; ++d) r2p::madd(div, T.df[pr][d][I], gU[d][I]);
        for (int k = 0; k < nS; ++k)
        {
          const int c = Co::vel[k];
          S h = S(0.0);
          for (int I = 0; I < nS; ++I)
            for (int d = 0; d < nc; ++d) r2p::madd(h, T.df[c][d][I], gU[d][I]);
          H[c] = h - T.dm[c] * U[c] * div * inv_cp + T.H[c];
        }
      }
      S Us[nc];
      constexpr bool lagged = Co::subgridLagged;
      for (int k = 0; k < nS; ++k)
      {
        const int c = Co::vel[k];
        if (lagged) Us[c] = S(f[V::v_sge + k]);
        else if (P.exactJacobian) Us[c] = U[c];
        else Us[c] = S(val(U[c]));
      }
      Us[pr] = U[pr];
      // the operator at the subgrid state: A, the viscosity nu_a of tau and the continuity coefficient c_p, from Ts
      S A[nS][nc][nc], nu_a, cp_s;
      const int c0 = Co::vel[0];
      auto linearize = [&](const auto &Ts) {
        for (int I = 0; I < nS; ++I)
          for (int e = 0; e < nc; ++e)
            for (int d = 0; d < nc; ++d)
            {
              S x = S(Ts.df[e][d][I]);
              if (nonconservative && e != pr) x = x - Ts.dm[e] * Us[e] * Ts.df[pr][d][I] * inv_cp;
              A[I][e][d] = x + Ts.dH[e][d][I];
            }
        nu_a = S(Ts.a[c0][c0][0][0]);
        for (int I = 1; I < nS; ++I)
          if (val(Ts.a[c0][c0][I][I]) < val(nu_a)) nu_a = S(Ts.a[c0][c0][I][I]);
        cp_s = S(Ts.df[pr][c0][0]);
      };
      if constexpr (kJ)
      {
        // Ts's inputs are the subgrid state (constants where the spec lags it) and the iterate's pressure and gradients: evaluated
        // first over a one-lane dual seeded on every non-constant input, an entry whose flag stays off does not depend on them (the
        // flag follows the expression, not the value), and then Ts is a table of numbers; else it is evaluated over the full dual
        bool constant = true;
        {
          using S1 = SDual<1>;
          S1 U1[nc], gU1[nc][nS];
          for (int c = 0; c < nc; ++c)
          {
            U1[c] = S1(val(Us[c]));
            if (Us[c].k) { U1[c].k = true; U1[c].d[0] = 1.0; }
            for (int I = 0; I < nS; ++I)
            {
              gU1[c][I] = S1(val(gU[c][I]));
              gU1[c][I].k = true;
              gU1[c][I].d[0] = 1.0;
            }
          }
          FlowTerms<S1, nc, nS> Tp;
          C.template evaluate<S1>(f, G.x, U1, gU1, Tp);
          for (int e = 0; e < nc && constant; ++e)
          {
            constant = constant && !Tp.dm[e].k;
            for (int d = 0; d < nc; ++d)
              for (int I = 0; I < nS; ++I) constant = constant && !Tp.df[e][d][I].k && !Tp.dH[e][d][I].k;
          }
          for (int I = 0; I < nS; ++I) constant = constant && !Tp.a[c0][c0][I][I].k;
          if (constant)
          {
            FlowTerms<double, nc, nS> Tv;
            for (int e = 0; e < nc; ++e)
            {
              Tv.dm[e] = Tp.dm[e].v;
              for (int d = 0; d < nc; ++d)
                for (int I = 0; I < nS; ++I)
                {
                  Tv.df[e][d][I] = Tp.df[e][d][I].v;
                  Tv.dH[e][d][I] = Tp.dH[e][d][I].v;
                }
            }
            for (int I = 0; I < nS; ++I) Tv.a[c0][c0][I][I] = Tp.a[c0][c0][I][I].v;
            linearize(Tv);
          }
        }
        if (!constant)
        {
          FlowTerms<S, nc, nS> Ts;
          C.template evaluate<S>(f, G.x, Us, gU, Ts);
          linearize(Ts);
        }
      }
      else
      {
        FlowTerms<S, nc, nS> Ts;
        C.template evaluate<S>(f, G.x, Us, gU, Ts);
        linearize(Ts);
      }
      S Rs[nc];
      for (int k = 0; k < nS; ++k)
      {
        const int c = Co::vel[k];
        S s = mt[c];
        for (int I = 0; I < nS; ++I)
          for (int d = 0; d < nc; ++d) r2p::madd(s, A[I][c][d], gU[d][I]);
        Rs[c] = s + T.r[c];
      }
      {
        S s = S(0.0);
        for (int I = 0; I < nS; ++I)
          for (int d = 0; d < nc; ++d) r2p::madd(s, A[I][pr][d], gU[d][I]);
        Rs[pr] = s;
      }
      S astar[nS];
      for (int I = 0; I < nS; ++I) astar[I] = A[I][c0][c0];
      double nrm = 0.0;
      for (int I = 0; I < nS; ++I) nrm += val(astar[I]) * val(astar[I]);
      nrm = std::sqrt(nrm);
      q_cfl[q] = nrm / (P.hFactor * h_e * val(T.dm[c0]));
      const S dm_t = T.dm[c0] * P.alphaBDF;
      S vGv = S(0.0);
      for (int I = 0; I < nS; ++I)
        for (int K = 0; K < nS; ++K) vGv += astar[I] * astar[K] * Gm[I][K];
      const S tau_v = 1.0 / fn::sqrt((dm_t * dm_t * P.Ct_sge + vGv + 1.0e-12) + nu_a * nu_a * (P.Cd_sge * G_dd_G));
      const S tau_p = 1.0 / (cp_s * (tr_G) * tau_v);
      S sge[nc];
      for (int k = 0; k < nS; ++k) sge[Co::vel[k]] = tau_v * Rs[Co::vel[k]] * (-1.0);
      sge[pr] = tau_p * Rs[pr] * (-1.0);
      double nR = 0.0;
      for (int k = 0; k < nS; ++k) nR += val(Rs[Co::vel[k]]) * val(Rs[Co::vel[k]]);
      nR = std::sqrt(nR);
      q_numDiff[q] = Co::scFactor * nR / std::sqrt(G_dd_G + 1.0e-12);
      for (int c = 0; c < nS; ++c) q_vel[q * nS + c] = val(U[Co::vel[c]]);
      // the integrand of each row as the coefficients of w and of grad w
      S Bw[nc], Bg[nc][nS];
      for (int i = 0; i < nc; ++i)
      {
        const bool isP = i == pr;
        for (int I = 0; I < nS; ++I)
        {
          S s = S(0.0);
          if (isP || !nonconservative) s -= T.f[i][I];
          for (int d = 0; d < nc; ++d)
            for (int Jx = 0; Jx < nS; ++Jx)
              if (r2p::stored<Co>(i, d, I, Jx)) r2p::madd(s, T.a[i][d][I][Jx], gU[d][Jx]);
          Bg[i][I] = s;
        }
        if (!isP)
        {
          S s = mt[i] + T.r[i];
          if constexpr (nonconservative) s = s + H[i];
          else s = s + T.H[i];
          Bw[i] = s;
        }
        else
          Bw[i] = S(0.0);
        // the subgrid error: sum_e s_ei (-tau_e R_e)(-sum_I A_I[e][i] d_I w)
        for (int e = 0; e < nc; ++e)
        {
          const double scale = isP ? 1.0 : (e == pr ? P.MOMENTUM_SGE * P.PRESSURE_SGE : P.MOMENTUM_SGE * P.VELOCITY_SGE);
          if (scale == 0.0) continue;
          const S se = sge[e] * scale;
          for (int I = 0; I < nS; ++I) r2p::madd<-1>(Bg[i][I], se, A[I][e][i]);
        }
        if (!isP)
        {
          int k = 0;
          for (int kk = 0; kk < nS; ++kk)
            if (Co::vel[kk] == i) k = kk;
          const double nu_sc = Co::scLagged ? f[V::numDiff_last + k] : q_numDiff[q];
          for (int I = 0; I < nS; ++I) r2p::madd(Bg[i][I], gU[i][I], nu_sc);
        }
      }
      if constexpr (affine)
      {
        r2p::contractW<S, nc, nD>(Bw, w_dV, R, J);
        for (int i = 0; i < nc; ++i)
          for (int I = 0; I < nS; ++I) r2p::madd(BgSum[i][I], Bg[i][I], dV);
        for (int a = 0; a < nD; ++a)
          for (int I = 0; I < nS; ++I) gwE[a][I] = G.gw[a][I];
      }
      else
        r2p::contract<S, nc, nS, nD>(Bw, Bg, w_dV, gw_dV, R, J);
    }
    if constexpr (affine) r2p::contractG<S, nc, nS, nD>(BgSum, gwE, R, J);
  }

  // vmsExteriorFace (vms_faces.h), kJ: also J. R and J are written (not added to).
  template <class Co, class Space, bool kJ>
  ADRH_FN void vmsExteriorFaceSplit(const Co &C, const VMSFaceParams &P, const double *X, const double *ue, int k, int nQf, const double *xi,
                                    const double *qwf, const double *ff, double *R, double *J, double *flux, double *vel)
  {
    using r2p::val;
    constexpr int nS = Space::nS, nD = Space::nDOF, nc = Co::nc, N = nc * nD;
    static_assert(Co::nSpace == nS && nc == nS + 1, "a pressure and nS velocities");
    static_assert(Co::facesAvailable, "faces generated for the non-conservative form only");
    using S = std::conditional_t<kJ, SDual<N>, double>;
    using F = VMSFaceFields<nS, Co::nFields>;
    constexpr int pr = Co::pressure;
    for (int kk = 0; kk < nc * nD; ++kk) R[kk] = 0.0;
    if constexpr (kJ)
      for (int kk = 0; kk < nc * nD * N; ++kk) J[kk] = 0.0;
    for (int q = 0; q < nQf; ++q)
    {
      const double *f = ff + q * F::nFields;
      PointGeometry<Space> G;
      G.compute(X, xi + q * nS);
      double n[3], vn;
      G.faceNormal(k, n, vn);
      const double dS = qwf[q] * vn;
      double hn = 0.0;
      for (int I = 0; I < nS; ++I)
        for (int K = 0; K < nS; ++K)
        {
          double Gm = 0.0;
          for (int L = 0; L < nS; ++L) Gm += G.Jinv[L][I] * G.Jinv[L][K];
          hn += n[I] * Gm * n[K];
        }
      hn = 1.0 / std::sqrt(hn + 1.0e-16);
      const double penalty = (Co::penalty >= 0.0 ? Co::penalty : P.C_b) / hn;
      S U[nc], gU[nc][nS];
      r2p::trace<S, nc, nS, nD>(ue, G.w, G.gw, U, gU);
      FlowTerms<S, nc, nS> T;
      C.template evaluate<S>(f, G.x, U, gU, T);
      auto isDOF = [&](int kk) { return f[F::isDOF + kk] == 1.0; };
      auto isDiffFlux = [&](int kk) { return f[F::isDiffFlux + kk] == 1.0; };
      auto bcu = [&](int kk) { return isDOF(kk) ? S(f[F::bc + kk]) : U[Co::vel[kk]]; };
      const bool dofP = f[F::isDOF_p] == 1.0;
      const S bc_p = dofP ? S(f[F::bc_p]) : U[pr];
      const int c0 = Co::vel[0];
      S s = S(0.0);
      const double inv_cp = 1.0 / val(T.df[pr][c0][0]);
      for (int I = 0; I < nS; ++I) s = s + (T.df[c0][c0][I] - T.dm[c0] * U[c0] * T.df[pr][c0][I] * inv_cp) * n[I];
      S flux_mass = S(0.0);
      for (int I = 0; I < nS; ++I) flux_mass = flux_mass + T.f[pr][I] * n[I];
      double vI[nS];
      for (int I = 0; I < nS; ++I) vI[I] = val(T.f[pr][I]);
      if (f[F::isAdvFlux_p] == 1.0)
      {
        for (int I = 0; I < nS; ++I) vI[I] += (f[F::bc_flux_mass] - val(flux_mass)) * n[I];
        flux_mass = S(f[F::bc_flux_mass]);
      }
      const double cp = val(T.df[pr][c0][0]);
      flux[q] = val(flux_mass);
      for (int kk = 0; kk < nS; ++kk) vel[q * nS + kk] = vI[kk] / cp;
      S Bw[nc], Bg[nc][nS];
      for (int i = 0; i < nc; ++i)
        for (int I = 0; I < nS; ++I) Bg[i][I] = S(0.0);
      Bw[pr] = flux_mass;
      for (int kk = 0; kk < nS; ++kk)
      {
        const int c = Co::vel[kk];
        S fm = S(0.0);
        if (val(s) < 0.0) fm = (S(isDOF(kk) ? f[F::bc + kk] : 0.0) - U[c]) * s;
        if (dofP)
        {
          S pc = S(0.0);
          for (int I = 0; I < nS; ++I) pc = pc + (T.df[c][pr][I] - T.dm[c] * U[c] * T.df[pr][pr][I] * inv_cp + T.dH[c][pr][I] * inv_cp) * n[I];
          fm = fm + pc * (bc_p - U[pr]);
        }
        if (f[F::isAdvFlux + kk] == 1.0) fm = S(f[F::bc_flux_adv + kk]);
        S w = fm;
        for (int kd = 0; kd < nS; ++kd)
        {
          const int d = Co::vel[kd];
          if (isDiffFlux(kd))
          {
            if (kk == kd) w = w + S(f[F::bc_flux_diff + kk]);
          }
          else if (isDOF(kd))
          {
            S fl = S(0.0);
            double ma = 0.0;
            for (int I = 0; I < nS; ++I)
              for (int Jx = 0; Jx < nS; ++Jx)
                if (Co::aStored(c, d, I, Jx))
                {
                  fl = fl + (-T.a[c][d][I][Jx] * gU[d][Jx]) * n[I];
                  ma = std::fmax(ma, val(T.a[c][d][I][Jx]));
                }
            w = w + (fl + (U[d] - bcu(kd)) * (ma * penalty));
          }
        }
        Bw[c] = w;
        // the adjoint consistency term
        for (int kd = 0; kd < nS; ++kd)
        {
          const double on = (1.0 - f[F::isDiffFlux + kk]) * f[F::isDOF + kd] * Co::adjointSigma;
          if (on == 0.0) continue;
          const int d = Co::vel[kd];
          const S jump = (U[d] - bcu(kd)) * on;
          for (int I = 0; I < nS; ++I)
            for (int Jx = 0; Jx < nS; ++Jx)
              if (Co::aStored(d, c, Jx, I)) Bg[c][I] = Bg[c][I] + jump * T.a[d][c][Jx][I] * n[Jx];
        }
      }
      double w_dS[nD], gw_dS[nD][nS];
      for (int a = 0; a < nD; ++a)
      {
        w_dS[a] = G.w[a] * dS;
        for (int I = 0; I < nS; ++I) gw_dS[a][I] = G.gw[a][I] * dS;
      }
      r2p::contract<S, nc, nS, nD>(Bw, Bg, w_dS, gw_dS, R, J);
    }
  }
} // namespace adrh
