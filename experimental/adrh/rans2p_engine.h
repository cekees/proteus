// RANS2P's residual and Jacobian calls answered in one C++ call (C18 engine-2 B1): what engine_rans2p.py did in numpy around the
// generated functors (the gather of nodes, dofs and per-point fields, the scatter into globalResidual and globalJacobian through
// proteus's dof and CSR maps, the point and face outputs), here a loop over the elements and the exterior faces, around
// rans2p_vms.h's split element and face (the residual call evaluates no derivative).
//
// rans2p_call<Co, Space, kJ>(d): d is the kernel's argument dict (for the Jacobian: the residual call's merged with the Jacobian's).
// The arrays and scalars read and written are engine_rans2p.py's (its docstring lists them); the decision which functor (lag state,
// porosity) and whether the call is covered stays in engine_rans2p.py.
#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include "rans2p_vms.h"

namespace adrh
{
  namespace r2e
  {
    namespace py = pybind11;

    // a numeric array of any of the kernel's dtypes (float64, int32, int64), read as double or long
    struct View
    {
      const void *p = nullptr;
      char kind = 'f';
      int size = 8;
      std::vector<py::ssize_t> shape;
      std::size_t n = 0;
      inline double d(std::size_t i) const
      {
        if (kind == 'f') return static_cast<const double *>(p)[i];
        return size == 4 ? (double)static_cast<const std::int32_t *>(p)[i] : (double)static_cast<const std::int64_t *>(p)[i];
      }
      inline long l(std::size_t i) const
      {
        if (kind == 'f') return (long)static_cast<const double *>(p)[i];
        return size == 4 ? (long)static_cast<const std::int32_t *>(p)[i] : (long)static_cast<const std::int64_t *>(p)[i];
      }
      inline bool i32() const { return kind == 'i' && size == 4; }
      inline std::size_t row() const { return shape.empty() || shape[0] == 0 ? 0 : n / shape[0]; }
    };

    struct Args
    {
      py::dict d;
      std::vector<py::object> keep;   // the arrays a view points into
      py::object get(const char *key) const
      {
        py::str k(key);
        if (!d.contains(k)) throw std::invalid_argument(std::string("rans2p_engine: the call's arguments have no '") + key + "'");
        return d[k];
      }
      View view(const char *key)
      {
        py::object o = get(key);
        if (!py::isinstance<py::array>(o)) throw std::invalid_argument(std::string("rans2p_engine: '") + key + "' is not an array");
        py::array a = py::reinterpret_borrow<py::array>(o);
        if (!(a.flags() & py::array::c_style)) throw std::invalid_argument(std::string("rans2p_engine: '") + key + "' is not C-contiguous");
        const char k = a.dtype().kind();
        if (!((k == 'f' && a.itemsize() == 8) || (k == 'i' && (a.itemsize() == 4 || a.itemsize() == 8))))
          throw std::invalid_argument(std::string("rans2p_engine: '") + key + "' must be float64, int32 or int64");
        keep.push_back(o);
        View v;
        v.p = a.data();
        v.kind = k;
        v.size = (int)a.itemsize();
        v.shape.assign(a.shape(), a.shape() + a.ndim());
        v.n = (std::size_t)a.size();
        return v;
      }
      double *out(const char *key, std::vector<py::ssize_t> *shape = nullptr)
      {
        py::object o = get(key);
        py::array a = py::reinterpret_borrow<py::array>(o);
        if (!py::isinstance<py::array>(o) || a.dtype().kind() != 'f' || a.itemsize() != 8 || !(a.flags() & py::array::c_style) ||
            !a.writeable())
          throw std::invalid_argument(std::string("rans2p_engine: '") + key + "' must be a writeable C-contiguous float64 array");
        keep.push_back(o);
        if (shape) shape->assign(a.shape(), a.shape() + a.ndim());
        return static_cast<double *>(a.mutable_data());
      }
      double scalar(const char *key) const
      {
        py::object o = get(key);
        if (py::isinstance<py::array>(o)) return py::reinterpret_borrow<py::array>(o).attr("ravel")().attr("__getitem__")(0).cast<double>();
        return o.cast<double>();
      }
    };

    inline double clip01(double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }
  } // namespace r2e

  // One call. kJ = false: the residual and its outputs; kJ = true: globalJacobian only.
  template <class Co, class Space, bool kJ>
  void rans2p_call(pybind11::dict dict)
  {
    namespace py = pybind11;
    using r2e::View;
    constexpr int nS = Space::nS, nD = Space::nDOF, nc = Co::nc, N = nc * nD;
    static_assert(nc == nS + 1 && Co::pressure == nS, "the functor's order: v_0, .., p");
    constexpr bool porous = Co::nFields == 2;
    using EF = VMSFields<nS, Co::nFields>;
    using FF = VMSFaceFields<nS, Co::nFields>;
    static const char *comps[4] = {"p", "u", "v", "w"};
    r2e::Args A{dict, {}};
    const View l2g = A.view("mesh_l2g"), nodes = A.view("mesh_dof"), xref = A.view("x_ref"), dVref = A.view("dV_ref"),
               hE = A.view("elementDiameter"), vf = A.view("vf"), dVlast_in = A.view("q_dV_last");
    const int nE = (int)l2g.shape[0], nQ = (int)dVref.n;
    if ((int)l2g.shape[1] != nD) throw std::invalid_argument("rans2p_engine: mesh_l2g is not P1 of this dimension");
    const int xrefStride = (int)xref.row();
    double *q_dV = A.out("q_dV"), *q_dV_last = A.out("q_dV_last");
    View por;
    if (porous) por = A.view("q_porosity");
    View beta[3], ndl[3];
    View dof[4];
    long off[4], stride[4];
    for (int k = 0; k < nS; ++k)
    {
      beta[k] = A.view((std::string("q_mom_") + comps[k + 1] + "_acc_beta_bdf").c_str());
      ndl[k] = A.view((std::string("q_numDiff_") + comps[k + 1] + "_last").c_str());
    }
    for (int c = 0; c <= nS; ++c)
    {
      dof[c] = A.view((std::string(comps[c]) + "_dof").c_str());
      off[c] = (long)A.scalar((std::string("offset_") + comps[c]).c_str());
      stride[c] = (long)A.scalar((std::string("stride_") + comps[c]).c_str());
    }
    const View vsge = A.view("q_velocity_sge");
    const int vsgeStride = (int)vsge.shape.back();
    const VMSParams P{A.scalar("alphaBDF"), A.scalar("Ct_sge"), A.scalar("Cd_sge"), A.scalar("hFactor"), A.scalar("MOMENTUM_SGE"),
                      A.scalar("PRESSURE_SGE"), A.scalar("VELOCITY_SGE"), 0};
    double qp[64 * 3];
    if (nQ > 64) throw std::invalid_argument("rans2p_engine: more than 64 quadrature points");
    for (int q = 0; q < nQ; ++q)
      for (int I = 0; I < nS; ++I) qp[q * nS + I] = xref.d((std::size_t)q * xrefStride + I);
    double qw[64];
    for (int q = 0; q < nQ; ++q) qw[q] = dVref.d(q);

    // outputs
    double *G = nullptr, *r = nullptr, *save = nullptr, *q_vel = nullptr, *q_acc[3] = {}, *q_mass_adv = nullptr, *q_nd[3] = {},
           *q_cfl = nullptr, *q_rho = nullptr;
    int velStride = 0, advStride = 0;
    View rowsE[4][4], colsE[4][4];
    if constexpr (kJ)
    {
      G = A.out("globalJacobian");
      for (int i = 0; i <= nS; ++i)
        for (int j = 0; j <= nS; ++j)
        {
          const std::string s = std::string(comps[i]) + "_" + comps[j];
          rowsE[i][j] = A.view(("csrRowIndeces_" + s).c_str());
          colsE[i][j] = A.view(("csrColumnOffsets_" + s).c_str());
        }
    }
    else
    {
      std::vector<py::ssize_t> sh;
      r = A.out("globalResidual");
      save = A.out("elementResidual_p_save");
      q_vel = A.out("q_velocity", &sh);
      velStride = (int)sh.back();
      for (int k = 0; k < nS; ++k) q_acc[k] = A.out((std::string("q_mom_") + comps[k + 1] + "_acc").c_str());
      q_mass_adv = A.out("q_mass_adv", &sh);
      advStride = (int)sh.back();
      for (int k = 0; k < 3; ++k) q_nd[k] = A.out((std::string("q_numDiff_") + comps[k + 1]).c_str());
      q_cfl = A.out("q_cfl");
      q_rho = A.out("q_rho");
    }
    const double rho_0 = kJ ? 0.0 : A.scalar("rho_0"), rho_1 = kJ ? 0.0 : A.scalar("rho_1");

    // ---- the elements
    {
      constexpr int nF = EF::nFields;
      double X[nD * 3], ue[N], fq[64 * nF], Re[N], Je[kJ ? N * N : 1], qv[64 * nS], qnd[64], qcfl[64];
      long gdof[4][nD];
      for (int e = 0; e < nE; ++e)
      {
        for (int b = 0; b < nD; ++b)
        {
          const long nb = l2g.l((std::size_t)e * nD + b);
          for (int I = 0; I < 3; ++I) X[b * 3 + I] = nodes.d((std::size_t)nb * 3 + I);
          for (int c = 0; c <= nS; ++c)
          {
            const long g = off[c] + stride[c] * nb;
            gdof[c][b] = g;
          }
          // the functor's order (v_0, .., p) from proteus's (p, u, v, w); the dofs read from each component's own array
          for (int k = 0; k < nS; ++k) ue[k * nD + b] = dof[k + 1].d(nb);
          ue[nS * nD + b] = dof[0].d(nb);
        }
        // the volume (|det J| times the reference weights) and the first call's sentinel of the volume history
        double det;
        {
          double Jm[3][3];
          for (int I = 0; I < nS; ++I)
            for (int K = 0; K < nS; ++K) Jm[I][K] = X[(K + 1) * 3 + I] - X[I];
          if constexpr (nS == 2) det = Jm[0][0] * Jm[1][1] - Jm[0][1] * Jm[1][0];
          else
            det = Jm[0][0] * (Jm[1][1] * Jm[2][2] - Jm[1][2] * Jm[2][1]) - Jm[0][1] * (Jm[1][0] * Jm[2][2] - Jm[1][2] * Jm[2][0]) +
                  Jm[0][2] * (Jm[1][0] * Jm[2][1] - Jm[1][1] * Jm[2][0]);
          det = std::fabs(det);
        }
        for (int q = 0; q < nQ; ++q)
        {
          const std::size_t eq = (std::size_t)e * nQ + q;
          const double dV = det * qw[q];
          q_dV[eq] = dV;
          if (q_dV_last[eq] <= -100.0) q_dV_last[eq] = dV;
          double *f = fq + q * nF;
          int m = 0;
          f[m++] = r2e::clip01(vf.d(eq));
          if (porous) f[m++] = por.d(eq);
          f[EF::dV_last] = q_dV_last[eq];
          for (int k = 0; k < nS; ++k)
          {
            f[EF::beta + k] = beta[k].d(eq);
            f[EF::numDiff_last + k] = ndl[k].d(eq);
            f[EF::v_sge + k] = vsge.d(eq * vsgeStride + k);
          }
        }
        vmsElementSplit<Co, Space, kJ>(Co{}, P, X, ue, nQ, qp, qw, fq, hE.d(e), Re, Je, qv, qnd, qcfl);
        // functor row/column (component k of the functor) -> proteus's component: velocities k -> k + 1, the pressure nS -> 0
        auto pc = [](int k) { return k == nS ? 0 : k + 1; };
        if constexpr (kJ)
        {
          for (int i = 0; i < nc; ++i)
            for (int j = 0; j < nc; ++j)
            {
              const int ci = pc(i), cj = pc(j);
              const View &rw = rowsE[ci][cj], &cl = colsE[ci][cj];
              const double *Jb = Je + i * nD * N + j * nD;
              if (rw.i32() && cl.i32())
              {
                const std::int32_t *rp = static_cast<const std::int32_t *>(rw.p) + (std::size_t)e * nD,
                                   *cp = static_cast<const std::int32_t *>(cl.p) + (std::size_t)e * nD * nD;
                for (int a = 0; a < nD; ++a)
                {
                  double *Gr = G + rp[a];
                  for (int b = 0; b < nD; ++b) Gr[cp[a * nD + b]] += Jb[a * N + b];
                }
              }
              else
                for (int a = 0; a < nD; ++a)
                {
                  const long row = rw.l((std::size_t)e * nD + a);
                  for (int b = 0; b < nD; ++b) G[row + cl.l(((std::size_t)e * nD + a) * nD + b)] += Jb[a * N + b];
                }
            }
        }
        else
        {
          for (int i = 0; i < nc; ++i)
            for (int a = 0; a < nD; ++a) r[gdof[pc(i)][a]] += Re[i * nD + a];
          for (int a = 0; a < nD; ++a) save[(std::size_t)e * nD + a] = Re[nS * nD + a];
          for (int q = 0; q < nQ; ++q)
          {
            const std::size_t eq = (std::size_t)e * nQ + q;
            const double th = porous ? por.d(eq) : 1.0;
            for (int k = 0; k < nS; ++k)
            {
              q_vel[eq * velStride + k] = qv[q * nS + k];
              q_acc[k][eq] = qv[q * nS + k];
              q_mass_adv[eq * advStride + k] = qv[q * nS + k] * (porous ? th : 1.0);
            }
            for (int k = 0; k < 3; ++k) q_nd[k][eq] = qnd[q];
            q_cfl[eq] = qcfl[q];
            const double H = r2e::clip01(vf.d(eq));
            q_rho[eq] = rho_0 * (1.0 - H) + rho_1 * H;
          }
        }
      }
    }

    // ---- the exterior faces the partitioner flagged 1 (the kernel skips the others)
    {
      constexpr int nFF = FF::nFields;
      const long nExt = (long)A.scalar("nExteriorElementBoundaries_global");
      const View extArr = A.view("exteriorElementBoundariesArray"), flags = A.view("boundaryFlags"), ebE = A.view("elementBoundaryElementsArray"),
                 ebLocal = A.view("elementBoundaryLocalElementBoundariesArray"), trace = A.view("vel_trial_trace_ref"), dSref = A.view("dS_ref"),
                 vfe = A.view("ebqe_vf_ext");
      const int nQf = (int)dSref.n;
      if (nQf > 16) throw std::invalid_argument("rans2p_engine: more than 16 face quadrature points");
      const int traceStride = (int)trace.shape.back(), nFacesRef = (int)(trace.n / ((std::size_t)nQf * traceStride));
      std::vector<double> xi((std::size_t)nFacesRef * nQf * nS);
      for (int k = 0; k < nFacesRef * nQf; ++k)
        for (int I = 0; I < nS; ++I) xi[(std::size_t)k * nS + I] = trace.d((std::size_t)k * traceStride + 1 + I);
      double qwf[16];
      for (int q = 0; q < nQf; ++q) qwf[q] = dSref.d(q);
      View porf;
      if (porous) porf = A.view("ebqe_porosity_ext");
      const View isDOFp = A.view("isDOFBoundary_p"), isAdvp = A.view("isAdvectiveFluxBoundary_p"), bcp = A.view("ebqe_bc_p_ext"),
                 bcfm = A.view("ebqe_bc_flux_mass_ext");
      View isDOF[3], isAdv[3], isDiff[3], bc[3], bcAdv[3], bcDiff[3];
      for (int k = 0; k < nS; ++k)
      {
        const std::string c = comps[k + 1];
        isDOF[k] = A.view(("isDOFBoundary_" + c).c_str());
        isAdv[k] = A.view(("isAdvectiveFluxBoundary_" + c).c_str());
        isDiff[k] = A.view(("isDiffusiveFluxBoundary_" + c).c_str());
        bc[k] = A.view(("ebqe_bc_" + c + "_ext").c_str());
        bcAdv[k] = A.view(("ebqe_bc_flux_mom_" + c + "_adv_ext").c_str());
        bcDiff[k] = A.view(("ebqe_bc_flux_" + c + "_diff_ext").c_str());
      }
      const VMSFaceParams PF{A.scalar("C_b")};
      double *flux = nullptr, *ebqe_vel = nullptr;
      int evStride = 0;
      View colsEb[4][4];
      if constexpr (kJ)
      {
        for (int i = 0; i <= nS; ++i)
          for (int j = 0; j <= nS; ++j) colsEb[i][j] = A.view((std::string("csrColumnOffsets_eb_") + comps[i] + "_" + comps[j]).c_str());
      }
      else
      {
        std::vector<py::ssize_t> sh;
        flux = A.out("flux");
        ebqe_vel = A.out("ebqe_velocity", &sh);
        evStride = (int)sh.back();
      }
      double X[nD * 3], ue[N], ff[16 * nFF], Rf[N], Jf[kJ ? N * N : 1], fl[16], vel[16 * nS];
      auto pc = [](int k) { return k == nS ? 0 : k + 1; };
      for (long ex = 0; ex < nExt; ++ex)
      {
        const long ebN = extArr.l(ex);
        if (flags.l(ebN) < 1) continue;
        const long e = ebE.l((std::size_t)ebN * 2);
        const int kf = (int)ebLocal.l((std::size_t)ebN * 2);
        for (int b = 0; b < nD; ++b)
        {
          const long nb = l2g.l((std::size_t)e * nD + b);
          for (int I = 0; I < 3; ++I) X[b * 3 + I] = nodes.d((std::size_t)nb * 3 + I);
          for (int k = 0; k < nS; ++k) ue[k * nD + b] = dof[k + 1].d(nb);
          ue[nS * nD + b] = dof[0].d(nb);
        }
        for (int q = 0; q < nQf; ++q)
        {
          const std::size_t eq = (std::size_t)ex * nQf + q;
          double *f = ff + q * nFF;
          int m = 0;
          f[m++] = r2e::clip01(vfe.d(eq));
          if (porous) f[m++] = porf.d(eq);
          f[FF::isDOF_p] = isDOFp.d(eq);
          f[FF::isAdvFlux_p] = isAdvp.d(eq);
          f[FF::bc_p] = bcp.d(eq);
          f[FF::bc_flux_mass] = bcfm.d(eq);
          for (int k = 0; k < nS; ++k)
          {
            f[FF::isDOF + k] = isDOF[k].d(eq);
            f[FF::isAdvFlux + k] = isAdv[k].d(eq);
            f[FF::isDiffFlux + k] = isDiff[k].d(eq);
            f[FF::bc + k] = bc[k].d(eq);
            f[FF::bc_flux_adv + k] = bcAdv[k].d(eq);
            f[FF::bc_flux_diff + k] = bcDiff[k].d(eq);
          }
        }
        vmsExteriorFaceSplit<Co, Space, kJ>(Co{}, PF, X, ue, kf, nQf, xi.data() + (std::size_t)kf * nQf * nS, qwf, ff, Rf, Jf, fl, vel);
        if constexpr (kJ)
        {
          for (int i = 0; i < nc; ++i)
            for (int j = 0; j < nc; ++j)
            {
              const int ci = pc(i), cj = pc(j);
              const View &rw = rowsE[ci][cj], &cl = colsEb[ci][cj];
              const std::size_t base = (std::size_t)ebN * cl.row();
              for (int a = 0; a < nD; ++a)
              {
                const long row = rw.l((std::size_t)e * nD + a);
                for (int b = 0; b < nD; ++b) G[row + cl.l(base + (std::size_t)a * nD + b)] += Jf[(i * nD + a) * N + j * nD + b];
              }
            }
        }
        else
        {
          for (int i = 0; i < nc; ++i)
            for (int a = 0; a < nD; ++a)
            {
              const long nb = l2g.l((std::size_t)e * nD + a);
              r[off[pc(i)] + stride[pc(i)] * nb] += Rf[i * nD + a];
            }
          for (int a = 0; a < nD; ++a) save[(std::size_t)e * nD + a] += Rf[nS * nD + a];
          for (int q = 0; q < nQf; ++q)
          {
            flux[(std::size_t)ebN * nQf + q] = fl[q];
            for (int k = 0; k < nS; ++k) ebqe_vel[((std::size_t)ex * nQf + q) * evStride + k] = vel[q * nS + k];
          }
        }
      }
    }
    if constexpr (!kJ)
      for (const char *k : {"isActiveElement", "isActiveDOF_p", "isActiveDOF_vel", "isActiveR"}) A.get(k).attr("fill")(1);
  }
} // namespace adrh
