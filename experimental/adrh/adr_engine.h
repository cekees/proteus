// The ADR family on the engine (C18 family 4, engine-2 row B3): proteus's Richards, ADR and TADR kernel calls answered by the engine's
// element kernel (engine.h, elementSpaceOne over a Terms functor) from the arguments proteus hands its kernel. What driver.cpp does for
// the level-set four (gather, element kernel, exterior faces per kind, scatter into proteus's CSR), for the scalar transport models.
//
// One call answers one `calculateResidual` / `calculateJacobian` of the proteus kernel. The coefficient functors are the engine's: the
// Mualem-van Genuchten and Brooks-Corey closures of richards.h (with the air-entry modification proteus's VG_AIR_ENTRY selects), the
// conductivity per material and per point (KWs / mu), the density per point (rho exp(beta psi)), and the BDF mass term
// m_t = alphaBDF m + beta_q as the functor's reaction (proteus's ck.bdf: the history beta_q is the kernel's q_m_betaBDF). What a call
// needs that is not here (an edge-based scheme, Theta < 1, VMS, a moving domain ...) is refused by the caller (engine_adr.py `supported`).
#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "engine.h"
#include "richards.h"

namespace adrh
{
namespace fam4
{
namespace py = pybind11;

// ---- argument access (a mapping of the kernel's names to numpy arrays and Python scalars) ----------------------------------------
struct Index
{
  const void *p = nullptr;
  bool wide = false;
  inline long operator[](std::size_t i) const { return wide ? (long)static_cast<const std::int64_t *>(p)[i] : (long)static_cast<const std::int32_t *>(p)[i]; }
};

class Args
{
 public:
  explicit Args(py::object d) : d_(std::move(d)) {}
  py::object raw(const char *key) const
  {
    try
    {
      return d_[py::str(key)];
    }
    catch (py::error_already_set &)
    {
      throw std::invalid_argument(std::string("the call's arguments have no '") + key + "'");
    }
  }
  py::array arr(const char *key) const
  {
    py::object o = raw(key);
    if (!py::isinstance<py::array>(o)) throw std::invalid_argument(std::string("'") + key + "' is not an array");
    py::array a = py::reinterpret_borrow<py::array>(o);
    if (!(a.flags() & py::array::c_style)) throw std::invalid_argument(std::string("'") + key + "' is not C-contiguous");
    return a;
  }
  double *d(const char *key, std::vector<py::ssize_t> *shape = nullptr) const
  {
    py::array a = arr(key);
    if (a.dtype().kind() != 'f' || a.itemsize() != 8) throw std::invalid_argument(std::string("'") + key + "' must be float64");
    if (shape) shape->assign(a.shape(), a.shape() + a.ndim());
    return static_cast<double *>(a.mutable_data());
  }
  int *i32(const char *key) const
  {
    py::array a = arr(key);
    if (a.dtype().kind() != 'i' || a.itemsize() != 4) throw std::invalid_argument(std::string("'") + key + "' must be int32");
    return static_cast<int *>(a.mutable_data());
  }
  Index idx(const char *key) const
  {
    py::array a = arr(key);
    Index r;
    r.p = a.data();
    if (a.dtype().kind() == 'i' && a.itemsize() == 4) r.wide = false;
    else if (a.dtype().kind() == 'i' && a.itemsize() == 8) r.wide = true;
    else throw std::invalid_argument(std::string("'") + key + "' must be int32 or int64");
    return r;
  }
  double scalar(const char *key) const { return raw(key).cast<double>(); }
  long iscalar(const char *key) const { return raw(key).cast<long>(); }

 private:
  py::object d_;
};

// ---- what a call shares: mesh, P1 basis at the points, dof maps, faces, CSR ------------------------------------------------------
template <class S>
struct Call
{
  static constexpr int nS = S::nS, nD = S::nDOF;
  Args A;
  bool jacobian;
  int nE = 0, nQ = 0, nQf = 0, nExt = 0;
  Index mesh_l2g, u_l2g, extFaces, faceElements, faceLocal, csrRows, csrCols, csrColsEb;
  long offset = 0, stride = 1;
  double *mesh_dof = nullptr, *u_dof = nullptr, *dV_ref = nullptr, *dS_ref = nullptr, *R = nullptr, *G = nullptr;
  std::vector<double> qp, xiRef, psiF;   // element points (nQ, nS); face points (nD faces, nQf, nS) and the basis there (nD, nQf, nD)

  Call(py::object d, bool jac) : A(std::move(d)), jacobian(jac)
  {
    std::vector<py::ssize_t> sh;
    mesh_l2g = A.idx("mesh_l2g");
    py::array l2g = A.arr("mesh_l2g");
    nE = (int)l2g.shape(0);
    if ((int)l2g.shape(1) != nD) throw std::invalid_argument("mesh_l2g: not a P1 element of this dimension");
    u_l2g = A.idx("u_l2g");
    mesh_dof = A.d("mesh_dof");
    u_dof = A.d("u_dof");
    dV_ref = A.d("dV_ref", &sh);
    nQ = (int)sh[0];
    const double *ut = A.d("u_trial_ref", &sh);
    if ((int)sh[1] != nD) throw std::invalid_argument("u_trial_ref: not P1");
    qp.resize((std::size_t)nQ * nS);
    for (int q = 0; q < nQ; ++q)
      for (int I = 0; I < nS; ++I) qp[q * nS + I] = ut[q * nD + 1 + I];      // P1: the basis values are the barycentric coordinates
    offset = A.iscalar("offset_u");
    stride = A.iscalar("stride_u");
    nExt = (int)A.iscalar("nExteriorElementBoundaries_global");
    extFaces = A.idx("exteriorElementBoundariesArray");
    faceElements = A.idx("elementBoundaryElementsArray");
    faceLocal = A.idx("elementBoundaryLocalElementBoundariesArray");
    const double *xi = A.d("u_trial_trace_ref", &sh);                         // (nD faces, nQf, nD)
    nQf = (int)sh[1];
    dS_ref = A.d("dS_ref");
    xiRef.resize((std::size_t)nD * nQf * nS);
    psiF.assign(xi, xi + (std::size_t)nD * nQf * nD);
    for (int k = 0; k < nD; ++k)
      for (int q = 0; q < nQf; ++q)
        for (int I = 0; I < nS; ++I) xiRef[(k * nQf + q) * nS + I] = xi[(k * nQf + q) * nD + 1 + I];
    if (jacobian)
    {
      G = A.d("globalJacobian");
      csrRows = A.idx("csrRowIndeces_u_u");
      csrCols = A.idx("csrColumnOffsets_u_u");
      csrColsEb = A.idx("csrColumnOffsets_eb_u_u");
    }
    else
      R = A.d("globalResidual");
  }
  void gather(int e, double *X, double *ue) const
  {
    for (int j = 0; j < nD; ++j)
    {
      const long node = mesh_l2g[(std::size_t)e * nD + j];
      for (int c = 0; c < 3; ++c) X[j * 3 + c] = mesh_dof[node * 3 + c];
      ue[j] = u_dof[u_l2g[(std::size_t)e * nD + j]];
    }
  }
  void scatterR(int e, const double *Re) const
  {
    for (int i = 0; i < nD; ++i) R[offset + stride * u_l2g[(std::size_t)e * nD + i]] += Re[i];
  }
  void scatterJ(int e, const double *Je) const
  {
    for (int i = 0; i < nD; ++i)
    {
      const long row = csrRows[(std::size_t)e * nD + i];
      for (int j = 0; j < nD; ++j) G[row + csrCols[((std::size_t)e * nD + i) * nD + j]] += Je[i * nD + j];
    }
  }
  // the face block of side 0 (proteus: ebN * 4 * nD * nD + i * nD + j)
  void scatterJFace(int e, long ebN, const double *Jf) const
  {
    for (int i = 0; i < nD; ++i)
    {
      const long row = csrRows[(std::size_t)e * nD + i];
      for (int j = 0; j < nD; ++j) G[row + csrColsEb[(std::size_t)ebN * 4 * nD * nD + i * nD + j]] += Jf[i * nD + j];
    }
  }
};

// ---- Richards ------------------------------------------------------------------------------------------------------------------
// The closure of proteus's Richards.h evaluateCoefficients: PSK_TYPE 0 (van Genuchten-Mualem, with the air-entry modification when
// VG_AIR_ENTRY > 0), 1 and 2 (Brooks-Corey, Burdine / Mualem). Gardner (3) and Hornung-Messing (4) are refused by the caller.
struct Closure
{
  double alpha, n_vg, thetaR, thetaSR, airEntry;
  int psk;
  ADRH_FN void operator()(double u, double &thetaW, double &DthetaW, double &KWr, double &DKWr) const
  {
    const double psiC = -u;
    if (psk == 1 || psk == 2) bcWetting(psiC, alpha, n_vg, thetaR, thetaSR, psk, thetaW, DthetaW, KWr, DKWr);
    else if (airEntry > 0.0)
    {
      if (psiC <= airEntry)
      {
        thetaW = thetaR + thetaSR; DthetaW = 0.0; KWr = 1.0; DKWr = 0.0;
        return;
      }
      const double m_vg = 1.0 - 1.0 / n_vg, pcBar = alpha * airEntry;
      const double Sc = std::pow(1.0 + std::pow(pcBar, n_vg), -m_vg), Vc = 1.0 - std::pow(pcBar, n_vg - 1.0) * Sc;
      vgmWetting(psiC, alpha, n_vg, thetaR, thetaSR, thetaW, DthetaW, KWr, DKWr);
      thetaW = thetaR + (thetaW - thetaR) / Sc;
      DthetaW /= Sc;
      const double krScale = 1.0 / (std::sqrt(Sc) * Vc * Vc);
      KWr *= krScale;
      DKWr *= krScale;
    }
    else vgmWetting(psiC, alpha, n_vg, thetaR, thetaSR, thetaW, DthetaW, KWr, DKWr);
  }
};

// The coefficients at one point: m = rho_t exp(beta u) theta_w, a = rho K_r K_s/mu, f = rho (rho/rho0) K_r K_s/mu g, and the BDF mass
// term as the reaction r = alphaBDF m + beta_q (the engine's own mass term is (m - m_old)/dt; proteus's history is the kernel's array).
template <int nS_>
struct RichardsPoint : DenseMasks
{
  static constexpr int nc = 1, nSpace = nS_;
  static constexpr bool has_mass = false, has_hamiltonian = false;
  Closure cl;
  double Ks[3], g[3], rho0, rhoT, beta, alphaBDF, betaBDF;
  ADRH_FN void coefficients(double u, double &m, double &dm, double f[nS_], double df[nS_], double a[nS_], double da[nS_], double &thetaW) const
  {
    double DthetaW, KWr, DKWr;
    cl(u, thetaW, DthetaW, KWr, DKWr);
    const double rhom = rhoT * std::exp(beta * u), drhom = beta * rhom;
    m = rhom * thetaW;
    dm = -rhom * DthetaW + drhom * thetaW;
    const double rho_ratio = rhom / rho0;
    for (int I = 0; I < nS_; ++I)
    {
      a[I] = rhom * KWr * Ks[I];
      da[I] = (drhom * KWr - rhom * DKWr) * Ks[I];
      f[I] = 0.0;
      df[I] = 0.0;
      f[I] += rhom * rho_ratio * KWr * Ks[I] * g[I];
      df[I] += (drhom * rho_ratio * KWr + rhom * (drhom / rho0) * KWr - rhom * rho_ratio * DKWr) * Ks[I] * g[I];
    }
  }
  ADRH_FN void evaluate(double, const double[3], const double u[1], const double[1][nS_], Terms<1, nS_> &T) const
  {
    double m, dm, f[nS_], df[nS_], a[nS_], da[nS_], thetaW;
    coefficients(u[0], m, dm, f, df, a, da, thetaW);
    T.r[0] = alphaBDF * m + betaBDF;
    T.dr[0][0] = alphaBDF * dm;
    T.phi[0] = u[0];
    T.dphi[0][0] = 1.0;
    for (int I = 0; I < nS_; ++I)
    {
      T.f[0][I] = f[I];
      T.df[0][0][I] = df[I];
      T.a[0][0][I][I] = a[I];
      T.da[0][0][0][I][I] = da[I];
    }
  }
};

// proteus's arguments for one element: the material's closure and K_s, the point's mu, rho and history
template <int nS_>
struct RichardsElement : DenseMasks
{
  static constexpr int nc = 1, nSpace = nS_;
  static constexpr bool has_mass = false, has_hamiltonian = false;
  RichardsPoint<nS_> base;
  const double *mu = nullptr, *rho = nullptr, *betaQ = nullptr;     // this element's points
  ADRH_FN RichardsPoint<nS_> bindPoint(int q) const
  {
    RichardsPoint<nS_> p = base;
    for (int I = 0; I < nS_; ++I) p.Ks[I] = base.Ks[I] / mu[q];
    p.rhoT = rho[q];
    p.betaBDF = betaQ[q];
    return p;
  }
  ADRH_FN void evaluate(double t, const double x[3], const double u[1], const double gu[1][nS_], Terms<1, nS_> &T) const
  {
    bindPoint(0).evaluate(t, x, u, gu, T);
  }
};

template <int nS_>
struct RichardsMesh
{
  static constexpr int nc = 1, nSpace = nS_;
  const int *material;
  const double *alpha, *n_vg, *thetaR, *thetaSR, *KWs, *gravity, *mu, *rho, *betaQ;
  double rho0, beta, alphaBDF, airEntry;
  int psk, nQ, nnz;
  RichardsPoint<nS_> point(int eN) const
  {
    const int s = material[eN];
    RichardsPoint<nS_> p;
    p.cl = Closure{alpha[s], n_vg[s], thetaR[s], thetaSR[s], airEntry, psk};
    for (int I = 0; I < 3; ++I) { p.Ks[I] = I < nS_ ? KWs[s * nnz + I] : 0.0; p.g[I] = I < nS_ ? gravity[I] : 0.0; }
    p.rho0 = rho0; p.rhoT = 1.0; p.beta = beta; p.alphaBDF = alphaBDF; p.betaBDF = 0.0;
    return p;
  }
  RichardsElement<nS_> bindElement(int eN) const
  {
    RichardsElement<nS_> e;
    e.base = point(eN);
    e.mu = mu + (std::size_t)eN * nQ;
    e.rho = rho + (std::size_t)eN * nQ;
    e.betaQ = betaQ + (std::size_t)eN * nQ;
    return e;
  }
};

// One Richards call (STABILIZATION_TYPE 0, Theta 1, VMS 0, fixed mesh; the caller checks): the element integrals through the engine's
// kernel, the exterior faces with proteus's flux rule (Richards.h exteriorNumericalFlux: weak Dirichlet with the given penalty, a
// prescribed flux elsewhere, seepage faces open where the outflow is positive), the point and face outputs of the kernel.
template <class S>
void richardsCall(py::object d, bool jac)
{
  constexpr int nS = S::nS, nD = S::nDOF;
  Call<S> c(std::move(d), jac);
  Args &A = c.A;
  std::vector<py::ssize_t> sh;
  RichardsMesh<nS> M;
  M.material = A.i32("elementMaterialTypes");
  M.alpha = A.d("alpha"); M.n_vg = A.d("n"); M.thetaR = A.d("thetaR"); M.thetaSR = A.d("thetaSR");
  M.KWs = A.d("KWs", &sh);
  M.nnz = nS;
  M.gravity = A.d("gravity");
  M.mu = A.d("q_mu"); M.rho = A.d("q_rho"); M.betaQ = A.d("q_m_betaBDF");
  M.rho0 = A.scalar("rho"); M.beta = A.scalar("beta"); M.alphaBDF = A.scalar("alphaBDF");
  M.airEntry = A.scalar("VG_AIR_ENTRY"); M.psk = (int)A.iscalar("PSK_TYPE");
  M.nQ = c.nQ;
  const double *h = A.d("elementDiameter");
  double *q_m = nullptr, *q_u = nullptr, *q_theta = nullptr, *q_dV = nullptr, *cfl = nullptr, *vel = nullptr, *velc = nullptr, *qvel = nullptr;
  if (!jac)
  {
    q_m = A.d("q_m"); q_u = A.d("q_u"); q_theta = A.d("q_theta"); q_dV = A.d("q_dV"); cfl = A.d("cfl");
    vel = A.d("velocity"); velc = A.d("velocity_couple"); qvel = A.d("q_velocity");
  }
  double X[nD * 3], ue[nD], Re[nD], Je[nD * nD];
  for (int e = 0; e < c.nE; ++e)
  {
    c.gather(e, X, ue);
    if (jac)
    {
      elementSpaceOne<RichardsMesh<nS>, S, false, true>(M, X, ue, nullptr, c.nQ, c.qp.data(), c.dV_ref, 0.0, 0.0, nullptr, Je, e);
      c.scatterJ(e, Je);
      continue;
    }
    elementSpaceOne<RichardsMesh<nS>, S, true, false>(M, X, ue, nullptr, c.nQ, c.qp.data(), c.dV_ref, 0.0, 0.0, Re, nullptr, e);
    c.scatterR(e, Re);
    // the point outputs: u, m, theta, dV, the Darcy velocity -(a/rho) (grad u - (rho/rho0) g) and cfl = |df| / h
    const RichardsElement<nS> Me = M.bindElement(e);
    PointGeometry<S> Gq;
    for (int q = 0; q < c.nQ; ++q)
    {
      Gq.compute(X, c.qp.data() + q * nS);
      double uq = 0.0, gu[nS] = {};
      for (int b = 0; b < nD; ++b)
      {
        uq += ue[b] * Gq.w[b];
        for (int I = 0; I < nS; ++I) gu[I] += ue[b] * Gq.gw[b][I];
      }
      const RichardsPoint<nS> P = Me.bindPoint(q);
      double m, dm, f[nS], df[nS], a[nS], da[nS], thetaW;
      P.coefficients(uq, m, dm, f, df, a, da, thetaW);
      const std::size_t k = (std::size_t)e * c.nQ + q;
      q_m[k] = m; q_u[k] = uq; q_theta[k] = thetaW; q_dV[k] = Gq.adet * c.dV_ref[q];
      const double rhoL = P.rhoT, rhoV = std::fabs(rhoL) > 1.0e-12 ? rhoL : M.rho0, ratio = rhoV / M.rho0;
      double nrm = 0.0;
      for (int I = 0; I < nS; ++I)
      {
        const double v = -((a[I] / rhoV) * (gu[I] - ratio * P.g[I]));
        vel[k * nS + I] = v; velc[k * nS + I] = v; qvel[k * nS + I] = gu[I];
        nrm += df[I] * df[I];
      }
      cfl[k] = std::sqrt(nrm) / h[e];
    }
  }
  // exterior faces
  int *isDOF = A.i32("isDOFBoundary_u");
  const int *isSeep = A.i32("isSeepageFace");
  const bool hold = A.iscalar("SEEPAGE_HOLD") != 0;
  const double *bcU = A.d("ebqe_bc_u_ext"), *bcFlux = A.d("ebqe_bc_flux_ext"), *penalty = A.d("ebqe_penalty_ext");
  const double *muB = A.d("ebqe_mu"), *rhoB = A.d("ebqe_rho");
  double *eFlux = nullptr, *eU = nullptr, *eTheta = nullptr, *eVel = nullptr, *eVelc = nullptr, *seep = nullptr;
  if (!jac)
  {
    eFlux = A.d("ebqe_flux"); eU = A.d("ebqe_u"); eTheta = A.d("ebqe_theta"); eVel = A.d("ebqe_velocity_ext");
    eVelc = A.d("ebqe_velocity_ext_couple"); seep = A.d("anb_seepage_flux_n");
  }
  double seepage = 0.0;
  PointGeometry<S> Gf;
  for (int i = 0; i < c.nExt; ++i)
  {
    const long ebN = c.extFaces[i];
    const int e = (int)c.faceElements[(std::size_t)ebN * 2], k = (int)c.faceLocal[(std::size_t)ebN * 2];
    c.gather(e, X, ue);
    const RichardsPoint<nS> base = M.point(e);
    double Rf[nD] = {}, Jf[nD * nD] = {};
    for (int q = 0; q < c.nQf; ++q)
    {
      const std::size_t kb = (std::size_t)i * c.nQf + q;
      Gf.compute(X, c.xiRef.data() + ((std::size_t)k * c.nQf + q) * nS);
      double nrm[3], vn;
      Gf.faceNormal(k, nrm, vn);
      const double dS = vn * c.dS_ref[q];
      const double *w = c.psiF.data() + ((std::size_t)k * c.nQf + q) * nD;      // proteus's trace basis values
      double u = 0.0, gu[nS] = {};
      for (int b = 0; b < nD; ++b)
      {
        u += ue[b] * w[b];
        for (int I = 0; I < nS; ++I) gu[I] += ue[b] * Gf.gw[b][I];
      }
      RichardsPoint<nS> P = base;
      for (int I = 0; I < nS; ++I) P.Ks[I] = base.Ks[I] / muB[kb];
      P.rhoT = rhoB[kb];
      double m, dm, f[nS], df[nS], a[nS], da[nS], thetaW;
      P.coefficients(u, m, dm, f, df, a, da, thetaW);
      if (jac)
      {
        if (isDOF[kb])
          for (int j = 0; j < nD; ++j)
          {
            double fj = 0.0;
            for (int I = 0; I < nS; ++I)
            {
              fj += df[I] * w[j] * nrm[I];
              fj -= (a[I] * Gf.gw[j][I] + da[I] * w[j] * gu[I]) * nrm[I];
            }
            fj += penalty[kb] * w[j];
            for (int a_ = 0; a_ < nD; ++a_) Jf[a_ * nD + j] += fj * (w[a_] * dS);
          }
        continue;
      }
      const double rhoV = std::fabs(P.rhoT) > 1.0e-12 ? P.rhoT : M.rho0, ratio = rhoV / M.rho0;
      for (int I = 0; I < nS; ++I)
      {
        const double v = -((a[I] / rhoV) * (gu[I] - ratio * P.g[I]));
        eVel[kb * nS + I] = v; eVelc[kb * nS + I] = v;
      }
      double flux;
      const int seepF = isSeep[i];
      if (seepF || isDOF[kb])
      {
        flux = 0.0;
        for (int I = 0; I < nS; ++I) flux += (f[I] - a[I] * gu[I]) * nrm[I];
        const double bc = seepF ? 0.0 : (isDOF[kb] * bcU[kb] + (1 - isDOF[kb]) * u);
        flux += penalty[kb] * (u - bc);
        if (seepF)
        {
          if (hold ? (isDOF[kb] != 0) : (flux > 0.0)) isDOF[kb] = 1;
          else { isDOF[kb] = 0; flux = 0.0; }
        }
      }
      else flux = bcFlux[kb];
      eFlux[kb] = flux; eU[kb] = u; eTheta[kb] = thetaW;
      if (seepF) seepage += flux * dS;
      for (int a_ = 0; a_ < nD; ++a_) Rf[a_] += flux * (w[a_] * dS);
    }
    if (jac) c.scatterJFace(e, ebN, Jf);
    else c.scatterR(e, Rf);
  }
  if (!jac) seep[0] = seepage;
}

// ---- ADR (proteus.kernels.ADR, the plain path: no embedded or immersed boundary) -----------------------------------------------
// Steady linear advection-diffusion-reaction with the coefficients proteus evaluated at the points: q_a (the sparse tensor of
// sd_rowptr / sd_colind), q_v, q_r. The weak form is the engine's (f = v u, a, r, and the lagged shock-capturing viscosity
// q_numDiff_u_last as an isotropic addition to a); the stabilization is ADR.h's: tau (useMetrics: the metric form, else the
// element-diameter form with the diffusive time scale when sgeDiffusion), the SUPG term tau R(u) v.grad w with R(u) = v.grad u + r +
// sgeDiffusion (-div(a grad u)), and the shock-capturing viscosity written to q_numDiff_u.
template <int nS_>
struct ADRPoint : DenseMasks
{
  static constexpr int nc = 1, nSpace = nS_;
  static constexpr bool has_mass = false, has_hamiltonian = false;
  double a[nS_][nS_], v[nS_], r;
  ADRH_FN void evaluate(double, const double[3], const double u[1], const double[1][nS_], Terms<1, nS_> &T) const
  {
    T.r[0] = r;
    T.dr[0][0] = 0.0;
    T.phi[0] = u[0];
    T.dphi[0][0] = 1.0;
    for (int I = 0; I < nS_; ++I)
    {
      T.f[0][I] = v[I] * u[0];
      T.df[0][0][I] = v[I];
      for (int J = 0; J < nS_; ++J)
      {
        T.a[0][0][I][J] = a[I][J];
        T.da[0][0][0][I][J] = 0.0;
      }
    }
  }
};

template <int nS_>
struct ADRSparse
{
  const long *rowptr, *colind;
  int nnz;
  // the dense tensor of one point's sparse entries, and its largest entry (ADR.h's max_a) and largest diagonal entry (diffusionScale)
  void dense(const double *as, double a[nS_][nS_], double &maxA, double &maxDiag) const
  {
    for (int I = 0; I < nS_; ++I)
      for (int J = 0; J < nS_; ++J) a[I][J] = 0.0;
    maxA = 0.0;
    maxDiag = 0.0;
    for (int I = 0; I < nS_; ++I)
      for (long m = rowptr[I]; m < rowptr[I + 1]; ++m)
      {
        a[I][colind[m]] = as[m];
        maxA = std::fmax(maxA, as[m]);
        if (colind[m] == I) maxDiag = std::max(maxDiag, std::fabs(as[m]));
      }
  }
};

template <int nS_>
struct ADRElement : DenseMasks
{
  static constexpr int nc = 1, nSpace = nS_;
  static constexpr bool has_mass = false, has_hamiltonian = false;
  ADRSparse<nS_> sp;
  const double *qa, *qv, *qr, *nd;
  ADRH_FN ADRPoint<nS_> bindPoint(int q) const
  {
    ADRPoint<nS_> p;
    double maxA, maxDiag;
    sp.dense(qa + (std::size_t)q * sp.nnz, p.a, maxA, maxDiag);
    for (int I = 0; I < nS_; ++I)
    {
      p.v[I] = qv[(std::size_t)q * nS_ + I];
      p.a[I][I] += nd[q];
    }
    p.r = qr[q];
    return p;
  }
  ADRH_FN void evaluate(double t, const double x[3], const double u[1], const double gu[1][nS_], Terms<1, nS_> &T) const
  {
    bindPoint(0).evaluate(t, x, u, gu, T);
  }
};

template <int nS_>
struct ADRMesh
{
  static constexpr int nc = 1, nSpace = nS_;
  ADRSparse<nS_> sp;
  const double *qa, *qv, *qr, *nd;
  int nQ;
  ADRElement<nS_> bindElement(int eN) const
  {
    ADRElement<nS_> e;
    e.sp = sp;
    e.qa = qa + (std::size_t)eN * nQ * sp.nnz;
    e.qv = qv + (std::size_t)eN * nQ * nS_;
    e.qr = qr + (std::size_t)eN * nQ;
    e.nd = nd + (std::size_t)eN * nQ;
    return e;
  }
};

template <class S>
void adrCall(py::object d, bool jac)
{
  constexpr int nS = S::nS, nD = S::nDOF;
  Call<S> c(std::move(d), jac);
  Args &A = c.A;
  std::vector<py::ssize_t> sh;
  // the sparse pattern, widened to long
  Index rp = A.idx("sd_rowptr"), ci = A.idx("sd_colind");
  std::vector<long> rowptr(nS + 1), colind;
  for (int I = 0; I <= nS; ++I) rowptr[I] = rp[I];
  for (long m = 0; m < rowptr[nS]; ++m) colind.push_back(ci[m]);
  ADRSparse<nS> sp{rowptr.data(), colind.data(), (int)rowptr[nS]};
  ADRMesh<nS> M;
  M.sp = sp;
  M.qa = A.d("q_a"); M.qv = A.d("q_v"); M.qr = A.d("q_r"); M.nd = A.d("q_numDiff_u_last"); M.nQ = c.nQ;
  const double *h = A.d("elementDiameter"), *aDiv = A.d("q_a_div");
  const double Ct_sge = A.scalar("Ct_sge"), useMetrics = A.scalar("useMetrics"), sge = A.scalar("sgeDiffusion");
  const double sc = A.scalar("shockCapturingDiffusion"), uref = A.scalar("sc_uref"), scBeta = A.scalar("sc_alpha");
  double *numDiff = jac ? nullptr : A.d("q_numDiff_u"), *cfl = jac ? nullptr : A.d("cfl");
  double X[nD * 3], ue[nD], Re[nD], Je[nD * nD];
  PointGeometry<S> Gq;
  for (int e = 0; e < c.nE; ++e)
  {
    c.gather(e, X, ue);
    // the stabilization first: it writes q_numDiff_u, which may be the very array the weak form reads as the lagged viscosity
    double Rs[nD] = {}, Js[nD * nD] = {};
    for (int q = 0; q < c.nQ; ++q)
    {
      Gq.compute(X, c.qp.data() + q * nS);
      const double dV = Gq.adet * c.dV_ref[q];
      const std::size_t k = (std::size_t)e * c.nQ + q;
      double gu[nS] = {};
      for (int b = 0; b < nD; ++b)
        for (int I = 0; I < nS; ++I) gu[I] += ue[b] * Gq.gw[b][I];
      double a[nS][nS], maxA, maxDiag;
      sp.dense(M.qa + k * sp.nnz, a, maxA, maxDiag);
      const double *v = M.qv + k * nS, *ad = aDiv + k * nS;
      double G[nS][nS], GddG = 0.0;
      for (int I = 0; I < nS; ++I)
        for (int J = 0; J < nS; ++J)
        {
          G[I][J] = 0.0;
          for (int K = 0; K < nS; ++K) G[I][J] += Gq.Jinv[K][I] * Gq.Jinv[K][J];
          GddG += G[I][J] * G[I][J];
        }
      double nrmV = 0.0, vGv = 0.0, adv = 0.0, divTerm = 0.0, gGg = 0.0, ngu = 0.0;
      for (int I = 0; I < nS; ++I)
      {
        nrmV += v[I] * v[I];
        adv += v[I] * gu[I];
        divTerm += ad[I] * gu[I];      // P1: the Hessian part of div(a grad u) is zero
        ngu += gu[I] * gu[I];
        for (int J = 0; J < nS; ++J) { vGv += v[I] * G[I][J] * v[J]; gGg += gu[I] * G[I][J] * gu[J]; }
      }
      nrmV = std::sqrt(nrmV);
      const double pde = adv + M.qr[k] + sge * (-divTerm);
      const double tau0 = 1.0 / (2.0 * nrmV / h[e] + sge * 4.0 * maxDiag / (h[e] * h[e]) + 0.0 + 1.0e-8);
      const double tau1 = 1.0 / std::sqrt(Ct_sge * 0.0 * 0.0 + vGv + 1.0e-8);
      const double tau = useMetrics * tau1 + (1.0 - useMetrics) * tau0;
      if (!jac)
      {
        cfl[k] = nrmV / h[e];
        const double nd0 = sc * 0.5 * h[e] * std::fabs(pde) / std::sqrt(ngu + 1.0e-12);
        const double nd1 = sc * std::fabs(pde) * std::pow(1.0 / std::sqrt(gGg + 1.0e-12), 2.0 - scBeta) *
                           std::pow(1.0 / (uref * std::sqrt(GddG + 1.0e-12)), scBeta - 1.0);
        numDiff[k] = useMetrics * nd1 + (1.0 - useMetrics) * nd0;
      }
      for (int i = 0; i < nD; ++i)
      {
        double Lstar = 0.0;
        for (int I = 0; I < nS; ++I) Lstar -= v[I] * (Gq.gw[i][I] * dV);
        if (!jac) Rs[i] += (-tau * pde) * Lstar;
        else
          for (int j = 0; j < nD; ++j)
          {
            double dpde = 0.0, ddiv = 0.0;
            for (int I = 0; I < nS; ++I) { dpde += v[I] * Gq.gw[j][I]; ddiv += ad[I] * Gq.gw[j][I]; }
            Js[i * nD + j] += (-tau * (dpde + sge * (-ddiv))) * Lstar;
          }
      }
    }
    if (jac)
    {
      elementSpaceOne<ADRMesh<nS>, S, false, true>(M, X, ue, nullptr, c.nQ, c.qp.data(), c.dV_ref, 0.0, 0.0, nullptr, Je, e);
      for (int k = 0; k < nD * nD; ++k) Je[k] += Js[k];
      c.scatterJ(e, Je);
    }
    else
    {
      elementSpaceOne<ADRMesh<nS>, S, true, false>(M, X, ue, nullptr, c.nQ, c.qp.data(), c.dV_ref, 0.0, 0.0, Re, nullptr, e);
      for (int k = 0; k < nD; ++k) Re[k] += Rs[k];
      c.scatterR(e, Re);
    }
  }
  // exterior faces: ADR.h's diffusive flux (weak Dirichlet with max_a times the penalty, or the prescribed flux), upwinded advective
  // flux, and the adjoint term sigma (u - g) a n . grad w
  const int *isDOF = A.i32("isDOFBoundary_u"), *isDF = A.i32("isDiffusiveFluxBoundary_u"), *isAF = A.i32("isAdvectiveFluxBoundary_u");
  const double *bcU = A.d("ebqe_bc_u_ext"), *bcFlux = A.d("ebqe_bc_flux_u_ext"), *pen = A.d("ebqe_penalty_ext");
  const double *ea = A.d("ebqe_a"), *ev = A.d("ebqe_v");
  const double sigma = A.scalar("eb_adjoint_sigma");
  PointGeometry<S> Gf;
  for (int i = 0; i < c.nExt; ++i)
  {
    const long ebN = c.extFaces[i];
    const int e = (int)c.faceElements[(std::size_t)ebN * 2], kf = (int)c.faceLocal[(std::size_t)ebN * 2];
    c.gather(e, X, ue);
    double Rf[nD] = {}, Jf[nD * nD] = {};
    for (int q = 0; q < c.nQf; ++q)
    {
      const std::size_t kb = (std::size_t)i * c.nQf + q;
      Gf.compute(X, c.xiRef.data() + ((std::size_t)kf * c.nQf + q) * nS);
      double nrm[3], vn;
      Gf.faceNormal(kf, nrm, vn);
      const double dS = vn * c.dS_ref[q];
      const double *w = c.psiF.data() + ((std::size_t)kf * c.nQf + q) * nD;
      double u = 0.0, gu[nS] = {};
      for (int b = 0; b < nD; ++b)
      {
        u += ue[b] * w[b];
        for (int I = 0; I < nS; ++I) gu[I] += ue[b] * Gf.gw[b][I];
      }
      double a[nS][nS], maxA, maxDiag;
      sp.dense(ea + kb * sp.nnz, a, maxA, maxDiag);
      const double *v = ev + kb * nS;
      const double bc = isDOF[kb] * bcU[kb] + (1 - isDOF[kb]) * u;
      double flow = 0.0;
      for (int I = 0; I < nS; ++I) flow += nrm[I] * v[I];
      const double adjoint = (1.0 - isDF[kb]) * isDOF[kb] * sigma;
      if (!jac)
      {
        double fd = 0.0;
        if (isDF[kb] == 1) fd = bcFlux[kb];
        else if (isDOF[kb] == 1)
        {
          for (int I = 0; I < nS; ++I)
          {
            double dv = 0.0;
            for (int J = 0; J < nS; ++J) dv -= a[I][J] * gu[J];
            fd += dv * nrm[I];
          }
          fd += maxA * pen[kb] * (u - bc);
        }
        double fa;
        if (isDOF[kb] == 1) fa = flow >= 0.0 ? u * flow : bc * flow;
        else if (isAF[kb] == 1) fa = bcFlux[kb];
        else fa = flow >= 0.0 ? u * flow : 0.0;
        for (int a_ = 0; a_ < nD; ++a_)
        {
          double adj = 0.0;
          for (int I = 0; I < nS; ++I)
            for (int J = 0; J < nS; ++J) adj += adjoint * (u - bc) * a[I][J] * nrm[J] * (Gf.gw[a_][I] * dS);
          Rf[a_] += (fd + fa) * (w[a_] * dS) + adj;
        }
      }
      else
      {
        double dflux = 0.0;
        if (isDOF[kb] == 1) dflux = flow >= 0.0 ? flow : 0.0;
        else if (isAF[kb] == 1) dflux = 0.0;
        else if (flow >= 0.0) dflux = flow;
        for (int j = 0; j < nD; ++j)
        {
          double fj = 0.0;
          if (isDF[kb] == 0 && isDOF[kb] == 1)
          {
            for (int I = 0; I < nS; ++I)
            {
              double dv = 0.0;
              for (int J = 0; J < nS; ++J) dv -= a[I][J] * Gf.gw[j][J];
              fj += dv * nrm[I];
            }
            fj += maxA * pen[kb] * w[j];
          }
          fj += dflux * w[j];
          for (int a_ = 0; a_ < nD; ++a_)
          {
            double adj = 0.0;
            for (int I = 0; I < nS; ++I)
              for (int J = 0; J < nS; ++J) adj += adjoint * w[j] * a[I][J] * nrm[J] * (Gf.gw[a_][I] * dS);
            Jf[a_ * nD + j] += fj * (w[a_] * dS) + adj;
          }
        }
      }
    }
    if (jac) c.scatterJFace(e, ebN, Jf);
    else c.scatterR(e, Rf);
  }
}
} // namespace fam4
} // namespace adrh
