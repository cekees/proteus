"""C50 capture, numerical fluxes: Hamilton-Jacobi (Lesaint-Raviart, Cheng-Shu) and 1D shallow-water (Godunov, HLL) fluxes.

Mesh-free, legacy C against the formula stated in each test (numericalFlux.c at f2cec7b6); no ymf word names these
fluxes, so there is no generated side (see the table, table_flux.md). Legacy imports are inside the tests.

* HamiltonJacobi_DiagonalLesaintRaviart(_Diffusion_*): the flux is not a face flux of the Hamiltonian but a
  penalty on the jump of u that enters each side: with s = n_L . dH on each side, s_min = min, s_max = max,
  left element gets |s_min| (u_L - u_R) if s_min < 0, right element gets |s_max| (u_R - u_L) if s_max > 0.
* HamiltonJacobi_DiagonalChengShu: the same with s_min, s_max taken over the element quadrature points of both
  elements as well (speedEvalFlag 0), over the face points too (flag 1 averages the point's speed with the extremum,
  flag 2 uses the element extrema only).
* ShallowWaterHLL_1D / ShallowWater_1D: HLL (Roe-averaged wave-speed bounds) and the exact Godunov flux.
"""
import numpy
import pytest

from test_capture_flux_fixture import (EB_ELEMENTS, EB_LOCAL, INTERIOR, LEFT, ND, NE, NEB, NQP, RIGHT, at,
                                       unit_normals)

NQE = 4


def _speeds(n, dH):
    nl = at(n, LEFT)
    return numpy.einsum("kj,kj->k", nl, at(dH, LEFT)), numpy.einsum("kj,kj->k", nl, at(dH, RIGHT))


def _lr_expected(u, s_lo, s_hi):
    """(flux on the left element's face, flux on the right element's), derivative wrt own u."""
    uL, uR = u
    left = numpy.where(s_lo < 0, numpy.abs(s_lo) * (uL - uR), 0.0)
    right = numpy.where(s_hi > 0, numpy.abs(s_hi) * (uR - uL), 0.0)
    return left, right


@pytest.mark.parametrize("seed", range(4))
def test_lesaint_raviart_flux_interior_equivalent(seed):
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    u = rng.normal(size=(NE, NEB, NQP))
    H = rng.normal(size=(NE, NEB, NQP))
    dH = rng.normal(size=(NE, NEB, NQP, ND))
    flux = numpy.zeros((NE, NEB, NQP))
    dl, dr = numpy.zeros((NE, NEB, NQP)), numpy.zeros((NE, NEB, NQP))
    cnumericalFlux.calculateInteriorLesaintRaviartNumericalFlux(0, INTERIOR, EB_ELEMENTS, EB_LOCAL, n, u, H, dH, flux,
                                                                dl, dr)
    sL, sR = _speeds(n, dH)
    left, right = _lr_expected((at(u, LEFT), at(u, RIGHT)), numpy.minimum(sL, sR), numpy.maximum(sL, sR))
    assert numpy.allclose(at(flux, LEFT), left, rtol=1e-13, atol=1e-14)
    assert numpy.allclose(at(flux, RIGHT), right, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("seed", range(4))
def test_lesaint_raviart_flux_exterior_ignores_the_bc_flags_equivalent(seed):
    """Finding: the exterior Lesaint-Raviart flux is applied on every exterior face point, whether or not a Dirichlet
    value is set there (isDOFBoundary and inflowFlag are arguments of the routine and are not read): with s the
    smaller of n.dH(u side) and n.dH(bc side), flux = |s| (u - bc_u) if s < 0."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    u = rng.normal(size=(NE, NEB, NQP))
    H = rng.normal(size=(NE, NEB, NQP))
    dH = rng.normal(size=(NE, NEB, NQP, ND))
    bc_u = rng.normal(size=(2, NQP))
    bc_H = rng.normal(size=(2, NQP))
    bc_dH = rng.normal(size=(2, NQP, ND))
    flux = numpy.zeros((NE, NEB, NQP))
    dflux = numpy.zeros((NE, NEB, NQP))
    zero_flags = numpy.zeros((2, NQP), dtype="i")      # no Dirichlet point anywhere
    from test_capture_flux_fixture import EXT, EXTERIOR
    cnumericalFlux.calculateExteriorLesaintRaviartNumericalFlux(0, EXTERIOR, EB_ELEMENTS, EB_LOCAL, zero_flags,
                                                                zero_flags, n, bc_u, bc_H, bc_dH, u, H, dH, flux, dflux)
    for ebNE, (e, f) in enumerate(EXT):
        s = numpy.minimum(numpy.einsum("kj,kj->k", n[e, f], dH[e, f]), numpy.einsum("kj,kj->k", n[e, f], bc_dH[ebNE]))
        want = numpy.where(s < 0, numpy.abs(s) * (u[e, f] - bc_u[ebNE]), 0.0)
        assert numpy.allclose(flux[e, f], want, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("flag", [0, 1, 2])
def test_cheng_shu_flux_interior_equivalent(seed, flag):
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    u = rng.normal(size=(NE, NEB, NQP))
    H = rng.normal(size=(NE, NEB, NQP))
    dH = rng.normal(size=(NE, NEB, NQP, ND))
    H_el = rng.normal(size=(NE, NQE))
    dH_el = rng.normal(size=(NE, NQE, ND))
    flux = numpy.zeros((NE, NEB, NQP))
    dl, dr = numpy.zeros((NE, NEB, NQP)), numpy.zeros((NE, NEB, NQP))
    cnumericalFlux.calculateInteriorChengShuNumericalFlux(flag, INTERIOR, EB_ELEMENTS, EB_LOCAL, n, u, H, dH, H_el,
                                                          dH_el, flux, dl, dr)
    n0 = at(n, LEFT, 0)
    el = numpy.concatenate([dH_el[0] @ n0, dH_el[1] @ n0])           # the left normal at the first face point
    el_min, el_max = el.min(), el.max()
    sL, sR = _speeds(n, dH)
    s_min = min(el_min, sL.min(), sR.min())
    s_max = max(el_max, sL.max(), sR.max())
    if flag == 1:
        lo, hi = 0.5 * (sL + s_min), 0.5 * (sR + s_max)
    elif flag == 2:
        lo, hi = el_min * numpy.ones(NQP), el_max * numpy.ones(NQP)
    else:
        lo, hi = s_min * numpy.ones(NQP), s_max * numpy.ones(NQP)
    left, right = _lr_expected((at(u, LEFT), at(u, RIGHT)), lo, hi)
    assert numpy.allclose(at(flux, LEFT), left, rtol=1e-13, atol=1e-14)
    assert numpy.allclose(at(flux, RIGHT), right, rtol=1e-13, atol=1e-14)


# --- 1D shallow water -------------------------------------------------------------------------------------------

G = 9.81
SW_EB_ELEMENTS = numpy.array([[0, 1]], dtype="i")
SW_EB_LOCAL = numpy.array([[1, 0]], dtype="i")
SW_INTERIOR = numpy.array([0], dtype="i")


def _sw_call(routine, nl, hl, hul, hr, hur):
    """The flux (flux_h, flux_hu) of the interior face between a left element (state hl, hul, outward normal nl) and a
    right one; one quadrature point; elements with two faces (the 1D simplex)."""
    from proteus import cnumericalFlux
    h = numpy.zeros((2, 2, 1))
    hu = numpy.zeros((2, 2, 1))
    h[0, 1], hu[0, 1], h[1, 0], hu[1, 0] = hl, hul, hr, hur
    n = numpy.zeros((2, 2, 1, 1))
    n[0, 1, 0, 0], n[1, 0, 0, 0] = nl, -nl
    fh, fhu = numpy.zeros((1, 1)), numpy.zeros((1, 1))
    getattr(cnumericalFlux, routine)(1.0e-8, 1.0e-8, G, SW_INTERIOR, SW_EB_ELEMENTS, SW_EB_LOCAL, n, h, hu, fh, fhu)
    return fh[0, 0], fhu[0, 0]


def hll_expected(nl, hl, hul, hr, hur, g=G, h_eps=1.0e-8):
    """The routine's HLL flux, as written (u rotated by the normal, wave-speed bounds from the left state and Roe)."""
    hl, hr = max(hl, 0.0), max(hr, 0.0)
    ul = nl * hul / hl if hl > h_eps else 0.0
    ur = nl * hur / hr if hr > h_eps else 0.0
    hl = hl if hl > h_eps else 0.0
    hr = hr if hr > h_eps else 0.0
    h_roe = 0.5 * (hl + hr)
    u_roe = (numpy.sqrt(hl) * ul + numpy.sqrt(hr) * ur) / (numpy.sqrt(hl) + numpy.sqrt(hr)) if hl + hr > h_eps else 0.0
    lam_min = min(ul - numpy.sqrt(g * hl), u_roe - numpy.sqrt(h_roe * g))
    lam_max = max(ur + numpy.sqrt(g * hr), u_roe + numpy.sqrt(h_roe * g))
    fl = (hl * ul * nl, (hl * ul * ul + 0.5 * g * hl * hl) * nl)
    fr = (hr * ur * nl, (hr * ur * ur + 0.5 * g * hr * hr) * nl)
    if lam_min >= 0:
        return fl
    if lam_max <= 0:
        return fr
    d = lam_max - lam_min
    return ((nl * (lam_max * hl * ul - lam_min * hr * ur) + (hr - hl) * lam_max * lam_min) / d,
            (nl * (lam_max * (hl * ul * ul + 0.5 * g * hl * hl) - lam_min * (hr * ur * ur + 0.5 * g * hr * hr))
             + (hr * ur - hl * ul) * lam_max * lam_min) / d)


@pytest.mark.parametrize("nl", [1.0, -1.0])
@pytest.mark.parametrize("seed", range(8))
def test_shallow_water_hll_flux_interior_equivalent(seed, nl):
    """ShallowWaterHLL_1D: the C equals the formula above (as written, for either normal), in all three branches
    (supersonic left, supersonic right, the HLL average): seeds 4-7 are fast flows."""
    rng = numpy.random.default_rng(seed)
    hl, hr = rng.uniform(0.2, 2.0, 2)
    scale = 1.0 if seed < 4 else 6.0                       # fast flow: supersonic branches
    hul, hur = scale * rng.uniform(-1, 1) * hl, scale * rng.uniform(-1, 1) * hr
    got = _sw_call(_HLL, nl, hl, hul, hr, hur)
    want = hll_expected(nl, hl, hul, hr, hur)
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_shallow_water_godunov_reduces_to_the_physical_flux_equivalent(seed):
    """ShallowWater_1D (exact Riemann solver) with equal states returns n.(h u, h u^2 + g h^2/2)."""
    rng = numpy.random.default_rng(seed)
    h, u = rng.uniform(0.3, 2.0), rng.uniform(-1, 1)
    for nl in (1.0, -1.0):
        got = _sw_call("calculateInteriorNumericalFluxShallowWater_1D", nl, h, h * u, h, h * u)
        assert got == pytest.approx((nl * h * u, nl * (h * u * u + 0.5 * G * h * h)), rel=1e-9, abs=1e-12)


_HLL = "calculateInteriorNumericalFluxShallowWaterHLL_1D"
_HLL_SIGN_BUG = pytest.mark.xfail(strict=True, reason=(
    "legacy finding: the HLL flux multiplies h u_rot by the normal a second time (u_rot = n u already is the rotated "
    "velocity), so with the left element on the +x side (n = -1) the mass flux has the wrong sign; only n = +1, the "
    "left-to-right element numbering, is right"))


@pytest.mark.parametrize("routine", ["calculateInteriorNumericalFluxShallowWater_1D",
                                     pytest.param(_HLL, marks=_HLL_SIGN_BUG)])
@pytest.mark.parametrize("seed", range(6))
def test_shallow_water_flux_normal_orientation_equivalent(seed, routine):
    """The flux through a face must not depend on which side is 'left': with the left element on the +x side (outward
    normal -1) the flux is minus the flux of the same two states taken in the +x orientation."""
    rng = numpy.random.default_rng(seed)
    ha, hb = rng.uniform(0.3, 2.0, 2)
    hua, hub = rng.uniform(-1, 1) * ha, rng.uniform(-1, 1) * hb      # A on the -x side, B on the +x side
    plus = _sw_call(routine, 1.0, ha, hua, hb, hub)
    minus = _sw_call(routine, -1.0, hb, hub, ha, hua)
    assert minus == pytest.approx((-plus[0], -plus[1]), rel=1e-6, abs=1e-8)   # Godunov: Newton to ~1e-8
