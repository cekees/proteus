"""C50 capture, numerical fluxes: the interior advective flux routines of NumericalFlux.py's deleted classes.

Each test states the flux formula of one legacy C routine (``numericalFlux.c``, f2cec7b6) in numpy and requires the
routine (through ``cnumericalFlux``) to agree with it on random states, mesh-free (``test_capture_flux_fixture``). ymf
has no word for an interior numerical flux (its discretization words name no flux: docs/problem-specification.md,
vocabulary table), so there is no generated side to compare with yet; the formula is the record. The legacy modules
are imported inside the tests (they are deleted with the legacy code, the tests with them).

Classes: Advection_Diagonal_average (average), RusanovNumericalFlux_Diagonal_Diffusion_IIPG (Rusanov),
RusanovLDG (Rusanov with an eigenvalue bound), ConvexOneSonicPointNumericalFlux, Advection_DiagonalUpwind_Diffusion_LDG
(Godunov-type upwind with the shock-speed switch).
"""
import numpy
import pytest

from test_capture_flux_fixture import (EB_ELEMENTS, EB_LOCAL, INTERIOR, EXTERIOR, EXT, LEFT, ND, NE, NEB, NQP, RIGHT,
                                       at, unit_normals)

NQE = 4  # element quadrature points (Rusanov element speeds)


def _state(rng):
    n = unit_normals(rng)
    u = rng.uniform(-1, 1, (NE, NEB, NQP))
    f = rng.normal(size=(NE, NEB, NQP, ND))
    df = rng.normal(size=(NE, NEB, NQP, ND))
    return n, u, f, df


def _speeds(n, f, df):
    """n_left . f and n_left . df on both sides of the interior face (the routines use the left normal for both)."""
    nl = at(n, LEFT)
    return (numpy.einsum("kj,kj->k", nl, at(f, LEFT)), numpy.einsum("kj,kj->k", nl, at(f, RIGHT)),
            numpy.einsum("kj,kj->k", nl, at(df, LEFT)), numpy.einsum("kj,kj->k", nl, at(df, RIGHT)))


def _zeros():
    return numpy.zeros((3, NQP)), numpy.zeros((3, NQP)), numpy.zeros((3, NQP))


@pytest.mark.parametrize("seed", range(3))
def test_average_flux_interior_equivalent(seed):
    """Advection_Diagonal_average: flux = n.(f_L + f_R)/2, dflux_left = n.df_L/2, dflux_right = n.df_R/2."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n, u, f, df = _state(rng)
    flux, dl, dr = _zeros()
    cnumericalFlux.calculateInteriorNumericalAdvectiveFlux_average(INTERIOR, EB_ELEMENTS, EB_LOCAL, n, u, f, df,
                                                                   flux, dl, dr)
    fl, fr, sl, sr = _speeds(n, f, df)
    assert numpy.allclose(flux[0], 0.5 * (fl + fr), rtol=1e-13, atol=1e-14)
    assert numpy.allclose(dl[0], 0.5 * sl, rtol=1e-13, atol=1e-14)
    assert numpy.allclose(dr[0], 0.5 * sr, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("seed", range(3))
def test_average_flux_exterior_is_not_halved_equivalent(seed):
    """Finding: the exterior 'average' flux is n.(f + bc_f), the 0.5 is commented out in the C, so it is twice the
    average the interior routine and the class name promise."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    f = rng.normal(size=(NE, NEB, NQP, ND))
    df = rng.normal(size=(NE, NEB, NQP, ND))
    u = rng.uniform(-1, 1, (NE, NEB, NQP))
    bc_f = rng.normal(size=(2, NQP, ND))
    bc_u = rng.uniform(-1, 1, (2, NQP))
    bc_df = rng.normal(size=(2, NQP, ND))
    flux, dflux = numpy.zeros((3, NQP)), numpy.zeros((3, NQP))
    dof = numpy.ones((2, NQP), dtype="i")
    inflow = numpy.ones((2, NQP), dtype="i")
    cnumericalFlux.calculateExteriorNumericalAdvectiveFlux_average(EXTERIOR, EB_ELEMENTS, EB_LOCAL, dof, inflow, n,
                                                                   bc_u, bc_f, bc_df, u, f, df, flux, dflux)
    for ebNE, (e, fc) in enumerate(EXT):
        want = numpy.einsum("kj,kj->k", n[e, fc], f[e, fc] + bc_f[ebNE])
        assert numpy.allclose(flux[EXTERIOR[ebNE]], want, rtol=1e-13, atol=1e-14)
        assert numpy.allclose(dflux[EXTERIOR[ebNE]], numpy.einsum("kj,kj->k", n[e, fc], df[e, fc]), rtol=1e-13)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("safety", [1.0, 1.1])
def test_rusanov_flux_interior_equivalent(seed, safety):
    """RusanovNumericalFlux_Diagonal_Diffusion_IIPG: h = (F_L + F_R)/2 - alpha (u_R - u_L)/2 with
    alpha = safety max(|s_L|, |s_R|, max_k |n.df_element(L,k)|, max_k |n.df_element(R,k)|), s = n_L.df at the
    quadrature point, n_L the left normal at the first quadrature point for the element speeds (the legacy choice)."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n, u, f, df = _state(rng)
    df_element = rng.normal(size=(NE, NQE, ND))
    flux, dl, dr = _zeros()
    cnumericalFlux.calculateInteriorNumericalAdvectiveFluxRusanov(safety, INTERIOR, EB_ELEMENTS, EB_LOCAL, n, u, f, df,
                                                                  df_element, flux, dl, dr)
    fl, fr, sl, sr = _speeds(n, f, df)
    n0 = at(n, LEFT, 0)
    elem = max(numpy.max(numpy.abs(df_element[0] @ n0)), numpy.max(numpy.abs(df_element[1] @ n0)))
    alpha = safety * numpy.maximum(numpy.maximum(numpy.abs(sl), numpy.abs(sr)), elem)
    du = at(u, RIGHT) - at(u, LEFT)
    assert numpy.allclose(flux[0], 0.5 * (fl + fr) - 0.5 * alpha * du, rtol=1e-13, atol=1e-14)
    assert numpy.allclose(dl[0], 0.5 * sl + 0.5 * alpha, rtol=1e-13, atol=1e-14)
    assert numpy.allclose(dr[0], 0.5 * sr - 0.5 * alpha, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("seed", range(3))
def test_rusanov_eigenvalue_bound_flux_interior_equivalent(seed):
    """RusanovLDG's advective flux (RusanovNumericalFlux uses the same routine): as Rusanov with alpha = safety
    max_k max(|lambda_bar(L,k)|, |lambda_bar(R,k)|), a bound the caller supplies per element quadrature point."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n, u, f, _ = _state(rng)
    lam = rng.normal(size=(NE, NQE))
    flux = numpy.zeros((3, NQP))
    cnumericalFlux.calculateInteriorNumericalAdvectiveFluxRusanovWithEigenvalueBound(1.1, INTERIOR, EB_ELEMENTS,
                                                                                    EB_LOCAL, n, u, f, lam, flux)
    fl, fr, _, _ = _speeds(n, f, f)
    alpha = 1.1 * numpy.max(numpy.abs(lam))
    assert numpy.allclose(flux[0], 0.5 * (fl + fr) - 0.5 * alpha * (at(u, RIGHT) - at(u, LEFT)), rtol=1e-13, atol=1e-14)


def _one_sonic(ul, ur, fl, fr, sl, sr, sonic_point, sonic_flux):
    """Godunov flux of a scalar law with one sonic point (f convex, f(u_s) the minimum)."""
    flux = numpy.empty_like(ul)
    for k in range(ul.size):
        if ul[k] >= ur[k]:
            flux[k] = max(fl[k], fr[k])
        else:
            flux[k] = fl[k]
            if fr[k] <= flux[k]:
                flux[k] = fr[k]
            if ul[k] <= sonic_point <= ur[k] and sonic_flux < flux[k]:
                flux[k] = sonic_flux
    return flux


@pytest.mark.parametrize("seed", range(4))
def test_convex_one_sonic_point_flux_interior_equivalent(seed):
    """ConvexOneSonicPointNumericalFlux: max of F over [u_R, u_L] if u_L >= u_R, else the least of F(u_L), F(u_R) and
    the sonic flux when the sonic point lies in [u_L, u_R] (only the end values are evaluated: F is taken as given)."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n, u, f, df = _state(rng)
    flux, dl, dr = _zeros()
    sonic_point, sonic_flux = 0.1, float(rng.uniform(-2, 0))
    cnumericalFlux.calculateInteriorNumericalAdvectiveFluxConvexOneSonicPoint(sonic_point, sonic_flux, INTERIOR,
                                                                              EB_ELEMENTS, EB_LOCAL, n, u, f, df, flux,
                                                                              dl, dr)
    fl, fr, sl, sr = _speeds(n, f, df)
    want = _one_sonic(at(u, LEFT), at(u, RIGHT), fl, fr, sl, sr, sonic_point, sonic_flux)
    assert numpy.allclose(flux[0], want, rtol=1e-13, atol=1e-14)


def _upwind(fl, fr, sl, sr, ul, ur):
    """Advection_DiagonalUpwind interior flux: the side the characteristics come from; a shock (s_L >= 0 >= s_R) goes by
    the Rankine-Hugoniot speed; a transonic rarefaction (s_L < 0 < s_R) falls back to the average."""
    out = numpy.empty_like(fl)
    for k in range(fl.size):
        du, df_ = ur[k] - ul[k], fr[k] - fl[k]
        shock = df_ / du if abs(du) > abs(df_ * 1e-16) else 0.0
        if sl[k] >= 0 and sr[k] >= 0:
            out[k] = fl[k]
        elif sl[k] <= 0 and sr[k] <= 0:
            out[k] = fr[k]
        elif sl[k] >= 0 and sr[k] <= 0:
            out[k] = fl[k] if shock >= 0 else fr[k]
        else:
            out[k] = 0.5 * (fl[k] + fr[k])
    return out


@pytest.mark.parametrize("seed", range(6))
def test_upwind_flux_interior_equivalent(seed):
    """Advection_DiagonalUpwind_Diffusion_LDG's advective flux (the Advection_DiagonalUpwind routine)."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n, u, f, df = _state(rng)
    flux, dl, dr = _zeros()
    cnumericalFlux.calculateInteriorNumericalAdvectiveFlux(INTERIOR, EB_ELEMENTS, EB_LOCAL, n, u, f, df, flux, dl, dr)
    fl, fr, sl, sr = _speeds(n, f, df)
    assert numpy.allclose(flux[0], _upwind(fl, fr, sl, sr, at(u, LEFT), at(u, RIGHT)), rtol=1e-13, atol=1e-14)


def adr_exterior_advective_flux(is_dof, n, bc_u, u, velocity):
    """ADR.h exteriorNumericalAdvectiveFlux with a Dirichlet value (isDOFBoundary_u = 1, no flux condition): the
    upwind value of the unknown times the normal flow, and its derivative wrt the interior unknown."""
    flow = float(n @ velocity)
    assert is_dof
    return (u * flow, flow) if flow >= 0.0 else (bc_u * flow, 0.0)


@pytest.mark.parametrize("seed", range(4))
def test_exterior_upwind_flux_equivalent(seed):
    """Advection_DiagonalUpwind_exterior: for linear advection f = v u on a Dirichlet face the legacy exterior flux
    equals the flux the ADR kernel evaluates (ymf: a Dirichlet condition on an advective variable, strong or weak):
    u (n.v) on outflow, g (n.v) on inflow."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    u = rng.uniform(-1, 1, (NE, NEB, NQP))
    bc_u = rng.uniform(-1, 1, (2, NQP))
    v = rng.normal(size=(NE, NEB, NQP, ND))
    f, df = v * u[..., None], v
    bc_f, bc_df = numpy.zeros((2, NQP, ND)), numpy.zeros((2, NQP, ND))
    for ebNE, (e, fc) in enumerate(EXT):
        bc_f[ebNE] = v[e, fc] * bc_u[ebNE][:, None]
        bc_df[ebNE] = v[e, fc]
    flux, dflux = numpy.zeros((3, NQP)), numpy.zeros((3, NQP))
    dof = numpy.ones((2, NQP), dtype="i")
    cnumericalFlux.calculateExteriorNumericalAdvectiveFlux(EXTERIOR, EB_ELEMENTS, EB_LOCAL, dof, numpy.zeros((2, NQP), "i"),
                                                           n, bc_u, bc_f, bc_df, u, f, df, flux, dflux)
    seen = set()
    for ebNE, (e, fc) in enumerate(EXT):
        for k in range(NQP):
            want, dwant = adr_exterior_advective_flux(1, n[e, fc, k], bc_u[ebNE, k], u[e, fc, k], v[e, fc, k])
            seen.add(dwant > 0)
            assert flux[EXTERIOR[ebNE], k] == pytest.approx(want, rel=1e-13, abs=1e-14)
            assert dflux[EXTERIOR[ebNE], k] == pytest.approx(dwant, rel=1e-13, abs=1e-14)
    assert seen == {True, False}, "the seeds must reach inflow and outflow points"
