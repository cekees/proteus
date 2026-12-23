"""C50 capture, numerical fluxes: the diffusive flux routines of NumericalFlux.py's deleted classes.

* exterior interior-penalty (IP) flux, the diffusive part of ConstantAdvection_Diffusion_NIPG_exterior,
  StokesP_Advection_DiagonalUpwind_Diffusion_IIPG_exterior, MixedDarcy_exterior and
  HamiltonJacobi_*_Diffusion_SIPG_exterior: ``-a grad(phi).n + penalty max(a) (u - g)`` on a face with a Dirichlet
  value g. This one has a generated side: the flux the ADR kernel evaluates (``proteus/kernels/ADR.h``,
  ``exteriorNumericalDiffusiveFlux``, which is ymf's ``imposed: weak`` Dirichlet condition), transcribed below.
* LDG interior flux (Advection_DiagonalUpwind_Diffusion_LDG, RusanovLDG): no ymf word; formula only.

Legacy imports are inside the tests (see test_capture_flux_advective).
"""
import numpy
import pytest

from test_capture_flux_fixture import (EB_ELEMENTS, EB_LOCAL, EXT, EXTERIOR, FULL_COLIND, FULL_ROWPTR, INTERIOR, LEFT,
                                       ND, NE, NEB, NQP, RIGHT, at, unit_normals)


def adr_exterior_diffusive_flux(rowptr, colind, is_dof, n, bc_u, a, grad_phi, u, penalty):
    """ADR.h exteriorNumericalDiffusiveFlux (a Dirichlet face: isDOFBoundary 1, no diffusive-flux condition), pointwise;
    a[m] the sparse entries, penalty the Nitsche coefficient (ADR.h: max_a * penalty * (u - g), no floor)."""
    if not is_dof:
        return 0.0
    flux, max_a = 0.0, 0.0
    for i in range(len(n)):
        velocity = 0.0
        for m in range(rowptr[i], rowptr[i + 1]):
            velocity -= a[m] * grad_phi[colind[m]]
            max_a = max(max_a, a[m])
        flux += velocity * n[i]
    return flux + max_a * penalty * (u - bc_u)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("sparse", ["full", "diagonal"])
def test_exterior_ip_flux_equivalent(seed, sparse):
    """The legacy exterior IP flux (scale_penalty = 1, penalty_floor = 0, what every deleted *_exterior class passes)
    equals the ADR kernel's weak-Dirichlet flux, for a full and a diagonal sparse diffusion; and with scale_penalty = 0
    (MixedDarcy_exterior, DarcySplitPressure, which pass none) it is the same without the max(a) factor."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    if sparse == "full":
        rowptr, colind = FULL_ROWPTR, FULL_COLIND
    else:
        rowptr, colind = numpy.array([0, 1, 2, 3], dtype="i"), numpy.array([0, 1, 2], dtype="i")
    nnz = int(rowptr[ND])
    n = unit_normals(rng)
    a = rng.uniform(-0.5, 2.0, (NE, NEB, NQP, nnz))     # negative entries: the max(a) ignores them (fmax(0, .))
    grad_phi = rng.normal(size=(NE, NEB, NQP, ND))
    u = rng.uniform(0, 1, (NE, NEB, NQP))
    bc_u = rng.uniform(0, 1, (2, NQP))
    bc_a = numpy.zeros_like(a[:2, 0])
    bc_grad = numpy.zeros((2, NQP, ND))
    penalty = rng.uniform(5, 50, (3, NQP))
    is_dof = rng.integers(0, 2, (2, NQP)).astype("i")
    is_dof[0, 0] = 1
    is_dof[1, 1] = 0
    for scale in (1, 0):
        flux = numpy.zeros((3, NQP))
        cnumericalFlux.calculateExteriorNumericalDiffusiveFlux_sd(rowptr, colind, EXTERIOR, EB_ELEMENTS, EB_LOCAL,
                                                                  is_dof, n, bc_a, bc_grad, bc_u, a, grad_phi, u,
                                                                  penalty, flux, scale, 0.0)
        for ebNE, (e, f) in enumerate(EXT):
            for k in range(NQP):
                p = penalty[EXTERIOR[ebNE], k]
                if scale == 0:
                    # same flux with the penalty not scaled by max(a): the kernel's with penalty/max(a)
                    max_a = max(0.0, a[e, f, k].max())
                    p = p / max_a if max_a > 0 else 0.0
                    if max_a == 0:
                        continue
                want = adr_exterior_diffusive_flux(rowptr, colind, is_dof[ebNE, k], n[e, f, k], bc_u[ebNE, k],
                                                   a[e, f, k], grad_phi[e, f, k], u[e, f, k], p)
                assert flux[EXTERIOR[ebNE], k] == pytest.approx(want, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_ldg_flux_interior_equivalent(seed):
    """Diffusion_LDG (and so Advection_DiagonalUpwind_Diffusion_LDG, RusanovLDG): the interior diffusive flux is the
    average of the two sides' a V.n, V the auxiliary LDG gradient, plus the penalty on the jump of the potential:
    flux = (n . a_L V_L + n . a_R V_R)/2 + penalty (phi_L - phi_R), n the left normal."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    nnz = int(FULL_ROWPTR[ND])
    a = rng.normal(size=(NE, NEB, NQP, nnz))
    V = rng.normal(size=(NE, NEB, NQP, ND))
    phi = rng.normal(size=(NE, NEB, NQP))
    u = rng.normal(size=(NE, NEB, NQP))
    penalty = rng.uniform(1, 10, (3, NQP))
    flux = numpy.zeros((3, NQP))
    cnumericalFlux.calculateInteriorNumericalDiffusiveFlux_LDG_upwind_sd(FULL_ROWPTR, FULL_COLIND, INTERIOR,
                                                                         EB_ELEMENTS, EB_LOCAL, n, u, a, phi, V,
                                                                         penalty, flux)
    nl = at(n, LEFT)
    want = penalty[0] * (at(phi, LEFT) - at(phi, RIGHT))
    for k in range(NQP):
        for side in (LEFT, RIGHT):
            dense = numpy.zeros((ND, ND))
            for i in range(ND):
                for m in range(FULL_ROWPTR[i], FULL_ROWPTR[i + 1]):
                    dense[i, FULL_COLIND[m]] = at(a, side, k)[m]
            want[k] += 0.5 * nl[k] @ dense @ at(V, side, k)
    assert numpy.allclose(flux[0], want, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("scale", [0, 1])
def test_interior_ip_flux_equivalent(seed, scale):
    """The interior IP flux of the *_Diffusion_IIPG classes (Rusanov..._Diffusion_IIPG, HamiltonJacobi_..._Diffusion_IIPG):
    flux = -n_L . (a_L grad phi_L + a_R grad phi_R)/2 + penalty (u_L - u_R), the penalty times max(a_L, a_R, floor)
    when scale_penalty is set."""
    from proteus import cnumericalFlux
    rng = numpy.random.default_rng(seed)
    n = unit_normals(rng)
    nnz = int(FULL_ROWPTR[ND])
    a = rng.uniform(-0.5, 2.0, (NE, NEB, NQP, nnz))
    grad_phi = rng.normal(size=(NE, NEB, NQP, ND))
    u = rng.normal(size=(NE, NEB, NQP))
    penalty = rng.uniform(1, 10, (3, NQP))
    flux = numpy.zeros((3, NQP))
    cnumericalFlux.calculateInteriorNumericalDiffusiveFlux_sd(FULL_ROWPTR, FULL_COLIND, INTERIOR, EB_ELEMENTS, EB_LOCAL,
                                                              n, a, grad_phi, u, penalty, flux, scale, 0.0)
    for k in range(NQP):
        avg = 0.0
        max_a = 0.0
        for i in range(ND):
            for m in range(FULL_ROWPTR[i], FULL_ROWPTR[i + 1]):
                avg -= 0.5 * (at(a, LEFT, k)[m] * at(grad_phi, LEFT, k)[FULL_COLIND[m]]
                              + at(a, RIGHT, k)[m] * at(grad_phi, RIGHT, k)[FULL_COLIND[m]]) * at(n, LEFT, k)[i]
                max_a = max(max_a, at(a, LEFT, k)[m], at(a, RIGHT, k)[m])
        pen = penalty[0, k] * (at(u, LEFT, k) - at(u, RIGHT, k)) * (max_a if scale else 1.0)
        assert flux[0, k] == pytest.approx(avg + pen, rel=1e-12, abs=1e-12)
