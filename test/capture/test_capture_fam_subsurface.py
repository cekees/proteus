"""C50 capture (tag fam): the pointwise pieces of the subsurface classes that are plain advection-dispersion systems,
MultiphaseGroundwaterTransportCoefficients and VariablySaturatedGroundwaterEnergyTransportCoefficients.

Specs: library/legacy/family_multiphase_groundwater[_2d], family_variably_saturated_energy[_2d]. The flow-model fields the
legacy classes read (phase volume fraction theta, Darcy velocity v) are coefficients of position in the specs; the tests
set the same fields on the legacy class by hand (``materialTypes_q``, ``q[('velocity',0)]``, ``q[('vol_frac',0)]``).
The spec is exact where the legacy routine is defined: v != 0 (at v = 0 the legacy dispersion is the limit) and, for the
energy class, saturation > 0.05 (below it ``Ke`` is read uninitialised).
"""
import numpy
import pytest

from capture_harness import SHAPE, ND, assert_equivalent, state

from test_capture_fam_common import broadcast, load


def _flat_sd(tc):
    """The class builds its dense sparse-diffusion pattern with a 2-D ``colind`` (one row per space row); the harness (and
    the C routine, which writes dense nd x nd blocks and never reads ``colind``) want the flat CSR one."""
    for key, (rowptr, colind) in list(tc.sdInfo.items()):
        tc.sdInfo[key] = (numpy.asarray(rowptr), numpy.asarray(colind).ravel())
    return tc


def _fields(s):
    x, y, z = s["x"][..., 0], s["x"][..., 1], s["x"][..., 2]
    return x, y, z


def _velocity(s):
    x, y, z = _fields(s)
    return numpy.stack([1.0 + 0.2 * y, 0.5 + 0.1 * z, 0.25 + 0.1 * x], axis=-1)


@pytest.mark.parametrize("seed", range(3))
def test_multiphase_groundwater_equivalent(seed):
    from proteus.SubsurfaceTransportCoefficients import MultiphaseGroundwaterTransportCoefficients
    rng = numpy.random.default_rng(seed)
    aL, aT, d = float(rng.uniform(0.5, 2.0)), float(rng.uniform(0.01, 0.3)), float(rng.uniform(1e-9, 1e-3))
    s = state(rng, 1, lo=0.1, hi=1.0)
    x, y, z = _fields(s)
    tc = MultiphaseGroundwaterTransportCoefficients(nc=1, nd=3, omega_types=numpy.array([0.3]),
                                                    alpha_L_types=numpy.array([aL]), alpha_T_types=numpy.array([aT]),
                                                    d=numpy.array([d]))
    _flat_sd(tc)
    tc.materialTypes_q = numpy.zeros(SHAPE[0], "i")
    tc.q[("velocity", 0)] = _velocity(s)
    tc.q[("vol_frac", 0)] = 0.3 + 0.1 * x
    adr = load("family_multiphase_groundwater", αL=aL, αT=aT, d=d)
    assert_equivalent(tc, adr, s)


def test_multiphase_groundwater_zero_velocity_is_the_isotropic_limit():
    """Finding (documented, not a defect): at v = 0 the legacy takes D = theta d I; the spec's formula is 0/0 there."""
    from proteus.SubsurfaceTransportCoefficients import MultiphaseGroundwaterTransportCoefficients
    from capture_harness import legacy
    rng = numpy.random.default_rng(0)
    s = state(rng, 1)
    tc = MultiphaseGroundwaterTransportCoefficients(nc=1, nd=3, alpha_L_types=numpy.array([1.0]),
                                                    alpha_T_types=numpy.array([0.1]), d=numpy.array([1e-3]))
    _flat_sd(tc)
    tc.materialTypes_q = numpy.zeros(SHAPE[0], "i")
    tc.q[("velocity", 0)] = numpy.zeros(SHAPE + (3,))
    tc.q[("vol_frac", 0)] = numpy.full(SHAPE, 0.4)
    a = legacy(tc, s)[("a", 0, 0)]
    assert numpy.allclose(a, 0.4 * 1e-3 * numpy.eye(3))


@pytest.mark.parametrize("seed", range(3))
def test_variably_saturated_energy_equivalent(seed):
    from proteus.SubsurfaceTransportCoefficients import VariablySaturatedGroundwaterEnergyTransportCoefficients
    rng = numpy.random.default_rng(seed)
    rho_w, rho_n = float(rng.uniform(900, 1100)), float(rng.uniform(1.0, 2.0))
    c_w, c_n = float(rng.uniform(0.03, 0.06)), float(rng.uniform(0.01, 0.02))
    omega = float(rng.uniform(0.35, 0.5))
    aL, aT = float(rng.uniform(0.5, 2.0)), float(rng.uniform(0.01, 0.3))
    rho_s, c_s = float(rng.uniform(2000, 3000)), float(rng.uniform(0.003, 0.006))
    lam_sat, lam_dry = float(rng.uniform(0.5, 0.7)), float(rng.uniform(0.2, 0.4))
    ani = rng.uniform(0.5, 2.0, 3)
    s = state(rng, 1, lo=0.1, hi=1.0)
    x, y, z = _fields(s)
    theta = 0.2 + 0.1 * x                    # saturation theta/omega >= 0.2/0.5 > 0.05
    tc = VariablySaturatedGroundwaterEnergyTransportCoefficients(
        nc=1, nd=3, density_w=rho_w, density_n=rho_n, specificHeat_w=c_w, specificHeat_n=c_n,
        omega_types=numpy.array([omega]), alpha_L_types=numpy.array([aL]), alpha_T_types=numpy.array([aT]),
        density_s_types=numpy.array([rho_s]), specificHeat_s_types=numpy.array([c_s]),
        lambda_sat_types=numpy.array([lam_sat]), lambda_dry_types=numpy.array([lam_dry]), lambda_ani_types=ani)
    _flat_sd(tc)
    tc.materialTypes_q = numpy.zeros(SHAPE[0], "i")
    tc.q[("velocity", 0)] = _velocity(s)
    tc.q[("vol_frac", 0)] = theta
    adr = load("family_variably_saturated_energy", ω=omega, ρw=rho_w, ρn=rho_n, cw=c_w, cn=c_n, ρs=rho_s, cs=c_s,
               λsat=lam_sat, λdry=lam_dry, ax=float(ani[0]), ay=float(ani[1]), az=float(ani[2]), αL=aL, αT=aT)
    assert_equivalent(tc, adr, s)


def test_multiphase_groundwater_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    import sympy
    x, y = sympy.symbols("x y", real=True)
    b = sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4
    errors = mms_solve("family_multiphase_groundwater_2d", {"C": 1 + b}, dt=0.1, steps=2)
    assert_converges(errors)


def test_variably_saturated_energy_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    import sympy
    x, y = sympy.symbols("x y", real=True)
    b = sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4
    errors = mms_solve("family_variably_saturated_energy_2d", {"T": 1 + b}, dt=0.1, steps=2)
    assert_converges(errors)
