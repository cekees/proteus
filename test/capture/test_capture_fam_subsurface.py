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
