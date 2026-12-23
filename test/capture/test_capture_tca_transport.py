"""C50 capture (tca): UnitCubeRotation, CLevelSetCoefficients/VOFCoefficients, VolumeAveragedVOFCoefficients, the
level-set Hamilton-Jacobi classes, EikonalEquationCoefficients, RedistanceLevelSetWithWeakPenalty,
BuckleyLeverettLiuExample and the HJ layout of ViscousBurgersEqn against their library/legacy specs."""
import numpy
import pytest

from capture_harness import SHAPE, assert_equivalent, generated, legacy, load_spec, state
from capture_tca_helpers import assert_equivalent_nd, load_spec_nd, state_nd


def _sym():
    import sympy
    return sympy.symbols("x y", real=True)


def _solve(name, exact, coefficients=None, dt=None, **kw):
    from capture_solve import assert_converges, mms_solve
    errors = mms_solve(name, exact, coefficients=coefficients, dt=dt, **kw)
    assert_converges(errors)
    return errors


# ---------------------------------------------------------------- UnitCubeRotation


def test_unit_cube_rotation_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("unit_cube_rotation", exact, {"v": {"formula": "(2π (y − 1/2), 2π (1/2 − x))"}}, dt=0.1)


# ---------------------------------------------------------------- CLevelSetCoefficients and VOFCoefficients

def _velocity(rng):
    v = rng.uniform(-1.5, 1.5, 3)
    return v, numpy.ascontiguousarray(numpy.tile(v, SHAPE + (1,)))


def test_level_set_advection_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("level_set_advection", exact, {"vz": 0.0, "v": {"formula": "(vx, vy)"}}, dt=0.1)


def test_vof_volume_averaged_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("vof_volume_averaged", exact, {"vz": 0.0, "v": {"formula": "(vx, vy)"}}, dt=0.1)


# ---------------------------------------------------------------- level-set Hamilton-Jacobi classes


def test_unit_square_vortex_level_set_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    v = "(cos(π t/8) sin(2π y) sin(π x)^2, −cos(π t/8) sin(2π x) sin(π y)^2)"
    _solve("unit_square_vortex_level_set", exact, {"v": {"formula": v}}, dt=0.1)


def test_rotating_velocity_level_set_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("rotating_velocity_level_set", exact, {"v": {"formula": "(2π (y − 1/2), 2π (1/2 − x))"}}, dt=0.1)


# ---------------------------------------------------------------- eikonal and redistancing

def _gradients_away_from_zero(s, nc, floor=0.3):
    """The legacy dH divides by |∇u| + 1e-12 and the spec by |∇u|: keep |∇u| >= floor so they agree to 1e-11."""
    for i in range(nc):
        g = s[("grad(u)", i)]
        n = numpy.linalg.norm(g, axis=-1, keepdims=True)
        s[("grad(u)", i)] = numpy.ascontiguousarray(g * numpy.maximum(n, floor) / n)
    return s


def test_eikonal_equation_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + x / 2 + y / 3 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 10}
    _solve("eikonal_equation", exact, {"rhs": 1.0}, dt=0.1)


def _d0(xyz):
    return numpy.sqrt((xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.5) ** 2 + (xyz[..., 2] - 0.5) ** 2) - 0.25


def test_redistance_weak_penalty_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"d": 1 + x / 2 + y / 3 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 10}
    _solve("redistance_weak_penalty", exact,
           {"d0": {"formula": "sqrt((x − 1/2)^2 + (y − 1/2)^2) − 1/4"}, "ew": 0.2, "λp": 1.0}, dt=0.1)


# ---------------------------------------------------------------- Buckley-Leverett-Liu


def test_buckley_leverett_liu_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"S": sympy.Rational(1, 2) + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4}
    _solve("buckley_leverett_liu", exact,
           {"w": {"formula": "(0.01 x/(x² + y² + δ), 0.01 y/(x² + y² + δ))"}}, dt=0.1)


# ---------------------------------------------------------------- ViscousBurgersEqn, Hamilton-Jacobi layout


def test_viscous_burgers_hj_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("viscous_burgers_hj", exact, {"vx": 1.0, "vy": 0.5, "v": {"formula": "(vx, vy)"}, "ν": 0.01}, dt=0.1)
