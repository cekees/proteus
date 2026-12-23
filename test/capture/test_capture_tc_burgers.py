"""C50 capture: ViscousBurgersEqn (conservative and Hamilton-Jacobi forms) against library/legacy/viscous_burgers."""
import numpy
import pytest

from capture_harness import assert_equivalent, load_spec, state



@pytest.mark.parametrize("seed", range(3))
def test_viscous_burgers_conservative_equivalent(seed):
    from proteus.TransportCoefficients import ViscousBurgersEqn
    rng = numpy.random.default_rng(seed)
    v = rng.uniform(-1, 1, 3)
    nu = float(rng.uniform(0.01, 1))
    adr = load_spec("viscous_burgers", vx=float(v[0]), vy=float(v[1]), vz=float(v[2]), ν=nu)
    assert_equivalent(ViscousBurgersEqn(v=list(v), nu=nu, nc=1, nd=3), adr, state(rng, 1))


def test_viscous_burgers_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = sympy.symbols("x y", real=True)
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    errors = mms_solve("viscous_burgers", exact, coefficients={"vx": 1.0, "vy": 0.5, "v": {"formula": "(vx, vy)"}},
                       dt=0.1, steps=2)
    assert_converges(errors)
