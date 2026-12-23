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

@pytest.mark.parametrize("seed", range(3))
def test_unit_cube_rotation_equivalent(seed):
    from proteus.TransportCoefficients import UnitCubeRotation
    rng = numpy.random.default_rng(seed)
    assert_equivalent(UnitCubeRotation(), load_spec("unit_cube_rotation"), state(rng, 1))


def test_unit_cube_rotation_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("unit_cube_rotation", exact, {"v": {"formula": "(2π (y − 1/2), 2π (1/2 − x))"}}, dt=0.1)


# ---------------------------------------------------------------- CLevelSetCoefficients and VOFCoefficients

def _velocity(rng):
    v = rng.uniform(-1.5, 1.5, 3)
    return v, numpy.ascontiguousarray(numpy.tile(v, SHAPE + (1,)))


@pytest.mark.parametrize("seed", range(3))
def test_level_set_advection_equivalent_clevelset(seed):
    from proteus.TransportCoefficients import CLevelSetCoefficients
    rng = numpy.random.default_rng(10 + seed)
    v, field = _velocity(rng)
    tc = CLevelSetCoefficients(checkMass=False)
    tc.q_v = field
    tc.ebqe_v = field.copy()
    tc.ebq_v = None
    adr = load_spec("level_set_advection", vx=float(v[0]), vy=float(v[1]), vz=float(v[2]))
    assert_equivalent(tc, adr, state(rng, 1))


@pytest.mark.parametrize("seed", range(3))
def test_level_set_advection_equivalent_vof(seed):
    from proteus.TransportCoefficients import VOFCoefficients
    rng = numpy.random.default_rng(20 + seed)
    v, field = _velocity(rng)
    tc = VOFCoefficients(checkMass=False)
    tc.eps = float(rng.uniform(0, 0.3))      # the kernel ignores it (and phi)
    tc.q_v = field
    tc.ebqe_v = field.copy()
    tc.ebq_v = None
    tc.q_phi = rng.uniform(-1, 1, SHAPE)
    tc.ebqe_phi = tc.q_phi.copy()
    tc.ebq_phi = None
    adr = load_spec("level_set_advection", vx=float(v[0]), vy=float(v[1]), vz=float(v[2]))
    assert_equivalent(tc, adr, state(rng, 1))


def test_level_set_advection_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("level_set_advection", exact, {"vz": 0.0, "v": {"formula": "(vx, vy)"}}, dt=0.1)


@pytest.mark.parametrize("seed", range(3))
def test_vof_volume_averaged_equivalent(seed):
    from proteus.TransportCoefficients import VolumeAveragedVOFCoefficients
    rng = numpy.random.default_rng(30 + seed)
    v, field = _velocity(rng)
    p0, p1 = float(rng.uniform(0.3, 0.7)), float(rng.uniform(-0.3, 0.3))
    s = state(rng, 1)
    tc = VolumeAveragedVOFCoefficients(checkMass=False)
    tc.eps = 0.0
    tc.q_v = field
    tc.ebqe_v = field.copy()
    tc.ebq_v = None
    tc.q_phi = rng.uniform(-1, 1, SHAPE)
    tc.ebqe_phi = tc.q_phi.copy()
    tc.ebq_phi = None
    tc.q_porosity = numpy.ascontiguousarray(p0 + p1 * s["x"][..., 0] * s["x"][..., 1])
    tc.ebq_porosity = tc.q_porosity.copy()
    adr = load_spec("vof_volume_averaged", vx=float(v[0]), vy=float(v[1]), vz=float(v[2]), **{"ϕ0": p0, "ϕ1": p1})
    assert_equivalent(tc, adr, s)


def test_vof_volume_averaged_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("vof_volume_averaged", exact, {"vz": 0.0, "v": {"formula": "(vx, vy)"}}, dt=0.1)


# ---------------------------------------------------------------- level-set Hamilton-Jacobi classes

@pytest.mark.parametrize("seed", range(3))
def test_unit_square_vortex_level_set_equivalent(seed):
    from proteus.TransportCoefficients import UnitSquareVortexLevelSet
    rng = numpy.random.default_rng(40 + seed)
    assert_equivalent(UnitSquareVortexLevelSet(), load_spec("unit_square_vortex_level_set"), state(rng, 1))


def test_unit_square_vortex_level_set_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    v = "(cos(π t/8) sin(2π y) sin(π x)^2, −cos(π t/8) sin(2π x) sin(π y)^2)"
    _solve("unit_square_vortex_level_set", exact, {"v": {"formula": v}}, dt=0.1)


@pytest.mark.parametrize("seed", range(3))
def test_rotating_velocity_level_set_equivalent(seed):
    from proteus.TransportCoefficients import RotatingVelocityLevelSet
    rng = numpy.random.default_rng(50 + seed)
    assert_equivalent(RotatingVelocityLevelSet(), load_spec("rotating_velocity_level_set"), state(rng, 1))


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


@pytest.mark.parametrize("seed", range(3))
def test_eikonal_equation_equivalent(seed):
    from proteus.TransportCoefficients import EikonalEquationCoefficients
    rng = numpy.random.default_rng(60 + seed)
    rhs = float(rng.uniform(0.3, 2.0))
    adr = load_spec("eikonal_equation", rhs=rhs)
    assert_equivalent(EikonalEquationCoefficients(rhsval=rhs), adr, _gradients_away_from_zero(state(rng, 1), 1))


def test_eikonal_equation_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + x / 2 + y / 3 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 10}
    _solve("eikonal_equation", exact, {"rhs": 1.0}, dt=0.1)


def _d0(xyz):
    return numpy.sqrt((xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.5) ** 2 + (xyz[..., 2] - 0.5) ** 2) - 0.25


@pytest.mark.parametrize("seed", range(3))
def test_redistance_weak_penalty_equivalent(seed, monkeypatch):
    import proteus.TransportCoefficients as TC
    from proteus.ctransportCoefficients import redistanceLevelSetCoefficientsWithWeakPenaltyEvaluate
    from proteus.TransportCoefficients import RedistanceLevelSetWithWeakPenalty
    # legacy defect at f2cec7b6: evaluate() names the kernel bare but it is only imported inside the class body, so the
    # class raises NameError as shipped. The kernel (the oracle) is put where evaluate() looks for it.
    monkeypatch.setattr(TC, "redistanceLevelSetCoefficientsWithWeakPenaltyEvaluate",
                        redistanceLevelSetCoefficientsWithWeakPenaltyEvaluate, raising=False)
    rng = numpy.random.default_rng(70 + seed)
    ew = float(rng.uniform(0.1, 0.4))
    lam = float(rng.uniform(0.2, 3.0))
    s = _gradients_away_from_zero(state(rng, 1, lo=-0.5, hi=0.5), 1)
    tc = RedistanceLevelSetWithWeakPenalty(penaltyParameter=lam)
    tc.eps = ew
    tc.q_u0 = numpy.ascontiguousarray(_d0(s["x"]))
    inside = numpy.abs(tc.q_u0) < ew
    assert inside.any() and (~inside).any(), "the states must cover the smoothed band and outside it"
    adr = load_spec("redistance_weak_penalty", ew=ew, λp=lam)
    assert_equivalent(tc, adr, s)


def test_redistance_weak_penalty_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"d": 1 + x / 2 + y / 3 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 10}
    _solve("redistance_weak_penalty", exact,
           {"d0": {"formula": "sqrt((x − 1/2)^2 + (y − 1/2)^2) − 1/4"}, "ew": 0.2, "λp": 1.0}, dt=0.1)


# ---------------------------------------------------------------- Buckley-Leverett-Liu

@pytest.mark.parametrize("seed", range(3))
def test_buckley_leverett_liu_equivalent(seed):
    from proteus.TransportCoefficients import BuckleyLeverettLiuExample
    rng = numpy.random.default_rng(80 + seed)
    nu = float(rng.uniform(0, 1))     # accepted by the constructor, ignored by the kernel
    assert_equivalent(BuckleyLeverettLiuExample(nu=nu, nc=1, nd=2), load_spec("buckley_leverett_liu"), state(rng, 1))


def test_buckley_leverett_liu_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"S": sympy.Rational(1, 2) + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4}
    _solve("buckley_leverett_liu", exact,
           {"w": {"formula": "(0.01 x/(x² + y² + δ), 0.01 y/(x² + y² + δ))"}}, dt=0.1)


# ---------------------------------------------------------------- ViscousBurgersEqn, Hamilton-Jacobi layout

@pytest.mark.parametrize("seed", range(3))
def test_viscous_burgers_hj_equivalent(seed):
    """ymf's H cannot depend on u, so the spec is the divergence form: the legacy H = u v.grad(u) must equal
    (df/du).grad(u) of the spec's flux f = v u^2/2, and dH = df/du; everything else compares directly."""
    from proteus.TransportCoefficients import ViscousBurgersEqn
    rng = numpy.random.default_rng(90 + seed)
    v = rng.uniform(-1, 1, 3)
    nu = float(rng.uniform(0.01, 1))
    adr = load_spec("viscous_burgers_hj", vx=float(v[0]), vy=float(v[1]), vz=float(v[2]), ν=nu)
    tc = ViscousBurgersEqn(v=list(v), nu=nu, nc=1, nd=3, useHJ=True)
    s = state(rng, 1)
    assert_equivalent_nd(tc, adr, s, skip=("H", "dH", "f", "df"))
    old = legacy(tc, s)
    new, _ = generated(adr, s)
    grad = s[("grad(u)", 0)]
    assert numpy.allclose(old[("H", 0)], numpy.sum(new[("df", 0, 0)] * grad, axis=-1), rtol=1e-12, atol=1e-13)
    assert numpy.allclose(old[("dH", 0, 0)], new[("df", 0, 0)], rtol=1e-12, atol=1e-13)
    assert not numpy.any(old[("f", 0)]), "the HJ layout writes no flux"


def test_viscous_burgers_hj_solves_a_manufactured_solution():
    import sympy
    x, y = _sym()
    exact = {"u": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    _solve("viscous_burgers_hj", exact, {"vx": 1.0, "vy": 0.5, "v": {"formula": "(vx, vy)"}, "ν": 0.01}, dt=0.1)
