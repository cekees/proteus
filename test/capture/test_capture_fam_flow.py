"""C50 capture (tag fam): Navier-Stokes, Stokes, two-phase VOF Navier-Stokes and Stokes, moving-mesh elasticity.

Specs: library/legacy/family_navier_stokes[_2d], family_stokes_p[_2d], family_twophase_ns_vof[_2d],
family_twophase_stokes_vof[_2d], family_moving_mesh[_2d]. The equivalence tests run the 3D branch of each legacy class
against the 3D spec; the solve tests run the 2D companion spec (the unit-square mesh of capture_solve), whose nd=2
routine is the same formulas without the z terms (not run against the legacy 2D routine: the harness is 3D).
"""
import numpy
import pytest

from capture_harness import SHAPE, assert_equivalent, state, legacy

from test_capture_fam_common import keep_c, load


def _rand(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _fix_w_advection_jacobian(cls, move_h=False):
    """The legacy class with its 3D C routine's wrong-slot outputs moved where they belong, so the rest of the class
    is compared: dmom_w_adv_v[k*3+0] = w should be dmom_w_adv_v[k*3+1] (d(w v)/dv = w in the y component; found by this
    capture, NavierStokes_3D_Evaluate and TwophaseNavierStokes_VOF_SO_3D_Evaluate), and with ``move_h`` the Python wrapper's
    c[('H',0)] for the u-momentum Hamiltonian (should be ('H',1))."""
    class Fixed(keep_c(cls)):
        def evaluate(self, t, c):
            super().evaluate(t, c)
            df = c[("df", 3, 2)]
            df[..., 1] = df[..., 0]
            df[..., 0] = 0.0
            if move_h:
                c[("H", 1)][...] = c[("H", 0)]
                c[("H", 0)][...] = 0.0
    return Fixed


@pytest.mark.parametrize("seed", range(3))
def test_navier_stokes_equivalent(seed):
    from proteus.TransportCoefficients import NavierStokes
    rng = numpy.random.default_rng(seed)
    rho, nu, g = _rand(rng, 0.5, 2000), _rand(rng, 1e-3, 1.0), rng.uniform(-10, 10, 3)
    adr = load("family_navier_stokes", hamiltonian_gradients=("p",), ρ=rho, ν=nu,
               gx=float(g[0]), gy=float(g[1]), gz=float(g[2]))
    tc = _fix_w_advection_jacobian(NavierStokes)(rho=rho, nu=nu, g=list(g), nd=3)
    assert_equivalent(tc, adr, state(rng, 4))


def test_navier_stokes_3d_w_advection_jacobian_is_in_the_wrong_slot():
    """Finding: NavierStokes_3D_Evaluate (and TwophaseNavierStokes_VOF_SO_3D_Evaluate) set dmom_w_adv_v[k*3+0] = w, the
    derivative of the y flux of w momentum (w v) with respect to v is stored in the x slot: df(3,2) = (w, 0, 0) where
    it should be (0, w, 0). The residual is right, the Newton Jacobian is not."""
    from proteus.TransportCoefficients import NavierStokes
    rng = numpy.random.default_rng(0)
    s = state(rng, 4)
    out = legacy(NavierStokes(nd=3), s)
    w = s[("u", 3)]
    assert numpy.allclose(out[("df", 3, 2)][..., 0], w) and not numpy.any(out[("df", 3, 2)][..., 1])


def _stokes_p_3d_with_npoints(cls):
    """StokesP.evaluate (nd=3) cannot run: it calls ctransportCoefficients.StokesP_3D_Evaluate without the leading
    ``nPoints`` argument that the Cython wrapper requires (TypeError: takes exactly 30 positional arguments (29 given),
    a legacy defect found by this capture; the nd=2 wrapper has no nPoints). This subclass makes the call the way the
    class intends, adding ``nPoints``, so the C routine is what is compared."""
    from proteus.ctransportCoefficients import StokesP_3D_Evaluate

    class Fixed(cls):
        def evaluate(self, t, c):
            StokesP_3D_Evaluate(c[("u", 0)].size, self.rho, self.nu, self.g,
                                c[("u", 0)], c[("u", 1)], c[("u", 2)], c[("u", 3)],
                                c[("m", 1)], c[("dm", 1, 1)], c[("m", 2)], c[("dm", 2, 2)], c[("m", 3)],
                                c[("dm", 3, 3)], c[("f", 0)], c[("df", 0, 1)], c[("df", 0, 2)], c[("df", 0, 3)],
                                c[("f", 1)], c[("df", 1, 0)], c[("f", 2)], c[("df", 2, 0)], c[("f", 3)],
                                c[("df", 3, 0)], c[("a", 1, 1)], c[("a", 2, 2)], c[("a", 3, 3)],
                                c[("r", 1)], c[("r", 2)], c[("r", 3)])
    return Fixed


def test_stokes_p_3d_evaluate_raises_type_error():
    """Finding: StokesP(nd=3).evaluate raises TypeError (the Cython wrapper wants nPoints, the class does not pass it)."""
    from proteus.TransportCoefficients import StokesP
    rng = numpy.random.default_rng(0)
    with pytest.raises(TypeError):
        legacy(StokesP(nd=3), state(rng, 4))


@pytest.mark.parametrize("seed", range(3))
def test_stokes_p_equivalent(seed):
    from proteus.TransportCoefficients import StokesP
    rng = numpy.random.default_rng(seed)
    rho, nu, g = _rand(rng, 0.5, 2000), _rand(rng, 1e-3, 1.0), rng.uniform(-10, 10, 3)
    adr = load("family_stokes_p", ρ=rho, ν=nu, gx=float(g[0]), gy=float(g[1]), gz=float(g[2]))
    assert_equivalent(_stokes_p_3d_with_npoints(StokesP)(rho=rho, nu=nu, g=list(g), nd=3), adr, state(rng, 4))


def _vof_formula(rng):
    """A volume-fraction field 3.0x - 0.9 + 0.2 sin(5y) z: leaves [0, 1] at some points, so the clamp is exercised."""
    a, b, c = 3.0, -0.9, _rand(rng, 0.1, 0.4)
    spec = "%r x + %r + %r sin(5y) z" % (a, b, c)
    return spec, (lambda x: a * x[..., 0] + b + c * numpy.sin(5 * x[..., 1]) * x[..., 2])


@pytest.mark.parametrize("seed", range(3))
def test_twophase_navier_stokes_vof_equivalent(seed):
    from proteus.TransportCoefficients import TwophaseNavierStokes_VOF_SO
    rng = numpy.random.default_rng(seed)
    rho0, rho1, nu0, nu1 = _rand(rng, 100, 2000), _rand(rng, 0.5, 5), _rand(rng, 1e-3, 1e-1), _rand(rng, 1e-2, 1.0)
    g = rng.uniform(-10, 10, 3)
    formula, field = _vof_formula(rng)
    adr = load("family_twophase_ns_vof", hamiltonian_gradients=("p",), vof={"formula": formula}, ρ0=rho0, ρ1=rho1,
               ν0=nu0, ν1=nu1, gx=float(g[0]), gy=float(g[1]), gz=float(g[2]))
    s = state(rng, 4)
    s["x"][0, 0, 0], s["x"][0, 1, 0] = 0.06, 0.94       # one point below 0 and one above 1
    vof = field(s["x"])
    assert numpy.any(vof < 0) and numpy.any(vof > 1)

    tc = _fix_w_advection_jacobian(TwophaseNavierStokes_VOF_SO, move_h=True)(
        rho_0=rho0, nu_0=nu0, rho_1=rho1, nu_1=nu1, g=list(g), nd=3)
    tc.eps = 0.1
    tc.q_vof = vof
    assert_equivalent(tc, adr, s)


def test_twophase_navier_stokes_vof_3d_writes_h_into_the_pressure_slot():
    """Finding: TwophaseNavierStokes_VOF_SO.evaluate (nd=3) passes c[('H',0)] for the u-momentum Hamiltonian, so the
    legacy class puts (grad p)_x/rho into the pressure equation's Hamiltonian and leaves c[('H',1)] zero (the 2D branch
    and TwophaseStokes_VOF_SO pass ('H',1))."""
    from proteus.TransportCoefficients import TwophaseNavierStokes_VOF_SO
    rng = numpy.random.default_rng(0)
    tc = TwophaseNavierStokes_VOF_SO(nd=3, g=[0.0, 0.0, -9.8])
    tc.eps = 0.1
    s = state(rng, 4)
    tc.q_vof = rng.uniform(0.1, 0.9, SHAPE)
    out = legacy(tc, s)
    assert numpy.any(out[("H", 0)] != 0.0)
    assert not numpy.any(out[("H", 1)])
    assert numpy.any(out[("H", 2)] != 0.0) and numpy.any(out[("H", 3)] != 0.0)


@pytest.mark.parametrize("seed", range(3))
def test_twophase_stokes_vof_equivalent(seed):
    from proteus.TransportCoefficients import TwophaseStokes_VOF_SO
    rng = numpy.random.default_rng(seed)
    rho0, rho1, nu0, nu1 = _rand(rng, 100, 2000), _rand(rng, 0.5, 5), _rand(rng, 1e-3, 1e-1), _rand(rng, 1e-2, 1.0)
    g = rng.uniform(-10, 10, 3)
    formula, field = _vof_formula(rng)
    adr = load("family_twophase_stokes_vof", vof={"formula": formula}, ρ0=rho0, ρ1=rho1, ν0=nu0, ν1=nu1,
               gx=float(g[0]), gy=float(g[1]), gz=float(g[2]))
    s = state(rng, 4)
    s["x"][0, 0, 0], s["x"][0, 1, 0] = 0.06, 0.94
    tc = TwophaseStokes_VOF_SO(rho_0=rho0, nu_0=nu0, rho_1=rho1, nu_1=nu1, g=list(g), nd=3)
    tc.eps = 0.1
    tc.q_vof = field(s["x"])
    assert numpy.any(tc.q_vof < 0) and numpy.any(tc.q_vof > 1)
    assert_equivalent(tc, adr, s)


@pytest.mark.parametrize("seed", range(3))
def test_moving_mesh_equivalent(seed):
    from proteus.TransportCoefficients import MovingMesh
    rng = numpy.random.default_rng(seed)
    E, nu, jdet = _rand(rng, 0.5, 20), _rand(rng, 0.05, 0.45), _rand(rng, 0.2, 3.0)
    g = rng.uniform(-3, 3, 3)
    adr = load("family_moving_mesh", E=E, ν=nu, Jdet=jdet, gx=float(g[0]), gy=float(g[1]), gz=float(g[2]))

    def add_det_j(tc, c):
        c["sqrt(det(g))"] = numpy.full(SHAPE, jdet)
    tc = keep_c(MovingMesh, add_det_j)(E=E, nu=nu, g=list(g), nd=3)
    assert_equivalent(tc, adr, state(rng, 3))


# ---- solves (2D companions) ----

def _bump(sin_amplitude=0.25):
    import sympy
    x, y = sympy.symbols("x y", real=True)
    return sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) * sin_amplitude, x, y


def test_navier_stokes_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    b, x, y = _bump()
    exact = {"p": 1 + b, "u": 1 + b, "v": 1 - b}
    errors = mms_solve("family_navier_stokes_2d", exact, coefficients={"ρ": 1.0, "ν": 0.1, "gy": -1.0},
                       dt=0.1, steps=2)
    assert_converges(errors)


def test_stokes_p_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    b, x, y = _bump()
    exact = {"p": 1 + b, "u": 1 + b, "v": 1 - b}
    errors = mms_solve("family_stokes_p_2d", exact, coefficients={"ρ": 1.0, "ν": 0.1, "gy": -1.0}, dt=0.1, steps=2)
    assert_converges(errors)


def test_twophase_navier_stokes_vof_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    b, x, y = _bump()
    exact = {"p": 1 + b, "u": 1 + b, "v": 1 - b}
    errors = mms_solve("family_twophase_ns_vof_2d", exact,
                       coefficients={"ρ0": 2.0, "ρ1": 1.0, "ν0": 0.1, "ν1": 0.05, "gy": -1.0}, dt=0.1, steps=2)
    assert_converges(errors)


def test_twophase_stokes_vof_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    b, x, y = _bump()
    exact = {"p": 1 + b, "u": 1 + b, "v": 1 - b}
    errors = mms_solve("family_twophase_stokes_vof_2d", exact,
                       coefficients={"ρ0": 2.0, "ρ1": 1.0, "ν0": 0.1, "ν1": 0.05, "gy": -1.0}, dt=0.1, steps=2)
    assert_converges(errors)


def test_moving_mesh_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    b, x, y = _bump()
    exact = {"hx": b, "hy": -b}
    errors = mms_solve("family_moving_mesh_2d", exact, coefficients={"E": 2.0, "ν": 0.3, "Jdet": 1.5})
    assert_converges(errors)
