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


def _vof_formula(rng):
    """A volume-fraction field 3.0x - 0.9 + 0.2 sin(5y) z: leaves [0, 1] at some points, so the clamp is exercised."""
    a, b, c = 3.0, -0.9, _rand(rng, 0.1, 0.4)
    spec = "%r x + %r + %r sin(5y) z" % (a, b, c)
    return spec, (lambda x: a * x[..., 0] + b + c * numpy.sin(5 * x[..., 1]) * x[..., 2])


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
