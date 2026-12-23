"""C50 capture (tca): LinearElasticity (nd = 1, 2, 3) and the diffusive-wave classes (nd = 1, 2) against
library/legacy/linear_elasticity_{1,2,3}d.ymf and diffusive_wave.ymf.

DiffusiveWave is a PARTIAL capture: the legacy kernel's diffusion coefficient depends on |grad u|, which an ADR
coefficient cannot do; the spec carries the gradient factor G = |grad H|^(1-gamma) as a given coefficient and the tests
hold it fixed (every state has |grad H| = g0, G = g0^(1-gamma))."""
import numpy
import pytest

from capture_tca_helpers import add_da, assert_equivalent_nd, load_spec_nd, state_nd


# ---------------------------------------------------------------- LinearElasticity

@pytest.mark.parametrize("nd", (1, 2, 3))
@pytest.mark.parametrize("seed", range(3))
def test_linear_elasticity_equivalent(nd, seed):
    from proteus.TransportCoefficients import LinearElasticity
    rng = numpy.random.default_rng(1000 * nd + seed)
    E = float(rng.uniform(0.5, 5.0))
    nu = float(rng.uniform(0.05, 0.45))
    g = rng.uniform(-10, 10, nd)
    coeffs = {"E": E, "ν": nu}
    if nd > 1:                                     # the 1D kernel has no body force
        coeffs.update({"g" + "xyz"[i]: float(g[i]) for i in range(nd)})
    tc = LinearElasticity(E=E, nu=nu, g=list(g), nd=nd)
    adr = load_spec_nd("linear_elasticity_%dd" % nd, nd, **coeffs)
    assert_equivalent_nd(tc, adr, state_nd(numpy.random.default_rng(seed), nd, nd), nd=nd)


@pytest.mark.parametrize("seed", range(1))
def test_linear_elasticity_solves_a_manufactured_solution(seed):
    """2D (the harness solves on the unit square); the 1D and 3D specs differ only in the number of components."""
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = sympy.symbols("x y", real=True)
    exact = {"hx": sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4 + x / 10,
             "hy": sympy.cos(sympy.pi * x) * y * (1 - y) / 4}
    errors = mms_solve("linear_elasticity_2d", exact, coefficients={"E": 2.0, "ν": 0.3})
    assert_converges(errors)


# ---------------------------------------------------------------- DiffusiveWave_1D / _2D

def _gradient_of_norm(rng, nd, g0):
    shape = (3, 4)
    if nd == 1:
        return g0 * rng.choice([-1.0, 1.0], shape + (1,))
    d = rng.normal(size=shape + (nd,))
    return g0 * d / numpy.linalg.norm(d, axis=-1, keepdims=True)


@pytest.mark.parametrize("nd", (1, 2))
@pytest.mark.parametrize("seed", range(3))
def test_diffusive_wave_equivalent(nd, seed):
    from proteus.TransportCoefficients import DiffusiveWave_1D, DiffusiveWave_2D
    rng = numpy.random.default_rng(2000 + 10 * nd + seed)
    alpha = float(rng.uniform(1.2, 2.5))
    gamma = float(rng.uniform(0.2, 0.9))
    eps = float(rng.uniform(1e-4, 1e-1))
    g0 = float(rng.uniform(0.3, 2.0))
    tc = DiffusiveWave_1D(alpha=alpha, gamma=gamma, epsilon=eps) if nd == 1 else \
        DiffusiveWave_2D(nd=2, alpha=alpha, gamma=gamma, epsilon=eps)
    add_da(tc, nd)
    s = state_nd(rng, 1, nd)
    s[("grad(u)", 0)] = numpy.ascontiguousarray(_gradient_of_norm(rng, nd, g0))
    s["x"][..., 2] = 0.2 + 0.3 * s["x"][..., 0]        # the kernels read the bed elevation from x[..., 2]
    adr = load_spec_nd("diffusive_wave", nd, **{"α": alpha, "γ": gamma, "ε": eps, "G": g0 ** (1.0 - gamma)})
    assert_equivalent_nd(tc, adr, s, nd=nd, check_da=True)


def test_diffusive_wave_solves_a_manufactured_solution():
    """The lagged-gradient problem: G(x, y) = |grad H*|^(1-gamma) of the exact solution is the coefficient."""
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = sympy.symbols("x y", real=True)
    exact = {"H": 1 + x / 2 + y / 3 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 10}
    gx, gy = sympy.diff(exact["H"], x), sympy.diff(exact["H"], y)
    G = "(%s)^((1 − γ)/2)" % str(gx ** 2 + gy ** 2).replace("**", "^")
    errors = mms_solve("diffusive_wave", exact, coefficients={"G": {"formula": G}}, dt=0.1)
    assert_converges(errors)
