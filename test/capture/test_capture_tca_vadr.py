"""C50 capture (tca): the LinearVADR_ConstantCoefficients_{skew,upper,lower,full} systems and NonlinearVADR_pqrst_full
against library/legacy/linear_vadr_*.ymf and nonlinear_vadr_pqrst_full.ymf (nc = 2, 3D unit cube)."""
import numpy
import pytest

from capture_harness import load_spec, state
from capture_tca_helpers import (add_da, assert_equivalent_nd, random_tensor, tensor_coefficients,
                                 vector_coefficients)

VARIANTS = ("skew", "upper", "lower", "full")


def _linear_params(rng):
    M = [float(rng.uniform(0.2, 2)) for _ in range(2)]
    A = [numpy.ascontiguousarray(random_tensor(rng, 0.7) + 2 * numpy.eye(3)) for _ in range(2)]
    B = [numpy.ascontiguousarray(rng.uniform(-1.5, 1.5, 3)) for _ in range(2)]
    C = [float(rng.uniform(-1, 1)) for _ in range(2)]
    coeffs = {}
    for k in range(2):
        coeffs["M%d" % k] = M[k]
        coeffs["C%d" % k] = C[k]
        coeffs.update(tensor_coefficients("A%d" % k, A[k]))
        coeffs.update(vector_coefficients("B%d" % k, B[k]))
    return M, A, B, C, coeffs


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seed", range(3))
def test_linear_vadr_equivalent(variant, seed):
    from proteus import TransportCoefficients as TC
    rng = numpy.random.default_rng(100 * (VARIANTS.index(variant) + 1) + seed)
    M, A, B, C, coeffs = _linear_params(rng)
    cls = getattr(TC, "LinearVADR_ConstantCoefficients_" + variant)
    tc = cls(nc=2, M=M, A=A, B=B, C=C)
    if variant == "full":
        tc.eps = float(rng.uniform(0.05, 0.6))
        coeffs["cpl"] = tc.eps
    adr = load_spec("linear_vadr_" + variant, **coeffs)
    assert_equivalent_nd(tc, adr, state(rng, 2))


@pytest.mark.parametrize("seed", range(3))
def test_nonlinear_vadr_pqrst_full_equivalent(seed):
    from proteus.TransportCoefficients import NonlinearVADR_pqrst_full
    rng = numpy.random.default_rng(500 + seed)
    M, A, B, C, coeffs = _linear_params(rng)
    p = [float(rng.uniform(1.2, 3)) for _ in range(2)]
    q = [float(rng.uniform(1.2, 3)) for _ in range(2)]
    r = [float(rng.uniform(1.2, 3)) for _ in range(2)]
    s_ = [float(rng.uniform(1.2, 3)) for _ in range(2)]
    t_ = [float(rng.uniform(0.2, 2)) for _ in range(2)]
    for k in range(2):
        coeffs.update({"p%d" % k: p[k], "q%d" % k: q[k], "s%d" % k: s_[k], "t%d" % k: t_[k]})
    tc = NonlinearVADR_pqrst_full(nc=2, M=dict(enumerate(M)), A=dict(enumerate(A)), B=dict(enumerate(B)),
                                  C=dict(enumerate(C)), p=dict(enumerate(p)), q=dict(enumerate(q)),
                                  r=dict(enumerate(r)), s=dict(enumerate(s_)), t=dict(enumerate(t_)))
    tc.eps = float(rng.uniform(0.005, 0.3))
    coeffs["cpl"] = tc.eps
    add_da(tc)
    adr = load_spec("nonlinear_vadr_pqrst_full", **coeffs)
    assert_equivalent_nd(tc, adr, state(rng, 2), check_da=True)


# ---- solves (no legacy import) ----------------------------------------------------------------------------------

def _two_d(coeffs, nc=2):
    """The spec's 3D vector/tensor formulas replaced by their 2D versions."""
    for k in range(nc):
        coeffs["B%d" % k] = {"formula": "(B%dx, B%dy)" % (k, k)}
        coeffs["A%d" % k] = {"formula": "outer((1, 0), (A%dxx, A%dxy)) + outer((0, 1), (A%dyx, A%dyy))"
                             % (k, k, k, k)}
    return coeffs


def _solve(name, extra=None):
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = sympy.symbols("x y", real=True)
    exact = {"u0": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2,
             "u1": 1 + x * y / 2 + sympy.sin(sympy.pi * x) / 4}
    coeffs = {"B0y": 0.5, "B1y": -0.3, "A0xy": 0.2, "A0yx": -0.1, "A1xy": 0.1, "A1yx": 0.3, "C0": 0.5, "C1": -0.2}
    coeffs.update(extra or {})
    errors = mms_solve(name, exact, coefficients=_two_d(coeffs), dt=0.1, steps=2)
    assert_converges(errors)


@pytest.mark.parametrize("variant", VARIANTS)
def test_linear_vadr_solves_a_manufactured_solution(variant):
    _solve("linear_vadr_" + variant)


def test_nonlinear_vadr_pqrst_full_solves_a_manufactured_solution():
    _solve("nonlinear_vadr_pqrst_full", {"p0": 2.0, "q0": 2.0, "s0": 1.5, "t0": 1.0, "p1": 1.5, "q1": 2.0,
                                         "s1": 2.0, "t1": 0.5})
