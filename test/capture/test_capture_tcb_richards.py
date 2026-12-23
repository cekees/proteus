"""C50 capture (tcb): the Richards-type coefficient classes against library/legacy/richards_*.

Specs: ``richards_mvg_head`` (Mualem-van Genuchten, head form), ``richards_bcb_head`` (Brooks-Corey-Burdine),
``richards_jleverett`` and ``richards_jleverett_ani`` (Leverett J laws), ``richards_seepage_brezis`` (seepage face).
The legacy classes are imported inside the pointwise tests only: those tests go with the legacy code, the solves stay.
"""
import numpy
import pytest

from capture_harness import ND, SHAPE, generated, legacy, load_spec, state
from capture_tcb_helpers import Legacy, assert_equivalent_da, generated_da, legacy_da

LOW, HIGH = -3.0, -0.05          # unsaturated heads (psi < 0): the branch every spec captures for any n > 1
BOTH = (-2.5, 1.0)               # unsaturated and saturated heads (psi > 0): needs n > 2 for the spec's derivatives


def vg_params(rng, n_lo=2.1):
    thetaR = float(rng.uniform(0.03, 0.15))
    return dict(rho=float(rng.uniform(0.8, 1.2)), beta=float(rng.uniform(0.0, 0.3)), Ks=float(rng.uniform(0.2, 3.0)),
                thetaR=thetaR, thetaSR=float(rng.uniform(0.2, 0.4)), alpha=float(rng.uniform(0.5, 2.0)),
                n=float(rng.uniform(n_lo, 3.5)), g=rng.uniform(-10.0, 10.0, 3))


def vg_spec(P, name="richards_mvg_head", beta=True):
    return load_spec(name, ρ=P["rho"], β=P["beta"] if beta else 0.0, gx=float(P["g"][0]), gy=float(P["g"][1]),
                     gz=float(P["g"][2]), Ks=P["Ks"], θR=P["thetaR"], θS=P["thetaR"] + P["thetaSR"], α=P["alpha"],
                     n=P["n"])


def per_element(rng, s, nc=1):
    """The state with every quadrature point of an element at the same head (L2proj classes average over an element)."""
    for i in range(nc):
        s[("u", i)] = numpy.repeat(s[("u", i)][:, :1], SHAPE[1], axis=1)
    return s


def dV_extra(rng, nd=ND):
    dV = rng.uniform(0.5, 1.5, SHAPE)
    return {("dV_u", 0): dV, "abs(det(J))": numpy.repeat(6.0 * dV.sum(axis=1, keepdims=True), SHAPE[1], axis=1)}


def constant_params_func(P, sat_form="vg"):
    def setParams(x, vgm_n, vgm_alpha, Ks, thetaR, thetaSR):
        vgm_n[...] = P["n"]
        vgm_alpha[...] = P["alpha"]
        Ks[...] = P["Ks"]
        thetaR[...] = P["thetaR"]
        thetaSR[...] = P["thetaSR"]
    return setParams


# ------------------------------------------------------------------------------------------------------------------
# Mualem-van Genuchten, head form
# ------------------------------------------------------------------------------------------------------------------


class _Mesh:
    """Three elements, every face exterior: each element is its own upwind neighbour."""

    def __init__(self, nd):
        self.elementBoundaryElementsArray = numpy.array([[e // (nd + 1), -1] for e in range(3 * (nd + 1))], dtype="i")
        self.elementBoundariesArray = numpy.arange(3 * (nd + 1), dtype="i").reshape(3, nd + 1)


# ------------------------------------------------------------------------------------------------------------------
# total head: the same PDE, the elevation in the potential
# ------------------------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------------------------
# Brooks-Corey-Burdine
# ------------------------------------------------------------------------------------------------------------------

def bcb_params(rng):
    return dict(rho=float(rng.uniform(0.8, 1.2)), beta=float(rng.uniform(0.0, 0.3)), Ks=float(rng.uniform(0.2, 3.0)),
                thetaR=float(rng.uniform(0.03, 0.15)), thetaSR=float(rng.uniform(0.2, 0.4)),
                lam=float(rng.uniform(0.8, 3.0)), pd=float(rng.uniform(0.3, 1.0)), g=rng.uniform(-10.0, 10.0, 3))


def bcb_spec(P, beta=True):
    return load_spec("richards_bcb_head", ρ=P["rho"], β=P["beta"] if beta else 0.0, gx=float(P["g"][0]),
                     gy=float(P["g"][1]), gz=float(P["g"][2]), Ks=P["Ks"], θR=P["thetaR"],
                     θS=P["thetaR"] + P["thetaSR"], λ=P["lam"], pd=P["pd"])


# ------------------------------------------------------------------------------------------------------------------
# Leverett J
# ------------------------------------------------------------------------------------------------------------------

def jl_params(rng):
    return dict(rho=float(rng.uniform(0.8, 1.2)), beta=float(rng.uniform(0.0, 0.3)), phi=float(rng.uniform(0.2, 0.5)),
                psiD=float(rng.uniform(0.5, 2.0)), ns=float(rng.uniform(1.5, 3.0)), nk=float(rng.uniform(1.5, 4.0)),
                Swirr=float(rng.uniform(0.02, 0.2)), Snwr=float(rng.uniform(0.01, 0.1)), g=rng.uniform(-10.0, 10.0, 3))


class _Mesh1:
    def __init__(self):
        self.elementMaterialTypes = numpy.zeros(SHAPE[0], dtype="i")


# ------------------------------------------------------------------------------------------------------------------
# seepage face
# ------------------------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------------------------
# a class that cannot run
# ------------------------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------------------------
# solves (no legacy imports)
# ------------------------------------------------------------------------------------------------------------------

def _x_y():
    import sympy
    return sympy.symbols("x y", real=True)


GRAVITY_2D = {"g": {"formula": "(gx, gy)"}, "gx": 0.0, "gy": -1.0}


def test_richards_mvg_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _x_y()
    exact = {"ψ": -1.5 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4}
    errors = mms_solve("richards_mvg_head", exact, coefficients=dict(GRAVITY_2D, β=0.05), dt=0.1, steps=2)
    assert_converges(errors)


def test_richards_bcb_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _x_y()
    exact = {"ψ": -1.5 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4}
    errors = mms_solve("richards_bcb_head", exact, coefficients=dict(GRAVITY_2D, β=0.05), dt=0.1, steps=2)
    assert_converges(errors)


def test_richards_jleverett_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _x_y()
    exact = {"ψ": -0.5 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 8}
    errors = mms_solve("richards_jleverett", exact, coefficients=dict(GRAVITY_2D, β=0.05), dt=0.1, steps=2)
    assert_converges(errors)


def test_richards_jleverett_ani_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _x_y()
    exact = {"ψ": -1.5 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 4}
    errors = mms_solve("richards_jleverett_ani", exact,
                       coefficients={"β": 0.05, "ex": {"formula": "(1, 0)"}, "ey": {"formula": "(0, 1)"},
                                     "ez": {"formula": "(0, 0)"}, "gx": 0.0, "gy": -1.0,
                                     "g": {"formula": "(gx, gy)"}, "kr0x": 1.0, "kr0y": 0.5},
                       dt=0.1, steps=2)
    assert_converges(errors)


def test_richards_seepage_brezis_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _x_y()
    exact = {"ψ": 0.05 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 20}
    errors = mms_solve("richards_seepage_brezis", exact, coefficients=dict(GRAVITY_2D, ε=0.5), dt=0.1, steps=2)
    assert_converges(errors)
