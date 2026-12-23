"""C50 capture (sgesc): the legacy ShockCapturing classes against their recorded formulas and ymf's shock-capturing words.

ymf's ``shock_capturing: {factor, beta, reference, lagged}`` (``ymf/symbolic/ufl.py`` ``_shock_capturing``) is, with the strong
residual ``R`` and ``G = J^-T J^-1``::

    tau: metric        nu_sc = factor |R| (1/sqrt(g.G g + 1e-12))^(2-beta) (1/(reference sqrt(G:G + 1e-12)))^(beta-1)
    tau: element_size  nu_sc = factor h |R| / (2 sqrt(|g|^2 + 1e-12))                       (g = grad u)

Each legacy class runs through its own ``initializeElementQuadrature`` / ``calculateNumericalDiffusion`` on random
residuals, gradients and element diameters. What is tested, per class: (1) the formula recorded in the capture table
(numpy, written from the C routine) equals the class; (2) for the ResGradQuad family, which is the element-size word with a
different regularization, the measured relative difference to the word. Only (1) is an equivalence of the class with its
own recorded formula; no class here is equal to a ymf word to round-off (see the table: ymf gaps). Legacy imports are inside
the tests.
"""
import os

import numpy
import pytest

ND, NE, NQ = 3, 5, 6

YMF_ELEMENT_SIZE_SC_LINE = "return factor * h * abs(R) / (2.0 * ufl.sqrt(ufl.inner(gu, gu) + 1e-12))"


class _Coefficients(object):
    def __init__(self, nc):
        self.nc = nc
        self.diffusion = {}


class _Mesh(object):
    def __init__(self, h):
        self.elementDiametersArray = h


def _arrays(rng, nc):
    shape = (NE, NQ)
    q = {"h": rng.uniform(0.05, 0.5, NE)}
    for ci in range(nc):
        q[("u", ci)] = rng.uniform(0.1, 0.9, shape)
        q[("numDiff", ci, ci)] = numpy.zeros(shape)
        q[("pdeResidual", ci)] = rng.uniform(-1, 1, shape)
        q[("grad(u)", ci)] = rng.uniform(-1, 1, shape + (ND,))
        q[("mt", ci)] = rng.uniform(-2, 2, shape)
        q[("df", ci, ci)] = rng.uniform(-1, 1, shape + (ND,))
        q[("dH", ci, ci)] = rng.uniform(-1, 1, shape + (ND,))
        q[("H", ci)] = rng.uniform(-1, 1, shape)
    return q


def _run(sc, q, nc):
    sc.initializeElementQuadrature(_Mesh(q["h"]), 0.0, q)
    sc.calculateNumericalDiffusion(q)


def _norm(g):
    return numpy.sqrt(numpy.sum(g * g, axis=-1))


# ---------------------------------------------------------------------------------------------- recorded formulas

def resgrad_quad(c, h, R, g):
    """calculateNumericalDiffusionResGradQuad: c h/2 |R| / (|g| + 1e-8), pointwise."""
    return c * 0.5 * h[:, None] * numpy.abs(R) / (_norm(g) + 1e-8)


def resgrad(c, h, R, g):
    """calculateNumericalDiffusionResGrad: one value per element, max_k of c h/2 max_j|R_j| / |g_k| over the points with
    |g_k| > c h/2 max|R| 1e-8 (the others count 0)."""
    out = numpy.zeros_like(R)
    for e in range(R.shape[0]):
        num = c * 0.5 * h[e] * numpy.max(numpy.abs(R[e]))
        den = _norm(g[e])
        vals = numpy.where(den > num * 1e-8, num / numpy.where(den > 0, den, 1.0), 0.0)
        out[e] = vals.max()
    return out


def eikonal(c, h, R):
    """calculateNumericalDiffusionEikonal: c h/2 |R|, no gradient."""
    return c * 0.5 * h[:, None] * numpy.abs(R)


def advection_a1(c, h, R, mt, df):
    """calculateNumericalDiffusion_A_1: c h |R| / (|m_t| + |f'|)."""
    return c * h[:, None] * numpy.abs(R) / (numpy.abs(mt) + _norm(df))


def juanes(c, usc, h, R):
    """calculateNumericalDiffusionResGradJuanes: c h/2 max|R| / (|uSC|/h) per element (0 if the denominator is below the guard)."""
    out = numpy.zeros_like(R)
    for e in range(R.shape[0]):
        num = c * 0.5 * h[e] * numpy.max(numpy.abs(R[e]))
        den = abs(usc) / h[e]
        out[e] = num / den if den > num * 1e-8 else 0.0
    return out


def jaffre(c, beta, h, R):
    """calculateNumericalDiffusionJaffre: c h^(2-beta) max_k |R_k| per element."""
    return numpy.repeat((c * h ** (2.0 - beta) * numpy.max(numpy.abs(R), axis=1))[:, None], R.shape[1], axis=1)


def ymf_element_size_sc(factor, h, R, g):
    """ymf's shock-capturing viscosity, ``tau: element_size``."""
    return factor * h[:, None] * numpy.abs(R) / (2.0 * numpy.sqrt(numpy.sum(g * g, axis=-1) + 1e-12))


def test_the_transcribed_ymf_shock_capturing_word_is_the_one_ymf_states():
    import importlib.util
    spec = importlib.util.find_spec("ymf")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("ymf is not importable")
    path = os.path.join(list(spec.submodule_search_locations)[0], "symbolic", "ufl.py")
    if not os.path.exists(path):
        pytest.skip("this ymf has no symbolic/ufl.py")
    with open(path, encoding="utf-8") as handle:
        assert YMF_ELEMENT_SIZE_SC_LINE in handle.read()


# ---------------------------------------------------------------------------------------------- the classes

@pytest.mark.parametrize("seed", range(3))
def test_resgradquad_delaylag_sc_equivalent_to_recorded_formula_and_to_ymf_element_size_up_to_regularization(seed):
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(seed)
    q = _arrays(rng, 2)
    c = float(rng.uniform(0.1, 1.0))
    sc = ShockCapturing.ResGradQuadDelayLag_SC(_Coefficients(2), ND, shockCapturingFactor=c, lag=True, nStepsToDelay=2)
    _run(sc, q, 2)
    for ci in range(2):
        mine = resgrad_quad(c, q["h"], q[("pdeResidual", ci)], q[("grad(u)", ci)])
        assert numpy.allclose(sc.numDiff[ci], mine, rtol=1e-13, atol=0)
        word = ymf_element_size_sc(c, q["h"], q[("pdeResidual", ci)], q[("grad(u)", ci)])
        rel = numpy.max(numpy.abs(sc.numDiff[ci] / word - 1.0))
        print("ResGradQuad vs ymf element_size shock capturing: max relative difference %.3e" % rel)
        assert rel < 1e-6                      # the 1e-8 regularization of |g| against sqrt(|g|^2 + 1e-12)


@pytest.mark.parametrize("seed", range(2))
def test_resgradquad_delaylag_sc_isotropic_history_equivalent(seed):
    """``isotropic=True`` replaces numDiff of every component by their pointwise maximum at the end of a step."""
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(20 + seed)
    q = _arrays(rng, 3)
    sc = ShockCapturing.ResGradQuadDelayLag_SC(_Coefficients(3), ND, shockCapturingFactor=0.4, lag=True, nStepsToDelay=1,
                                               isotropic=True)
    _run(sc, q, 3)
    each = [resgrad_quad(0.4, q["h"], q[("pdeResidual", ci)], q[("grad(u)", ci)]) for ci in range(3)]
    sc.updateShockCapturingHistory()
    for ci in range(3):
        assert numpy.allclose(sc.numDiff[ci], numpy.maximum.reduce(each), rtol=1e-13, atol=0)


@pytest.mark.parametrize("cls_name", ["NavierStokes_SC", "NavierStokes_SC_opt"])
def test_navierstokes_sc_velocity_components_equivalent_to_resgradquad(cls_name):
    """Pressure (component 0) carries no shock capturing; components 1..nc-1 get ResGradQuad."""
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(31)
    q = _arrays(rng, 3)
    sc = getattr(ShockCapturing, cls_name)(_Coefficients(3), ND, shockCapturingFactor=0.3, lag=True, nStepsToDelay=3)
    _run(sc, q, 3)
    assert 0 not in sc.numDiff
    for ci in (1, 2):
        mine = resgrad_quad(0.3, q["h"], q[("pdeResidual", ci)], q[("grad(u)", ci)])
        assert numpy.allclose(sc.numDiff[ci], mine, rtol=1e-13, atol=0)


@pytest.mark.parametrize("cls_name", ["ResGradFFDarcy_SC", "ResGradFFDarcyDelayLag_SC"])
def test_resgrad_ffdarcy_sc_component0_equivalent_to_recorded_formula(cls_name):
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(41)
    q = _arrays(rng, 2)
    sc = getattr(ShockCapturing, cls_name)(_Coefficients(2), ND, shockCapturingFactor=0.45, lag=True)
    _run(sc, q, 2)
    mine = resgrad(0.45, q["h"], q[("pdeResidual", 0)], q[("grad(u)", 0)])
    assert numpy.allclose(sc.numDiff[0], mine, rtol=1e-13, atol=0)
    assert not numpy.any(sc.numDiff[1])           # component 1 (the mixture potential's equation) is not touched


def test_resgrad_delaylag_sc_equivalent_to_recorded_formula():
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(42)
    q = _arrays(rng, 1)
    sc = ShockCapturing.ResGradDelayLag_SC(_Coefficients(1), ND, shockCapturingFactor=0.35, lag=True, nStepsToDelay=2)
    _run(sc, q, 1)
    assert numpy.allclose(sc.numDiff[0], resgrad(0.35, q["h"], q[("pdeResidual", 0)], q[("grad(u)", 0)]), rtol=1e-13, atol=0)


def test_eikonal_sc_equivalent_to_recorded_formula():
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(43)
    q = _arrays(rng, 1)
    sc = ShockCapturing.Eikonal_SC(_Coefficients(1), ND, shockCapturingFactor=0.6, lag=True)
    _run(sc, q, 1)
    assert numpy.allclose(sc.numDiff[0], eikonal(0.6, q["h"], q[("pdeResidual", 0)]), rtol=1e-13, atol=0)


def test_scalaradvection_sc_equivalent_to_recorded_formula():
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(44)
    q = _arrays(rng, 1)
    sc = ShockCapturing.ScalarAdvection_SC(_Coefficients(1), ND, shockCapturingFactor=0.7, lag=True)
    _run(sc, q, 1)
    mine = advection_a1(0.7, q["h"], q[("pdeResidual", 0)], q[("mt", 0)], q[("df", 0, 0)])
    assert numpy.allclose(sc.numDiff[0], mine, rtol=1e-13, atol=0)


def test_resgradjuanes_sc_equivalent_to_recorded_formula():
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(45)
    q = _arrays(rng, 1)
    sc = ShockCapturing.ResGradJuanes_SC(_Coefficients(1), ND, shockCapturingFactor=0.25, uSC=1.7, lag=True)
    _run(sc, q, 1)
    assert numpy.allclose(sc.numDiff[0], juanes(0.25, 1.7, q["h"], q[("pdeResidual", 0)]), rtol=1e-13, atol=0)


@pytest.mark.parametrize("cls_name", ["HamiltonJacobiJaffre_SC", "JaffreGradU_SC"])
def test_jaffre_sc_equivalent_to_recorded_formula_and_the_two_classes_are_duplicates(cls_name):
    """Both classes call the same kernel; the array they pass (``dH`` or ``grad u``) is only used for its shape."""
    from proteus import ShockCapturing
    rng = numpy.random.default_rng(46)
    q = _arrays(rng, 1)
    sc = getattr(ShockCapturing, cls_name)(_Coefficients(1), ND, shockCapturingFactor=0.5, lag=True, betaPower=0.3)
    _run(sc, q, 1)
    assert numpy.allclose(sc.numDiff[0], jaffre(0.5, 0.3, q["h"], q[("pdeResidual", 0)]), rtol=1e-13, atol=0)
