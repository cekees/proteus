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

@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("branch", ["unsaturated", "both"])
def test_subsurface_richards_mvg_equivalent(seed, branch):
    """SubsurfaceTransportCoefficients.ConservativeHeadRichardsMualemVanGenuchten (sd_het routine), two materials."""
    from proteus.SubsurfaceTransportCoefficients import ConservativeHeadRichardsMualemVanGenuchten
    rng = numpy.random.default_rng(seed)
    nmat = 2
    Ps = [vg_params(rng) for _ in range(nmat)]
    P0 = Ps[0]
    tc = ConservativeHeadRichardsMualemVanGenuchten(
        3, numpy.array([P["Ks"] for P in Ps]), numpy.array([P["n"] for P in Ps]), numpy.array([P["alpha"] for P in Ps]),
        numpy.array([P["thetaR"] for P in Ps]), numpy.array([P["thetaSR"] for P in Ps]),
        P0["g"], P0["rho"], P0["beta"])
    tc.q_shape = SHAPE
    tc.q[("vol_frac", 0)] = numpy.zeros(SHAPE)
    lo, hi = (LOW, HIGH) if branch == "unsaturated" else BOTH
    for mat, P in enumerate(Ps):
        # the class takes one gravity and density for all materials
        P = dict(P, g=P0["g"], rho=P0["rho"], beta=P0["beta"])
        tc.materialTypes_q = numpy.full(SHAPE[0], mat, dtype="i")
        assert_equivalent_da(Legacy(tc), vg_spec(P), state(rng, 1, lo=lo, hi=hi))


@pytest.mark.parametrize("seed", range(3))
def test_subsurface_richards_mvg_equivalent_below_one_to_two(seed):
    """For 1 < n < 2 the unsaturated branch still agrees (the saturated branch's spec derivative needs n > 2)."""
    from proteus.SubsurfaceTransportCoefficients import ConservativeHeadRichardsMualemVanGenuchten
    rng = numpy.random.default_rng(100 + seed)
    P = vg_params(rng)
    P["n"] = float(rng.uniform(1.3, 1.9))
    tc = ConservativeHeadRichardsMualemVanGenuchten(
        3, numpy.array([P["Ks"]]), numpy.array([P["n"]]), numpy.array([P["alpha"]]), numpy.array([P["thetaR"]]),
        numpy.array([P["thetaSR"]]), P["g"], P["rho"], P["beta"])
    tc.q_shape = SHAPE
    tc.q[("vol_frac", 0)] = numpy.zeros(SHAPE)
    tc.materialTypes_q = numpy.zeros(SHAPE[0], dtype="i")
    assert_equivalent_da(Legacy(tc), vg_spec(P), state(rng, 1, lo=LOW, hi=HIGH))


def test_subsurface_richards_mvg_saturated_branch_and_caps():
    """What the legacy routine does that the spec leaves out: psi >= 0 is exactly saturated, the exponent is capped at 1000."""
    from proteus.SubsurfaceTransportCoefficients import ConservativeHeadRichardsMualemVanGenuchten
    rng = numpy.random.default_rng(7)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsMualemVanGenuchten(
        3, numpy.array([P["Ks"]]), numpy.array([P["n"]]), numpy.array([P["alpha"]]), numpy.array([P["thetaR"]]),
        numpy.array([P["thetaSR"]]), P["g"], P["rho"], P["beta"])
    tc.q_shape = SHAPE
    tc.q[("vol_frac", 0)] = numpy.zeros(SHAPE)
    tc.materialTypes_q = numpy.zeros(SHAPE[0], dtype="i")
    s = state(rng, 1, lo=0.1, hi=2.0)                       # saturated
    lw = Legacy(tc)
    old = legacy(lw, s)
    thetaS = P["thetaR"] + P["thetaSR"]
    rhom = P["rho"] * numpy.exp(P["beta"] * s[("u", 0)])
    assert numpy.allclose(old[("m", 0)], rhom * thetaS, rtol=1e-12)
    assert numpy.allclose(old[("dm", 0, 0)], P["beta"] * rhom * thetaS, rtol=1e-12)
    for i in range(ND):
        assert numpy.allclose(old[("f", 0)][..., i], P["rho"] ** 2 * P["Ks"] * P["g"][i], rtol=1e-12)
        assert numpy.allclose(old[("a", 0, 0)][..., i, i], P["rho"] * P["Ks"], rtol=1e-12)
    assert not numpy.any(old[("df", 0, 0)]) and not numpy.any(legacy_da(lw)[(0, 0, 0)])
    # the exponent cap: beta u = 5000 is held at 1000 in the exp. Finding: exp(1000) overflows a double (the limit is exp(709)),
    # so the cap does not prevent the overflow: the mass is inf (the spec, like the other classes, has no cap)
    s2 = {"x": s["x"], "t": s["t"], ("u", 0): numpy.full(SHAPE, 10.0), ("grad(u)", 0): s[("grad(u)", 0)]}
    tc2 = ConservativeHeadRichardsMualemVanGenuchten(
        3, numpy.array([P["Ks"]]), numpy.array([P["n"]]), numpy.array([P["alpha"]]), numpy.array([P["thetaR"]]),
        numpy.array([P["thetaSR"]]), P["g"], P["rho"], 500.0)
    tc2.q_shape = SHAPE
    tc2.q[("vol_frac", 0)] = numpy.zeros(SHAPE)
    tc2.materialTypes_q = numpy.zeros(SHAPE[0], dtype="i")
    with numpy.errstate(all="ignore"):
        capped = legacy(Legacy(tc2), s2)[("m", 0)]
    assert numpy.all(numpy.isinf(capped))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("branch", ["unsaturated", "both"])
def test_richards_mvg_l2proj_equivalent(seed, branch):
    """ConservativeHeadRichardsL2projMualemVanGenuchten: equal to the spec when the head is the same at the points of an element."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsL2projMualemVanGenuchten
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    m = 1.0 - 1.0 / P["n"]       # the routine's derivative uses -m n = 1 - n, so m must be 1 - 1/n
    tc = ConservativeHeadRichardsL2projMualemVanGenuchten(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"],
                                                          P["thetaR"], P["alpha"], P["n"], m)
    lo, hi = (LOW, HIGH) if branch == "unsaturated" else BOTH
    s = per_element(rng, state(rng, 1, lo=lo, hi=hi))
    assert_equivalent_da(Legacy(tc, dV_extra(rng)), vg_spec(P, beta=False), s)


def test_richards_mvg_l2proj_projects_onto_the_element_mean():
    """The part of the L2proj classes the spec does not capture: mass, f and a at every point of an element are the dV-weighted
    mean of the point values (a numerical projection); dm, df and da stay pointwise."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsL2projMualemVanGenuchten
    rng = numpy.random.default_rng(11)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsL2projMualemVanGenuchten(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"],
                                                          P["thetaR"], P["alpha"], P["n"], 1.0 - 1.0 / P["n"])
    s = state(rng, 1, lo=LOW, hi=HIGH)
    extra = dV_extra(rng)
    lw = Legacy(tc, extra)
    old = legacy(lw, s)
    new, _ = generated(vg_spec(P, beta=False), s)
    w = extra[("dV_u", 0)]
    wn = w / w.sum(axis=1, keepdims=True)
    mean_m = (new[("m", 0)] * wn).sum(axis=1, keepdims=True) + P["rho"] * P["thetaR"]   # + the constant ymf drops
    assert numpy.allclose(old[("m", 0)], numpy.broadcast_to(mean_m, SHAPE), rtol=1e-11)
    assert not numpy.allclose(old[("m", 0)], new[("m", 0)], rtol=1e-6)
    mean_f = (new[("f", 0)] * wn[..., None]).sum(axis=1, keepdims=True)
    assert numpy.allclose(old[("f", 0)], numpy.broadcast_to(mean_f, SHAPE + (ND,)), rtol=1e-11)
    for i in range(ND):
        mean_a = (new[("a", 0, 0)][..., i, i] * wn).sum(axis=1, keepdims=True)
        assert numpy.allclose(old[("a", 0, 0)][..., i, i], numpy.broadcast_to(mean_a, SHAPE), rtol=1e-11)
    for key in (("dm", 0, 0), ("df", 0, 0)):
        assert numpy.allclose(old[key], new[key], rtol=1e-11, atol=1e-12), key
    assert numpy.allclose(legacy_da(lw)[(0, 0, 0)], generated_da(vg_spec(P, beta=False), s)[(0, 0, 0)], rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("seed", range(2))
def test_richards_mvg_l2proj_blockhet_equivalent(seed):
    """ConservativeHeadRichardsL2projMualemVanGenuchtenBlockHet with a per-point parameter function (constants here)."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsL2projMualemVanGenuchtenBlockHet
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsL2projMualemVanGenuchtenBlockHet(None, P["g"], P["rho"], constant_params_func(P))
    s = per_element(rng, state(rng, 1, lo=BOTH[0], hi=BOTH[1]))
    tc.initializeElementQuadrature(0.0, {("u", 0): s[("u", 0)], "x": s["x"]})
    assert_equivalent_da(Legacy(tc, dV_extra(rng)), vg_spec(P, beta=False), s)


@pytest.mark.parametrize("seed", range(2))
def test_richards_mvg_blockhet_equivalent(seed):
    """ConservativeHeadRichardsMualemVanGenuchtenBlockHet (per-point parameters set by a function; constants here)."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenBlockHet
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsMualemVanGenuchtenBlockHet(None, P["g"], P["rho"], constant_params_func(P))
    s = state(rng, 1, lo=BOTH[0], hi=BOTH[1])
    tc.initializeElementQuadrature(0.0, {("u", 0): s[("u", 0)], "x": s["x"]})
    assert_equivalent_da(Legacy(tc), vg_spec(P, beta=False), s, points=SHAPE[0])


@pytest.mark.parametrize("seed", range(2))
def test_richards_mvg_het_equivalent(seed):
    """ConservativeHeadRichardsMualemVanGenuchtenHet: only Ks is set by the class (10 Ks inside 0 <= x <= 0.35); the other
    parameter arrays are set here, as the class leaves them zero (see the next test)."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenHet
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsMualemVanGenuchtenHet(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"],
                                                       P["thetaR"], P["alpha"], P["n"], 1.0 - 1.0 / P["n"])
    s = state(rng, 1, lo=BOTH[0], hi=BOTH[1])
    tc.initializeElementQuadrature(0.0, {("u", 0): s[("u", 0)], "x": s["x"]})
    inside = (s["x"][..., 0] >= 0.0) & (s["x"][..., 0] <= 0.35)
    assert numpy.allclose(tc.Ks_q, numpy.where(inside, 10.0 * P["Ks"], P["Ks"]))
    tc.Ks_q[...] = P["Ks"]                      # the heterogeneity is the caller's data: one scalar Ks for the spec
    tc.vgm_alpha_q[...] = P["alpha"]
    tc.vgm_n_q[...] = P["n"]
    tc.thetaR_q[...] = P["thetaR"]
    tc.thetaSR_q[...] = P["thetaSR"]
    assert_equivalent_da(Legacy(tc), vg_spec(P, beta=False), s, points=SHAPE[0])


def test_richards_mvg_het_evaluates_only_nsimplex_points():
    """Finding: the wrapper of conservativeHeadRichardsMualemVanGenuchtenHetEvaluate (used by the Het and BlockHet classes) passes
    u.size // u.shape[-1], the number of elements, as the number of points, so only the first nElements of the nElements x nq
    quadrature points are evaluated and the rest of the arrays stay as allocated (zeros). The V2, JLeverett and Brezis wrappers
    count correctly."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenBlockHet
    rng = numpy.random.default_rng(3)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsMualemVanGenuchtenBlockHet(None, P["g"], P["rho"], constant_params_func(P))
    s = state(rng, 1, lo=LOW, hi=HIGH)
    tc.initializeElementQuadrature(0.0, {("u", 0): s[("u", 0)], "x": s["x"]})
    old = legacy(Legacy(tc), s)
    flat = old[("a", 0, 0)].reshape(SHAPE[0] * SHAPE[1], -1)
    assert numpy.all(flat[:SHAPE[0]][:, 0] > 0.0)
    assert not numpy.any(flat[SHAPE[0]:])
    assert not numpy.any(old[("m", 0)].reshape(-1)[SHAPE[0]:])


def test_richards_mvg_het_leaves_its_parameters_unset():
    """Finding: the class sets only Ks_q; alpha, n, thetaR and thetaSR stay zero after initializeElementQuadrature, so evaluate
    divides by n = 0 (m = 1 - 1/0) and the coefficients are not finite as shipped."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenHet
    rng = numpy.random.default_rng(1)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsMualemVanGenuchtenHet(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"],
                                                       P["thetaR"], P["alpha"], P["n"], 1.0 - 1.0 / P["n"])
    s = state(rng, 1, lo=LOW, hi=HIGH)
    tc.initializeElementQuadrature(0.0, {("u", 0): s[("u", 0)], "x": s["x"]})
    for name in ("vgm_alpha_q", "vgm_n_q", "thetaR_q", "thetaSR_q"):
        assert not getattr(tc, name).any(), name
    with numpy.errstate(all="ignore"):
        old = legacy(Legacy(tc), s)
    assert not numpy.all(numpy.isfinite(old[("a", 0, 0)])) or not numpy.all(numpy.isfinite(old[("df", 0, 0)]))


@pytest.mark.parametrize("seed", range(3))
def test_richards_mvg_blockhetv2_equivalent(seed):
    """ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2: per-material block arrays (two materials), one spec per material."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2
    rng = numpy.random.default_rng(seed)
    Ps = [vg_params(rng) for _ in range(2)]
    P0 = Ps[0]
    tc = ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2(
        numpy.array([P["Ks"] for P in Ps]), numpy.array([P["n"] for P in Ps]), numpy.array([P["alpha"] for P in Ps]),
        numpy.array([P["thetaR"] for P in Ps]), numpy.array([P["thetaSR"] for P in Ps]), P0["g"], P0["rho"], P0["beta"])
    s = state(rng, 1, lo=BOTH[0], hi=BOTH[1])
    for mat, P in enumerate(Ps):
        P = dict(P, g=P0["g"], rho=P0["rho"], beta=P0["beta"])
        tc.elementMaterialTypes = numpy.full(SHAPE[0], mat, dtype="i")
        tc.initializeElementQuadrature(0.0, {("u", 0): numpy.zeros(SHAPE)})
        assert_equivalent_da(Legacy(tc), vg_spec(P), s)


@pytest.mark.parametrize("seed", range(3))
def test_richards_mvg_blockhetv2_withupwind_flag0_equivalent(seed):
    """ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2withUpwind with upwindFlag = 0 is the V2 routine (point values)."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2withUpwind
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    tc = ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2withUpwind(
        3, numpy.array([P["Ks"]]), numpy.array([P["n"]]), numpy.array([P["alpha"]]), numpy.array([P["thetaR"]]),
        numpy.array([P["thetaSR"]]), P["g"], P["rho"], P["beta"], upwindFlag=0)
    tc.q_shape = SHAPE
    tc.materialTypes_q = numpy.zeros(SHAPE[0], dtype="i")
    assert_equivalent_da(Legacy(tc), vg_spec(P), state(rng, 1, lo=BOTH[0], hi=BOTH[1]))


class _Mesh:
    """Three elements, every face exterior: each element is its own upwind neighbour."""

    def __init__(self, nd):
        self.elementBoundaryElementsArray = numpy.array([[e // (nd + 1), -1] for e in range(3 * (nd + 1))], dtype="i")
        self.elementBoundariesArray = numpy.arange(3 * (nd + 1), dtype="i").reshape(3, nd + 1)


@pytest.mark.parametrize("flag", [1, 2])
def test_richards_mvg_withupwind_averages_kr_over_the_element(flag):
    """What upwindFlag >= 1 does (not captured: a numerical treatment): kr at every point of an element becomes the dV-weighted
    mean over the upwind element (here the element itself, all faces exterior); Ks is the harmonic mean with the neighbour
    (itself here). df and da stay pointwise for flag 1."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2withUpwind
    nd = 2
    shape = (3, nd + 1)
    rng = numpy.random.default_rng(5)
    P = vg_params(rng)
    P["g"] = P["g"][:nd]
    tc = ConservativeHeadRichardsMualemVanGenuchtenBlockHetV2withUpwind(
        nd, numpy.array([P["Ks"]]), numpy.array([P["n"]]), numpy.array([P["alpha"]]), numpy.array([P["thetaR"]]),
        numpy.array([P["thetaSR"]]), P["g"], P["rho"], P["beta"], upwindFlag=flag)
    mesh = _Mesh(nd)
    tc.mesh = mesh
    tc.q_shape = shape
    tc.materialTypes_q = numpy.zeros(3, dtype="i")
    tc.q_avg = {("f", 0): numpy.zeros((3, nd)), ("df", 0, 0): numpy.zeros((3, nd)),
                ("a", 0, 0): numpy.zeros((3, nd, nd)), ("da", 0, 0, 0): numpy.zeros((3, nd, nd))}
    tc.quadraturePointToElementBoundary["q"] = mesh.elementBoundariesArray.astype("i")
    tc.ebq_global_n = numpy.zeros((3 * (nd + 1), nd + 1, nd))
    tc.ebq_global_n[..., 0] = 1.0
    u = rng.uniform(LOW, HIGH, shape)
    dV = rng.uniform(0.5, 1.5, shape)
    c = {("u", 0): u, ("grad(u)", 0): rng.uniform(-1, 1, shape + (nd,)), ("dV_u", 0): dV,
         ("m", 0): numpy.zeros(shape), ("dm", 0, 0): numpy.zeros(shape), ("f", 0): numpy.zeros(shape + (nd,)),
         ("df", 0, 0): numpy.zeros(shape + (nd,)), ("a", 0, 0): numpy.zeros(shape + (nd, nd)),
         ("da", 0, 0, 0): numpy.zeros(shape + (nd, nd))}
    tc.evaluate(0.0, c)
    # point values of kr from the head (unsaturated), then the dV-weighted element mean
    pc = P["alpha"] * (-u)
    n, m = P["n"], 1.0 - 1.0 / P["n"]
    sb = (1.0 + pc ** n) ** (-m)
    kr = numpy.sqrt(sb) * (1.0 - pc ** (n - 1.0) * sb) ** 2
    kr_avg = (kr * dV).sum(axis=1, keepdims=True) / dV.sum(axis=1, keepdims=True)
    assert not numpy.allclose(kr, kr_avg, rtol=1e-3)
    for i in range(nd):
        assert numpy.allclose(c[("f", 0)][..., i], P["rho"] ** 2 * kr_avg * P["Ks"] * P["g"][i], rtol=1e-10)
        assert numpy.allclose(c[("a", 0, 0)][..., i, i], P["rho"] * kr_avg * P["Ks"], rtol=1e-10)


# ------------------------------------------------------------------------------------------------------------------
# total head: the same PDE, the elevation in the potential
# ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("branch", ["unsaturated", "both"])
def test_richards_mvg_total_head_equivalent(seed, branch):
    """ConservativeTotalHeadRichardsMualemVanGenuchten stores the diffusive flux with the nonlinear potential
    phi = psi - rho g.x and no advection; the spec (head form, beta = 0) puts the gravity term in f. The test compares what is the
    same PDE: m, dm, a, da, phi = u - rho g.x, and the total flux f - a grad(phi) with grad(phi) = grad(u) - rho g, and its
    derivative in u."""
    from proteus.TransportCoefficients import ConservativeTotalHeadRichardsMualemVanGenuchten
    from capture_harness import allocate
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    tc = ConservativeTotalHeadRichardsMualemVanGenuchten(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"],
                                                         P["thetaR"], P["alpha"], P["n"], 1.0 - 1.0 / P["n"])
    lo, hi = (LOW, HIGH) if branch == "unsaturated" else BOTH
    s = state(rng, 1, lo=lo, hi=hi)
    lw = Legacy(tc)
    old = legacy(lw, s)
    adr = vg_spec(P, beta=False)
    new, _ = generated(adr, s)
    da_old, da_new = legacy_da(lw)[(0, 0, 0)], generated_da(adr, s)[(0, 0, 0)]
    elev = (s["x"] * P["g"]).sum(axis=-1)
    assert numpy.allclose(old[("phi", 0)], s[("u", 0)] - P["rho"] * elev, rtol=1e-12, atol=1e-12)
    assert numpy.allclose(old[("dphi", 0, 0)], 1.0)
    for key in (("dm", 0, 0), ("a", 0, 0)):
        assert numpy.allclose(old[key], new[key], rtol=1e-11, atol=1e-12), key
    assert numpy.allclose(da_old, da_new, rtol=1e-11, atol=1e-12)
    offset = old[("m", 0)] - new[("m", 0)]           # ymf drops the constant rho thetaR of the mass (beta = 0)
    assert numpy.allclose(offset, P["rho"] * P["thetaR"], rtol=1e-11)
    assert not numpy.any(old[("f", 0)]) and not numpy.any(old[("df", 0, 0)])
    gu = s[("grad(u)", 0)]
    gphi = gu - P["rho"] * P["g"]

    def matvec(a, v):
        return numpy.einsum("...ij,...j->...i", a, v)

    flux_old = old[("f", 0)] - matvec(old[("a", 0, 0)], gphi)
    flux_new = new[("f", 0)] - matvec(new[("a", 0, 0)], gu)
    assert numpy.allclose(flux_old, flux_new, rtol=1e-11, atol=1e-11)
    dflux_old = old[("df", 0, 0)] - matvec(da_old, gphi)
    dflux_new = new[("df", 0, 0)] - matvec(da_new, gu)
    assert numpy.allclose(dflux_old, dflux_new, rtol=1e-11, atol=1e-11)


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


@pytest.mark.parametrize("seed", range(4))
def test_richards_bcb_equivalent(seed):
    """ConservativeHeadRichardsBrooksCoreyBurdine (with compressibility beta); heads on both sides of the entry head."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsBrooksCoreyBurdine
    rng = numpy.random.default_rng(seed)
    P = bcb_params(rng)
    tc = ConservativeHeadRichardsBrooksCoreyBurdine(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"], P["thetaR"],
                                                    P["lam"], P["pd"], P["beta"])
    s = state(rng, 1, lo=-3.0, hi=0.5)
    assert (s[("u", 0)] > -P["pd"]).any() and (s[("u", 0)] < -P["pd"]).any()
    assert_equivalent_da(Legacy(tc), bcb_spec(P), s)


@pytest.mark.parametrize("seed", range(3))
def test_richards_bcb_het_equivalent(seed):
    """ConservativeHeadRichardsBrooksCoreyBurdineHet: per-point lambda, pd, Ks, thetaR, thetaS from a function; no beta."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsBrooksCoreyBurdineHet
    rng = numpy.random.default_rng(seed)
    P = bcb_params(rng)

    def setParams(x, lam, pd, Ks, thetaR, thetaS):
        lam[...] = P["lam"]
        pd[...] = P["pd"]
        Ks[...] = P["Ks"]
        thetaR[...] = P["thetaR"]
        thetaS[...] = P["thetaR"] + P["thetaSR"]

    tc = ConservativeHeadRichardsBrooksCoreyBurdineHet(None, P["g"], P["rho"], setParams)
    s = state(rng, 1, lo=-3.0, hi=0.5)
    tc.initializeElementQuadrature(0.0, {("u", 0): s[("u", 0)], "x": s["x"]})
    assert_equivalent_da(Legacy(tc), bcb_spec(P, beta=False), s)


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


@pytest.mark.parametrize("seed", range(4))
def test_richards_jleverett_equivalent(seed):
    """ConservativeHeadRichardsJLeverett: heads in all three legacy branches (saturated, partly saturated, dry)."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsJLeverett
    rng = numpy.random.default_rng(seed)
    P = jl_params(rng)
    kr0 = float(rng.uniform(0.3, 2.0))
    tc = ConservativeHeadRichardsJLeverett(numpy.array([P["phi"]]), numpy.array([P["psiD"]]), numpy.array([P["ns"]]),
                                           numpy.array([P["nk"]]), numpy.array([P["Swirr"]]), numpy.array([P["Snwr"]]),
                                           numpy.array([kr0]), P["g"], P["rho"], P["beta"])
    tc.elementMaterialTypes = numpy.zeros(SHAPE[0], dtype="i")
    tc.initializeElementQuadrature(0.0, {("u", 0): numpy.zeros(SHAPE)})
    s = state(rng, 1, lo=-3.0 * P["psiD"], hi=0.6)
    u = s[("u", 0)]
    u[0, :3] = [0.3, -0.5 * P["psiD"], -2.0 * P["psiD"]]      # one point in each legacy branch
    assert (u > 0).any() and (u < -P["psiD"]).any() and ((u < 0) & (u > -P["psiD"])).any()
    adr = load_spec("richards_jleverett", ρ=P["rho"], β=P["beta"], gx=float(P["g"][0]), gy=float(P["g"][1]),
                    gz=float(P["g"][2]), φ=P["phi"], ψD=P["psiD"], ns=P["ns"], nk=P["nk"], Swirr=P["Swirr"],
                    Snwr=P["Snwr"], kr0=kr0)
    assert_equivalent_da(Legacy(tc), adr, s)


@pytest.mark.parametrize("seed", range(4))
def test_richards_jleverett_ani_equivalent(seed):
    """ConservativeHeadRichardsJLeverettAni: diagonal anisotropic conductivity; heads on both sides of the entry head."""
    from proteus.TransportCoefficients import ConservativeHeadRichardsJLeverettAni
    rng = numpy.random.default_rng(seed)
    P = jl_params(rng)
    kr0 = rng.uniform(0.3, 2.0, 3)
    tc = ConservativeHeadRichardsJLeverettAni(numpy.array([P["phi"]]), numpy.array([P["psiD"]]), numpy.array([P["ns"]]),
                                              numpy.array([P["nk"]]), numpy.array([P["Swirr"]]),
                                              numpy.array([P["Snwr"]]), numpy.array([kr0[0]]), numpy.array([kr0[1]]),
                                              numpy.array([kr0[2]]), P["g"], P["rho"], P["beta"])
    tc.elementMaterialTypes = numpy.zeros(SHAPE[0], dtype="i")
    tc.initializeElementQuadrature(0.0, {("u", 0): numpy.zeros(SHAPE)})
    s = state(rng, 1, lo=-3.0 * P["psiD"], hi=0.6)
    u = s[("u", 0)]
    u[0, :2] = [-0.5 * P["psiD"], -2.0 * P["psiD"]]
    assert (u > -P["psiD"]).any() and (u < -P["psiD"]).any()
    adr = load_spec("richards_jleverett_ani", ρ=P["rho"], β=P["beta"], gx=float(P["g"][0]), gy=float(P["g"][1]),
                    gz=float(P["g"][2]), φ=P["phi"], ψD=P["psiD"], ns=P["ns"], nk=P["nk"], Swirr=P["Swirr"],
                    Snwr=P["Snwr"], kr0x=float(kr0[0]), kr0y=float(kr0[1]), kr0z=float(kr0[2]))
    assert_equivalent_da(Legacy(tc), adr, s)


# ------------------------------------------------------------------------------------------------------------------
# seepage face
# ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_seepage_brezis_equivalent(seed):
    """SeepageBrezis: smoothed Heaviside of width eps = epsFact * element diameter; heads inside and outside the layer."""
    from proteus.TransportCoefficients import SeepageBrezis
    rng = numpy.random.default_rng(seed)
    P = vg_params(rng)
    epsFact = float(rng.uniform(1.0, 2.0))
    h = float(rng.uniform(0.05, 0.3))
    eps = epsFact * h
    tc = SeepageBrezis(numpy.array([P["Ks"]]), numpy.array([P["n"]]), numpy.array([P["alpha"]]),
                       numpy.array([P["thetaR"]]), numpy.array([P["thetaSR"]]), P["g"], P["rho"], P["beta"], epsFact)
    tc.elementDiameters = numpy.full(SHAPE[0], h)
    tc.materialTypes_q = numpy.zeros(SHAPE[0], dtype="i")
    tc.q_shape = SHAPE
    s = state(rng, 1, lo=-3.0 * eps, hi=1.0 * eps)
    u = s[("u", 0)]
    u[0, :3] = [-0.5 * eps, -2.0 * eps, 0.5 * eps]            # inside the layer, below it, above it
    assert (u > -eps).any() and (u < -eps).any()
    adr = load_spec("richards_seepage_brezis", gx=float(P["g"][0]), gy=float(P["g"][1]), gz=float(P["g"][2]),
                    Ks=P["Ks"], θS=P["thetaR"] + P["thetaSR"], ε=eps)
    assert_equivalent_da(Legacy(tc), adr, s)


# ------------------------------------------------------------------------------------------------------------------
# a class that cannot run
# ------------------------------------------------------------------------------------------------------------------

def test_conservative_head_2p_mvg_cannot_be_evaluated():
    """Finding: ConservativeHead2PMualemVanGenuchten calls conservativeHeadRichardsMualemVanGenuchtenHomEvaluate with the argument
    list the routine had before it gained beta, x, phi and dphi: every evaluate raises TypeError, so the class cannot have run
    since that change."""
    from proteus.TransportCoefficients import ConservativeHead2PMualemVanGenuchten
    from capture_harness import allocate
    rng = numpy.random.default_rng(0)
    P = vg_params(rng)
    tc = ConservativeHead2PMualemVanGenuchten(P["Ks"], P["g"], P["rho"], P["thetaR"] + P["thetaSR"], P["thetaR"],
                                              P["alpha"], P["n"], 1.0 - 1.0 / P["n"])
    s = state(rng, 2, lo=LOW, hi=HIGH)
    with pytest.raises(TypeError):
        Legacy(tc).evaluate(s["t"], allocate(tc, s))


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
