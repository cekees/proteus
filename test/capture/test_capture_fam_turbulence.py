"""C50 capture (tag fam): k-epsilon transport (kEpsilon, kEpsilon_k, kEpsilon_epsilon) for a frozen mean flow, and the
eddy-viscosity stress increments the RANS / Smagorinsky classes add to the momentum equations.

Specs: library/legacy/family_k_epsilon[_k|_epsilon][_2d], family_rans_eddy_stress, family_smagorinsky_eddy_viscosity.

The legacy k-epsilon routines hand-code the derivative of the eddy viscosity nu_t = c_mu k^2/(eps + delta) with respect
to eps as -c_mu k^2/(eps^2 + delta) and that of the dissipation c_2 eps^2/(k + delta) with respect to k as
-c_2 eps^2/(k^2 + delta); the exact derivatives have (eps + delta)^2 and (k + delta)^2 (delta = 1e-6). The relative
difference is 2 delta/eps (resp. 2 delta/k): below 1e-9 only for eps, k > 2e3. The derivative comparisons therefore use
states with k, eps in (1e4, 2e4); `test_k_epsilon_hand_coded_derivatives_are_approximate` measures the O(1) mismatch.
"""
import numpy
import pytest

from capture_harness import SHAPE, assert_equivalent, generated, legacy, state

from test_capture_fam_common import add_da, assert_da_equivalent, broadcast, keep_c, load, scope


def _flow(rng):
    U = rng.uniform(-1, 1, 3)
    grads = {name: float(v) for name, v in zip(("dux", "duy", "duz", "dvx", "dvy", "dvz", "dwx", "dwy", "dwz"),
                                               rng.uniform(-2, 2, 9))}
    return U, grads


def _attach_flow(tc, U, g):
    tc.q_velocity = broadcast(U)
    tc.q_gradu = broadcast([g["dux"], g["duy"], g["duz"]])
    tc.q_gradv = broadcast([g["dvx"], g["dvy"], g["dvz"]])
    tc.q_gradw = broadcast([g["dwx"], g["dwy"], g["dwz"]])


def _constants(rng):
    return dict(sigma_k=float(rng.uniform(0.7, 1.5)), sigma_e=float(rng.uniform(1.0, 1.6)),
                c_1=float(rng.uniform(0.05, 0.3)), c_2=float(rng.uniform(1.0, 2.5)),
                c_mu=float(rng.uniform(0.05, 0.12)), c_epsilon=0.07, nu=float(rng.uniform(1e-6, 1e-2)))


def _spec_constants(c):
    return dict(sigk=c["sigma_k"], sige=c["sigma_e"], c1=c["c_1"], c2=c["c_2"], cmu=c["c_mu"], ν=c["nu"])


def _spec_flow(U, g):
    out = dict(Ux=float(U[0]), Uy=float(U[1]), Uz=float(U[2]))
    out.update(g)
    return out


@pytest.mark.parametrize("seed", range(3))
def test_k_epsilon_equivalent(seed):
    from proteus.TransportCoefficients import kEpsilon
    rng = numpy.random.default_rng(seed)
    c = _constants(rng)
    U, g = _flow(rng)
    adr = load("family_k_epsilon", **_spec_constants(c), **_spec_flow(U, g))
    tc = keep_c(kEpsilon, add_da)(nd=3, flowModelID=None, **c)
    _attach_flow(tc, U, g)
    s = state(rng, 2, lo=1e4, hi=2e4)
    assert_equivalent(tc, adr, s, rtol=1e-9)
    assert_da_equivalent(tc, adr, s)


@pytest.mark.parametrize("seed", range(3))
def test_k_epsilon_k_equivalent(seed):
    from proteus.TransportCoefficients import kEpsilon_k
    rng = numpy.random.default_rng(seed)
    c = _constants(rng)
    U, g = _flow(rng)
    eps_frozen = float(rng.uniform(1e4, 2e4))
    adr = load("family_k_epsilon_k", sigk=c["sigma_k"], cmu=c["c_mu"], ν=c["nu"], εf=eps_frozen, **_spec_flow(U, g))
    tc = keep_c(kEpsilon_k, add_da)(nd=3, flowModelID=None, epsilonModelID=None, sigma_k=c["sigma_k"],
                                     c_mu=c["c_mu"], nu=c["nu"])
    _attach_flow(tc, U, g)
    tc.q_epsilon = numpy.full(SHAPE, eps_frozen)
    s = state(rng, 1, lo=1e4, hi=2e4)
    assert_equivalent(tc, adr, s, rtol=1e-9)
    assert_da_equivalent(tc, adr, s)


@pytest.mark.parametrize("seed", range(3))
def test_k_epsilon_epsilon_equivalent(seed):
    from proteus.TransportCoefficients import kEpsilon_epsilon
    rng = numpy.random.default_rng(seed)
    c = _constants(rng)
    U, g = _flow(rng)
    k_frozen = float(rng.uniform(1e4, 2e4))
    adr = load("family_k_epsilon_epsilon", sige=c["sigma_e"], c1=c["c_1"], c2=c["c_2"], cmu=c["c_mu"], ν=c["nu"],
               kf=k_frozen, **_spec_flow(U, g))
    tc = keep_c(kEpsilon_epsilon, add_da)(nd=3, flowModelID=None, kModelID=None, sigma_e=c["sigma_e"], c_1=c["c_1"],
                                          c_2=c["c_2"], c_mu=c["c_mu"], c_epsilon=0.07, nu=c["nu"])
    _attach_flow(tc, U, g)
    tc.q_k = numpy.full(SHAPE, k_frozen)
    s = state(rng, 1, lo=1e4, hi=2e4)
    assert_equivalent(tc, adr, s, rtol=1e-9)
    assert_da_equivalent(tc, adr, s)


def test_k_epsilon_hand_coded_derivatives_are_approximate():
    """Finding: at O(1) states the values agree to round-off but the legacy hand-coded dr(eps,k) and da(.,eps) differ from
    the exact derivatives by 2 delta/k and 2 delta/eps (delta = 1e-6 is the C routine's div_eps)."""
    from proteus.TransportCoefficients import kEpsilon
    rng = numpy.random.default_rng(7)
    c = _constants(rng)
    U, g = _flow(rng)
    adr = load("family_k_epsilon", **_spec_constants(c), **_spec_flow(U, g))
    tc = keep_c(kEpsilon, add_da)(nd=3, flowModelID=None, **c)
    _attach_flow(tc, U, g)
    s = state(rng, 2, lo=0.2, hi=0.9)
    assert_equivalent(tc, adr, s, skip=("dr",))            # every value and every other derivative
    old, (new, _) = legacy(tc, s), generated(adr, s)
    k, eps = s[("u", 0)], s[("u", 1)]
    delta = 1e-6
    # r_eps = -c1 k P4 + c2 eps^2/(k + delta): legacy d/dk uses k^2 + delta
    gap = (old[("dr", 1, 0)] - new[("dr", 1, 0)]) / new[("dr", 1, 0)]      # relative, ~ 2 delta/k
    exact_dk = -c["c_2"] * eps ** 2 / (k + delta) ** 2
    legacy_dk = -c["c_2"] * eps ** 2 / (k ** 2 + delta)
    assert numpy.allclose(old[("dr", 1, 0)] - new[("dr", 1, 0)], legacy_dk - exact_dk, rtol=1e-6, atol=1e-12)
    assert numpy.max(numpy.abs(old[("dr", 1, 0)] - new[("dr", 1, 0)])) > 1e-8
    assert numpy.max(numpy.abs(gap)) < 1e-3
    # the same for d nu_T/d eps in the diffusion tensors (legacy da keys (0,0,1) and (1,1,1))
    with pytest.raises(AssertionError):
        assert_da_equivalent(tc, adr, s, rtol=1e-9)


# ---- solves (2D companions: same formulas, unit-square mesh) ----

def _positive_fields():
    import sympy
    x, y = sympy.symbols("x y", real=True)
    return x, y, sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y)


def test_k_epsilon_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    x, y, b = _positive_fields()
    exact = {"k": 1 + b / 4, "ε": 2 - b / 4}
    errors = mms_solve("family_k_epsilon_2d", exact,
                       coefficients={"ν": 0.05, "Ux": 1.0, "Uy": 0.5, "dux": 0.3, "dvy": -0.2, "duy": 0.1, "dvx": 0.2},
                       dt=0.1, steps=2)
    assert_converges(errors)


def test_k_epsilon_k_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    x, y, b = _positive_fields()
    errors = mms_solve("family_k_epsilon_k_2d", {"k": 1 + b / 4},
                       coefficients={"ν": 0.05, "εf": 1.5, "Ux": 1.0, "Uy": 0.5, "dux": 0.3, "dvy": -0.2, "duy": 0.1,
                                     "dvx": 0.2}, dt=0.1, steps=2)
    assert_converges(errors)


def test_k_epsilon_epsilon_solves_a_manufactured_solution():
    from capture_solve import assert_converges, mms_solve
    x, y, b = _positive_fields()
    errors = mms_solve("family_k_epsilon_epsilon_2d", {"ε": 2 - b / 4},
                       coefficients={"ν": 0.05, "kf": 1.2, "Ux": 1.0, "Uy": 0.5, "dux": 0.3, "dvy": -0.2, "duy": 0.1,
                                     "dvx": 0.2}, dt=0.1, steps=2)
    assert_converges(errors)


# ---- eddy-viscosity stress increments and the Smagorinsky closure ----
#
# The RANS classes call these C routines on top of TwophaseNavierStokes_ST_LS_SO (not in this round's list). The shims
# below are one-purpose coefficient classes that make exactly the call the legacy class makes, on zeroed storage, so what
# they leave in the storage is the increment. They use the velocity components as legacy indices 0, 1, 2 (the class's
# are 1, 2, 3); the sparse layouts are the class's, shifted.

def _eddy_sd_info():
    import numpy
    ia = lambda v: numpy.array(v, dtype="i")  # noqa: E731
    return {(0, 0): (ia([0, 1, 2, 3]), ia([0, 1, 2])), (0, 1): (ia([0, 0, 1, 1]), ia([0])),
            (0, 2): (ia([0, 0, 0, 1]), ia([0])), (1, 0): (ia([0, 1, 1, 1]), ia([1])),
            (1, 1): (ia([0, 1, 2, 3]), ia([0, 1, 2])), (1, 2): (ia([0, 0, 0, 1]), ia([1])),
            (2, 0): (ia([0, 1, 1, 1]), ia([2])), (2, 1): (ia([0, 0, 1, 1]), ia([2])),
            (2, 2): (ia([0, 1, 2, 3]), ia([0, 1, 2]))}


def _eddy_shim(update):
    from proteus.TransportCoefficients import TC_base

    class Shim(TC_base):
        def __init__(self):
            diffusion = {i: {k: {k: "constant"} for k in range(3)} for i in range(3)}
            TC_base.__init__(self, 3, {}, {}, diffusion, {k: {k: "u"} for k in range(3)},
                             {i: {i: "constant"} for i in range(3)}, {}, ["u", "v", "w"],
                             sparseDiffusionTensors=_eddy_sd_info())

        def evaluate(self, t, c):
            update(c)
    return Shim()


@pytest.mark.parametrize("seed", range(3))
def test_rans_k_epsilon_eddy_stress_equivalent(seed):
    from proteus.ctransportCoefficients import ReynoldsAveragedNavierStokes_kEpsilon_3D_Update_sd as update
    rng = numpy.random.default_rng(seed)
    cmu, k0, e0 = float(rng.uniform(0.05, 0.12)), float(rng.uniform(0.01, 2.0)), float(rng.uniform(0.01, 2.0))
    gk = rng.uniform(-2, 2, 3)
    k = numpy.full(SHAPE, k0)
    eps = numpy.full(SHAPE, e0)
    grad_k = broadcast(gk)

    def run(c):
        # (nu, c_mu, k, grad_k, epsilon, a_uu, a_vv, a_ww, a_uv, a_uw, a_vu, a_vw, a_wu, a_wv, r_u, r_v, r_w): the class
        # passes a leading rho the 3D wrapper does not take, and never imports the 3D wrappers (see the findings test)
        update(0.0, cmu, k, grad_k, eps, c[("a", 0, 0)], c[("a", 1, 1)], c[("a", 2, 2)], c[("a", 0, 1)], c[("a", 0, 2)],
               c[("a", 1, 0)], c[("a", 1, 2)], c[("a", 2, 0)], c[("a", 2, 1)], c[("r", 0)], c[("r", 1)], c[("r", 2)])
    adr = load("family_rans_eddy_stress", cmu=cmu, kf=k0, εf=e0, gkx=float(gk[0]), gky=float(gk[1]), gkz=float(gk[2]))
    assert_equivalent(_eddy_shim(run), adr, state(rng, 3))


def test_rans_k_epsilon_class_cannot_run_in_3d():
    """Findings: (1) ReynoldsAveragedNavierStokes_kEpsilon.evaluate (nd=3) names ``..._3D_Update_sd`` and ``..._3D_Update``,
    which TransportCoefficients never imports (NameError); (2) the 3D wrappers take (nu, c_mu, ...), the call passes
    (rho, nu, c_mu, ...) (TypeError); (3) so does the 2D non-sd wrapper. Only the nd=2 sparse-diffusion path can run."""
    import proteus.TransportCoefficients as tcmod
    assert not hasattr(tcmod, "ReynoldsAveragedNavierStokes_kEpsilon_3D_Update_sd")
    assert not hasattr(tcmod, "ReynoldsAveragedNavierStokes_kEpsilon_3D_Update")
    from proteus import ctransportCoefficients as ctc
    with pytest.raises(TypeError):
        ctc.ReynoldsAveragedNavierStokes_kEpsilon_3D_Update_sd(1.0, 1.0, 1.0, *([numpy.zeros(3)] * 14))


@pytest.mark.parametrize("seed", range(3))
def test_algebraic_closure_eddy_stress_equivalent(seed):
    from proteus.ctransportCoefficients import eddyViscosity_3D_Update_sd as update
    rng = numpy.random.default_rng(seed)
    nut = rng.uniform(0.001, 0.5, SHAPE)

    def run(c):
        update(nut, c[("a", 0, 0)], c[("a", 1, 1)], c[("a", 2, 2)], c[("a", 0, 1)], c[("a", 0, 2)], c[("a", 1, 0)],
               c[("a", 1, 2)], c[("a", 2, 0)], c[("a", 2, 1)])
    # nuT is spatially varying in the legacy (q_nu_t); the spec's coefficient is a function of position, so use one
    # that is affine in x and read the legacy array off the same points
    a, b = [float(v) for v in rng.uniform(0.1, 0.5, 2)]
    adr = load("family_rans_eddy_stress", νT={"formula": "%r + %r x y" % (a, b)})
    s = state(rng, 3)
    nut[...] = a + b * s["x"][..., 0] * s["x"][..., 1]
    assert_equivalent(_eddy_shim(run), adr, s)


def _smagorinsky_shim(calc, nu_t_of):
    from proteus.TransportCoefficients import TC_base

    class Shim(TC_base):
        def __init__(self):
            TC_base.__init__(self, 1, {}, {}, {}, {}, {0: {0: "linear"}}, {}, ["nuT"])

        def evaluate(self, t, c):
            nu_t = nu_t_of(calc)
            c[("r", 0)][...] = c[("u", 0)] - nu_t
            c[("dr", 0, 0)][...] = 1.0
    return Shim()


@pytest.mark.parametrize("seed", range(3))
def test_smagorinsky_eddy_viscosity_equivalent(seed):
    from proteus.ctransportCoefficients import calculateEddyViscosity_Smagorinsky_3D as calc
    rng = numpy.random.default_rng(seed)
    Cs, h = float(rng.uniform(0.05, 0.3)), float(rng.uniform(0.01, 1.0))
    U, g = _flow(rng)
    gu = broadcast([g["dux"], g["duy"], g["duz"]])
    gv = broadcast([g["dvx"], g["dvy"], g["dvz"]])
    gw = broadcast([g["dwx"], g["dwy"], g["dwz"]])
    adr = load("family_smagorinsky_eddy_viscosity", Cs=Cs, h=h, **g)

    def nu_t_of(_calc):
        out = numpy.zeros(SHAPE)
        calc(Cs, numpy.full(SHAPE[0], h), gu, gv, gw, out)
        return out
    assert_equivalent(_smagorinsky_shim(calc, nu_t_of), adr, state(rng, 1))


@pytest.mark.parametrize("seed", range(3))
def test_smagorinsky_two_phase_eddy_viscosity_equivalent(seed):
    from proteus.ctransportCoefficients import calculateEddyViscosity_Smagorinsky2P_3D as calc
    rng = numpy.random.default_rng(seed)
    Cs0, Cs1, eps, h = [float(v) for v in (rng.uniform(0.05, 0.3), rng.uniform(0.05, 0.3), rng.uniform(0.02, 0.06),
                                           rng.uniform(0.01, 1.0))]
    U, g = _flow(rng)
    gu = broadcast([g["dux"], g["duy"], g["duz"]])
    gv = broadcast([g["dvx"], g["dvy"], g["dvz"]])
    gw = broadcast([g["dwx"], g["dwy"], g["dwz"]])
    s = state(rng, 1)
    s["x"][0, 0, 0], s["x"][0, 1, 0] = 0.06, 0.94
    phi = 0.3 * (s["x"][..., 0] - 0.5)                           # spans (-eps, eps) and beyond
    assert numpy.any(numpy.abs(phi) > eps) and numpy.any(numpy.abs(phi) < eps)
    adr = load("family_smagorinsky_2p_eddy_viscosity", Cs0=Cs0, Cs1=Cs1, εs=eps, h=h,
               φ={"formula": "0.3 (x − 0.5)"}, **g)

    def nu_t_of(_calc):
        out = numpy.zeros(SHAPE)
        for eN in range(SHAPE[0]):      # one element at a time: see test_smagorinsky_two_phase_indexes_phi_by_quadrature_point
            calc(Cs0, Cs1, eps, phi[eN:eN + 1], numpy.full(1, h), gu[eN:eN + 1], gv[eN:eN + 1], gw[eN:eN + 1],
                 out[eN:eN + 1])
        return out
    assert_equivalent(_smagorinsky_shim(calc, nu_t_of), adr, s)


def test_smagorinsky_two_phase_indexes_phi_by_quadrature_point():
    """Finding: calculateEddyViscosity_Smagorinsky2P_3D reads phi_ls[k] (k the quadrature index), not
    phi_ls[eN*nq + k]: every element uses the level set of element 0. (The 2D routine was not read for this.)"""
    from proteus.ctransportCoefficients import calculateEddyViscosity_Smagorinsky2P_3D as calc
    rng = numpy.random.default_rng(3)
    grads = [rng.uniform(-1, 1, SHAPE + (3,)) for _ in range(3)]
    eps = 0.05
    phi = rng.uniform(-1.5 * eps, 1.5 * eps, SHAPE)
    whole = numpy.zeros(SHAPE)
    calc(0.05, 0.3, eps, phi, numpy.ones(SHAPE[0]), grads[0], grads[1], grads[2], whole)
    same_phi = numpy.zeros(SHAPE)
    calc(0.05, 0.3, eps, numpy.tile(phi[0], (SHAPE[0], 1)), numpy.ones(SHAPE[0]), grads[0], grads[1], grads[2], same_phi)
    assert numpy.allclose(whole, same_phi)
    per_element = numpy.zeros(SHAPE)
    for eN in range(SHAPE[0]):
        calc(0.05, 0.3, eps, phi[eN:eN + 1], numpy.ones(1), grads[0][eN:eN + 1], grads[1][eN:eN + 1],
             grads[2][eN:eN + 1], per_element[eN:eN + 1])
    assert not numpy.allclose(whole, per_element)


def test_algebraic_closure_class_attributes_are_not_defined():
    """Finding: TwophaseReynoldsAveragedNavierStokes_AlgebraicClosure.preStep calls self.calculateEddyViscosity_Smagorinsky_*
    and VolumeAveragedTwophaseNavierStokes.evaluate calls self.eddyViscosity_*_Update*, but those are module-level
    imports, not class attributes (AttributeError); the closures with a turbulenceClosureFlag cannot run through
    preStep. The module-level call in TwophaseReynoldsAveragedNavierStokes_AlgebraicClosure.evaluate is fine. And the 3D
    non-sparse branch of both calls eddyViscosity_2D_Update with nine arguments."""
    from proteus.TransportCoefficients import (TwophaseReynoldsAveragedNavierStokes_AlgebraicClosure as A,
                                               VolumeAveragedTwophaseNavierStokes as V)
    for name in ("calculateEddyViscosity_Smagorinsky_2D", "calculateEddyViscosity_Smagorinsky_3D",
                 "calculateEddyViscosity_Smagorinsky2P_2D", "calculateEddyViscosity_Smagorinsky2P_3D"):
        assert not hasattr(A, name)
    for name in ("eddyViscosity_2D_Update_sd", "eddyViscosity_3D_Update_sd"):
        assert not hasattr(V, name)
