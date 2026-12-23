"""C50 capture (sgesc): the scalar tau of the legacy SubgridError classes against ymf's SUPG tau words.

ymf's ``stabilization: {method: SUPG, tau: metric | element_size}`` (``ymf/symbolic/ufl.py`` ``_stabilize``; the formulas are
the ones ``proteus.ADRProblem.stabilization_record`` records) is, with ``v = f' - a' grad(phi)``, ``nu = max_i a_ii phi'``,
``r0 = r'``, ``A0 = m_t'`` and ``G = J^-T J^-1``::

    metric:        tau = 1/sqrt(v.G v + CI nu^2 G:G + 4 r0^2 + 4 A0^2 + 1e-8),   CI = 36^2
    element_size:  tau = 1/(2 |v|/h + 4 nu/h^2 + |r0| + |A0| + 1e-8)

Each class runs through its own ``initializeElementQuadrature`` / ``calculateSubgridError`` on random arrays; its ``tau``,
``subgridError = -tau R`` and ``dsubgridError = -tau dR`` are compared with the word's tau on the same inputs. The ymf
formula is evaluated from the transcription below, which is first checked against the text of ymf's own source (so a
ymf that changes the word fails here) and, for the metric word, against the formula text of the C51 weak-form record.
Legacy imports are inside the equivalence tests (the legacy code is deleted later and these tests go with it).
"""
import os

import numpy
import pytest

ND = 3
NE, NQ = 3, 4


# ---------------------------------------------------------------------------------------------------- ymf's words

YMF_METRIC_LINE = "tau = 1.0 / ufl.sqrt(vGv + CONSTANTS[\"CI\"] * nu ** 2 * GdG + 4.0 * r0 ** 2 + 4.0 * a0 ** 2 + 1e-8)"
YMF_ELEMENT_SIZE_LINE = "tau = 1.0 / (2.0 * nrm / h + 4.0 * nu / h ** 2 + abs(r0) + abs(a0) + 1e-8)"


def _ymf_source():
    import importlib.util
    spec = importlib.util.find_spec("ymf")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("ymf is not importable")
    path = os.path.join(list(spec.submodule_search_locations)[0], "symbolic", "ufl.py")
    if not os.path.exists(path):
        pytest.skip("this ymf has no symbolic/ufl.py")
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def ymf_supg_tau(kind, v, G, h, nu, r0, A0, CI=36.0 * 36.0):
    """The SUPG tau of ymf's word ``kind`` (``metric`` or ``element_size``), vectorized over the leading axes."""
    if kind == "metric":
        vGv = numpy.einsum("...i,...ij,...j->...", v, G, v)
        GdG = numpy.einsum("...ij,...ij->...", G, G)
        return 1.0 / numpy.sqrt(vGv + CI * nu ** 2 * GdG + 4.0 * r0 ** 2 + 4.0 * A0 ** 2 + 1e-8)
    nrm = numpy.sqrt(numpy.sum(v * v, axis=-1))
    return 1.0 / (2.0 * nrm / h + 4.0 * nu / h ** 2 + numpy.abs(r0) + numpy.abs(A0) + 1e-8)


def test_the_transcribed_ymf_words_are_the_ones_ymf_states():
    source = _ymf_source()
    assert YMF_METRIC_LINE in source
    assert YMF_ELEMENT_SIZE_LINE in source


def test_the_transcribed_metric_word_is_the_c51_weak_form_record():
    ADRProblem = pytest.importorskip("proteus.ADRProblem")
    DispatchWeak = pytest.importorskip("proteus.DispatchWeak")
    record = ADRProblem.stabilization_record("supg")
    assert record["tau"] == "metric" and record["constants"] == {"CI": 36.0 * 36.0}
    rng = numpy.random.default_rng(0)
    for _ in range(5):
        v = rng.uniform(-1, 1, ND)
        Jinv = rng.uniform(-0.5, 0.5, (ND, ND)) + 2.0 * numpy.eye(ND)
        G = Jinv.T @ Jinv
        nu, r0, A0 = rng.uniform(0.01, 0.5), rng.uniform(-1, 1), rng.uniform(0, 5)
        text = DispatchWeak.evaluate(record["tau_formulas"]["tau"], CI=36.0 * 36.0, vGv=v @ G @ v, GdG=numpy.sum(G * G),
                                     nu=nu, R0=r0, A0=A0)
        assert ymf_supg_tau("metric", v, G, None, nu, r0, A0) == pytest.approx(text, rel=1e-12)


# ---------------------------------------------------------------------------------------------------- the stubs

class _Coefficients(object):
    """What the SubgridError classes read of a coefficients object."""
    def __init__(self, nc, diffusion):
        self.nc = nc
        self.sd = False
        self.diffusion = diffusion


class _Mesh(object):
    def __init__(self, h):
        self.elementDiametersArray = h


def _full(shape, value=0.0):
    return numpy.full(shape, value, dtype="d")


def _adr_arrays(rng, nc=1):
    """Random coefficient arrays of a one-component ADR equation (all that the tau kernels read)."""
    shape = (NE, NQ)
    cq = {("u", 0): rng.uniform(0.1, 0.9, shape),
          "inverse(J)": rng.uniform(-0.5, 0.5, shape + (ND, ND)) + 2.0 * numpy.eye(ND),
          ("df", 0, 0): rng.uniform(-1, 1, shape + (ND,)),
          ("dm", 0, 0): rng.uniform(0.5, 2.0, shape),
          ("dmt", 0, 0): rng.uniform(0.0, 5.0, shape),
          ("dr", 0, 0): rng.uniform(-1.0, 1.0, shape),
          ("a", 0, 0): numpy.zeros(shape + (ND * ND,)),
          ("da", 0, 0, 0): rng.uniform(-0.3, 0.3, shape + (ND * ND,)),
          ("grad(phi)", 0): rng.uniform(-1, 1, shape + (ND,)),
          ("dphi", 0, 0): rng.uniform(0.5, 2.0, shape),
          ("pe", 0): numpy.zeros(shape), ("cfl", 0): numpy.zeros(shape),
          ("pdeResidual", 0): rng.uniform(-1, 1, shape), ("dpdeResidual", 0, 0): rng.uniform(-1, 1, shape + (4,)),
          ("subgridError", 0): numpy.zeros(shape), ("dsubgridError", 0, 0): numpy.zeros(shape + (4,))}
    diag = rng.uniform(0.01, 0.5, shape + (ND,))
    for i in range(ND):
        cq[("a", 0, 0)][..., i * ND + i] = diag[..., i]
    cq[("a", 0, 0)] += rng.uniform(-0.002, 0.002, shape + (ND * ND,)) * (1 - numpy.eye(ND).reshape(-1))
    return cq


def _ymf_inputs_from(cq, ci=0):
    """v, G, nu, r0, A0 of the ymf word from the legacy arrays: v = f' - a' grad(phi), nu = max a_ii phi'."""
    da = cq[("da", ci, ci, ci)].reshape(NE, NQ, ND, ND)
    v = cq[("df", ci, ci)] - numpy.einsum("...ij,...j->...i", da, cq[("grad(phi)", ci)])
    Jinv = cq["inverse(J)"]
    G = numpy.einsum("...ki,...kj->...ij", Jinv, Jinv)
    a = cq[("a", ci, ci)].reshape(NE, NQ, ND, ND)
    nu = numpy.max(numpy.einsum("...ii->...i", a), axis=-1) * cq[("dphi", ci, ci)]
    return v, G, nu, cq[("dr", ci, ci)], cq[("dmt", ci, ci)]


def _tau_residual_pair(cq, tau):
    assert numpy.allclose(cq[("subgridError", 0)], -tau * cq[("pdeResidual", 0)], rtol=1e-13, atol=0)
    assert numpy.allclose(cq[("dsubgridError", 0, 0)], -tau[..., None] * cq[("dpdeResidual", 0, 0)], rtol=1e-13, atol=0)


# ---------------------------------------------------------------------------------------------------- the classes

@pytest.mark.parametrize("seed", range(3))
def test_adr_transient_subscales_asgs_untracked_tau_is_ymf_supg_metric_equivalent(seed):
    """``AdvectionDiffusionReactionTransientSubscales_ASGS(trackSubScales=False)``: ``calculateSubgridError_ADR_generic_tau``
    on (dmt, df, a, da, grad phi, dphi, dr, inverse J) = ymf's SUPG ``tau: metric``."""
    from proteus import SubgridError
    rng = numpy.random.default_rng(seed)
    cq = _adr_arrays(rng)
    sge = SubgridError.AdvectionDiffusionReactionTransientSubscales_ASGS(
        _Coefficients(1, {0: {0: {0: None}}}), ND, trackSubScales=False)
    sge.initializeElementQuadrature(_Mesh(rng.uniform(0.1, 0.5, NE)), 0.0, cq)
    sge.calculateSubgridError(cq)
    v, G, nu, r0, A0 = _ymf_inputs_from(cq)
    expected = ymf_supg_tau("metric", v, G, None, nu, r0, A0)
    assert numpy.allclose(sge.tau[0], expected, rtol=1e-12, atol=0), numpy.max(numpy.abs(sge.tau[0] / expected - 1))
    _tau_residual_pair(cq, sge.tau[0])


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("lag", [False, True])
def test_advection_lag_asgs_flag1_tau_is_ymf_supg_element_size_equivalent(seed, lag):
    """``AdvectionLag_ASGS(stabFlag='1')``: ``calculateSubgridError_A_tau_1`` is 1/(2|df|/h + |dmt| + 1e-8), ymf's SUPG
    ``tau: element_size`` of a purely advective equation (nu = 0, r' = 0). The tau reads ``df_sge``: the live ``df`` (lag
    off) or the copy ``updateSubgridErrorHistory`` refreshes (lag on: ymf's ``lagged: true``, where ``A0`` is unchanged)."""
    from proteus import SubgridError
    rng = numpy.random.default_rng(10 + seed)
    cq = _adr_arrays(rng)
    h = rng.uniform(0.1, 0.5, NE)
    sge = SubgridError.AdvectionLag_ASGS(_Coefficients(1, {}), ND, stabFlag="1", lag=lag)
    sge.initializeElementQuadrature(_Mesh(h), 0.0, cq)
    if lag:
        cq[("df_sge", 0, 0)][...] = rng.uniform(-1, 1, cq[("df", 0, 0)].shape)       # the previous time level's velocity
        assert not numpy.allclose(cq[("df_sge", 0, 0)], cq[("df", 0, 0)])
    sge.calculateSubgridError(cq)
    v = cq[("df_sge", 0, 0)]
    expected = ymf_supg_tau("element_size", v, None, h[:, None], 0.0, 0.0, cq[("dmt", 0, 0)])
    assert numpy.allclose(sge.tau[0], expected, rtol=1e-12, atol=0), numpy.max(numpy.abs(sge.tau[0] / expected - 1))
    _tau_residual_pair(cq, sge.tau[0])


def test_advection_lag_asgs_flag2_is_not_a_ymf_word_equivalent():
    """``stabFlag='2'`` (``calculateSubgridError_A_tau_2``: 1/sqrt((2|df|/h)^2 + dmt^2 + 1e-8)) differs from both ymf words:
    the gap this records (ymf has no root-sum-square element-size tau)."""
    from proteus import SubgridError
    rng = numpy.random.default_rng(3)
    cq = _adr_arrays(rng)
    h = rng.uniform(0.1, 0.5, NE)
    sge = SubgridError.AdvectionLag_ASGS(_Coefficients(1, {}), ND, stabFlag="2")
    sge.initializeElementQuadrature(_Mesh(h), 0.0, cq)
    sge.calculateSubgridError(cq)
    nrm = numpy.sqrt(numpy.sum(cq[("df", 0, 0)] ** 2, axis=-1))
    recorded = 1.0 / numpy.sqrt((2.0 * nrm / h[:, None]) ** 2 + cq[("dmt", 0, 0)] ** 2 + 1e-8)
    assert numpy.allclose(sge.tau[0], recorded, rtol=1e-12, atol=0)
    word = ymf_supg_tau("element_size", cq[("df", 0, 0)], None, h[:, None], 0.0, 0.0, cq[("dmt", 0, 0)])
    assert numpy.max(numpy.abs(sge.tau[0] / word - 1)) > 1e-2


def _two_phase_darcy_arrays(rng):
    shape = (NE, NQ)
    cq = {}
    for ci in range(2):
        cq[("u", ci)] = rng.uniform(0.1, 0.9, shape)
        cq[("pdeResidual", ci)] = rng.uniform(-1, 1, shape)
        cq[("r", ci)] = numpy.zeros(shape)          # DarcyFC_ASGS reads its shape
        cq[("subgridError", ci)] = numpy.zeros(shape)
        cq[("pe", ci)] = numpy.zeros(shape)
        cq[("cfl", ci)] = numpy.zeros(shape)
        for cj in range(2):
            cq[("dpdeResidual", ci, cj)] = rng.uniform(-1, 1, shape + (4,))
            cq[("dsubgridError", ci, cj)] = numpy.zeros(shape + (4,))
            cq[("dmt", ci, cj)] = rng.uniform(0.0, 5.0, shape)
            cq[("dr", ci, cj)] = rng.uniform(0.0, 1.0, shape)
            cq[("dphi", ci, cj)] = rng.uniform(0.5, 2.0, shape)
            cq[("dm", ci, cj)] = rng.uniform(0.5, 2.0, shape)
            cq[("df", ci, cj)] = rng.uniform(-1, 1, shape + (ND,))
        cq[("grad(phi)", ci)] = rng.uniform(-1, 1, shape + (ND,))
    cq["inverse(J)"] = rng.uniform(-0.5, 0.5, shape + (ND, ND)) + 2.0 * numpy.eye(ND)
    for key in [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 0, 1)]:
        cq[("da",) + key] = rng.uniform(-0.3, 0.3, shape + (ND * ND,))
    for key in [(0, 0), (0, 1), (1, 1)]:
        a = numpy.zeros(shape + (ND * ND,))
        for i in range(ND):
            a[..., i * ND + i] = rng.uniform(0.01, 0.5, shape)
        cq[("a",) + key] = a
    return cq


def _generic_tau(cq, dmt, df, a, da, grad_phi, dphi, dr):
    Jinv = cq["inverse(J)"]
    G = numpy.einsum("...ki,...kj->...ij", Jinv, Jinv)
    v = df - numpy.einsum("...ij,...j->...i", da.reshape(NE, NQ, ND, ND), grad_phi)
    nu = numpy.max(numpy.einsum("...ii->...i", a.reshape(NE, NQ, ND, ND)), axis=-1) * dphi
    return ymf_supg_tau("metric", v, G, None, nu, dr, dmt)


def test_ffdarcyfc_asgs_tau_wiring_is_ymf_supg_metric_equivalent():
    """``FFDarcyFC_ASGS`` (family-pending: its model family is the two-phase Darcy system): the tau of component 0 is the metric
    tau (ymf SUPG ``tau: metric``) of equation 0 with no advective flux (``dftemp`` = 0), the diffusion of equation 0 in the
    mixture potential ``phi_1`` (``a_01``, ``da_010``, ``grad phi_1``, ``dphi_10``), ``dr_00`` and ``dmt_00``; the residual is
    equation 0's."""
    from proteus import SubgridError
    rng = numpy.random.default_rng(5)
    cq = _two_phase_darcy_arrays(rng)
    sge = SubgridError.FFDarcyFC_ASGS(_Coefficients(2, {0: {1: {0: None}}}), ND)
    sge.initializeElementQuadrature(_Mesh(rng.uniform(0.1, 0.5, NE)), 0.0, cq)
    sge.calculateSubgridError(cq)
    expected = _generic_tau(cq, cq[("dmt", 0, 0)], numpy.zeros((NE, NQ, ND)), cq[("a", 0, 1)], cq[("da", 0, 1, 0)],
                            cq[("grad(phi)", 1)], cq[("dphi", 1, 0)], cq[("dr", 0, 0)])
    assert numpy.allclose(sge.tau[0], expected, rtol=1e-12, atol=0)
    assert numpy.allclose(cq[("subgridError", 0)], -expected * cq[("pdeResidual", 0)], rtol=1e-13, atol=0)


def test_darcyfc_asgs_tau_wiring_is_ymf_supg_metric_equivalent():
    """``DarcyFC_ASGS`` (family-pending: two-phase Darcy): equation 0 (water) has the diffusion ``a_00`` in its own potential,
    equation 1 (non-wetting) ``a_11`` in ``phi_1``; neither has advection. Wiring findings, reproduced here: for equation 0 the
    kernel's ``dphi`` argument is ``dr_00`` (``drtmp``), not ``dphi_00``; equation 1's tau reads ``dmt_10`` and ``dr_10``;
    both subgrid errors multiply equation 0's residual (``pdeResidual 0``, ``dpdeResidual 00``)."""
    from proteus import SubgridError
    rng = numpy.random.default_rng(6)
    cq = _two_phase_darcy_arrays(rng)
    sge = SubgridError.DarcyFC_ASGS(_Coefficients(2, {0: {0: {0: None}}, 1: {1: {0: None}}}), ND)
    sge.initializeElementQuadrature(_Mesh(rng.uniform(0.1, 0.5, NE)), 0.0, cq)
    sge.calculateSubgridError(cq)
    zero = numpy.zeros((NE, NQ, ND))
    expected0 = _generic_tau(cq, cq[("dmt", 0, 0)], zero, cq[("a", 0, 0)], cq[("da", 0, 0, 0)], cq[("grad(phi)", 0)],
                             cq[("dr", 0, 0)], cq[("dr", 0, 0)])
    expected1 = _generic_tau(cq, cq[("dmt", 1, 0)], zero, cq[("a", 1, 1)], cq[("da", 1, 1, 0)], cq[("grad(phi)", 1)],
                             cq[("dphi", 1, 0)], cq[("dr", 1, 0)])
    assert numpy.allclose(sge.tau[0], expected0, rtol=1e-12, atol=0)
    assert numpy.allclose(sge.tau[1], expected1, rtol=1e-12, atol=0)
    for ci, tau in ((0, expected0), (1, expected1)):
        assert numpy.allclose(cq[("subgridError", ci)], -tau * cq[("pdeResidual", 0)], rtol=1e-13, atol=0)
