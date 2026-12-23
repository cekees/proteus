"""Additive helpers for the tcb capture tests (Richards and groundwater classes): the harness itself is not touched.

``Legacy`` wraps a legacy coefficient class so that its ``evaluate`` gets the storage the harness does not allocate (the
``('da', ci, ck, cj)`` derivative of the diffusion coefficient, and any extra keys such as the L2proj quadrature weights).

``assert_equivalent_da`` is :func:`capture_harness.assert_equivalent` plus

* a comparison of ``da``,
* ``up_to_constant`` (default ``m`` and ``f``): ymf reads the mass as the argument of ``d/dt`` and the advective flux as the
  argument of ``div``, and drops the part of each that does not depend on the unknowns (its time derivative, and its
  divergence, are zero), so a legacy ``m`` that carries a constant (``rho thetaR`` at beta = 0) or a legacy ``f`` that carries a
  constant vector (a ``delta Ks g`` floor) differs from the spec's by that constant at every point. The check is that the
  difference is the same at every point (and the derivatives ``dm``, ``df`` agree exactly),
* ``points``: compare only the first ``points`` flat quadrature points (a legacy routine that evaluates fewer than all).
"""
import numpy

from capture_harness import ND, SHAPE, generated, legacy


class Legacy:
    def __init__(self, tc, extra=None):
        self._tc = tc
        self._extra = extra or {}
        self.last_c = None

    def __getattr__(self, name):
        return getattr(self._tc, name)

    def evaluate(self, t, c):
        tc = self._tc
        for ci, ckdict in tc.diffusion.items():
            for ck in ckdict:
                nnz = tc.sdInfo[(ci, ck)][0][ND]
                for cj in range(tc.nc):
                    c.setdefault(("da", ci, ck, cj), numpy.zeros(SHAPE + (nnz,)))
        c.update(self._extra)
        try:
            tc.evaluate(t, c)
        finally:
            for key in self._extra:
                if isinstance(key, str):            # the harness reads every key whose first item is "a"
                    c.pop(key, None)
        self.last_c = c


def _dense(arr, tc, ci, ck):
    rowptr, colind = tc.sdInfo[(ci, ck)]
    out = numpy.zeros(arr.shape[:-1] + (ND, ND))
    for row in range(ND):
        for p in range(rowptr[row], rowptr[row + 1]):
            out[..., row, colind[p]] = arr[..., p]
    return out


def _pick(arr, points):
    if points is None:
        return arr
    return arr.reshape((SHAPE[0] * SHAPE[1],) + arr.shape[2:])[:points]


def assert_equivalent_da(wrapped, adr, s, rtol=1e-11, atol=1e-12, up_to_constant=("m", "f"), points=None, skip=()):
    old = legacy(wrapped, s)
    new, identity = generated(adr, s)
    ncomp = len(adr["components"])
    for ck in identity:
        new[("phi", ck)] = s[("u", ck)]
        for cj in range(ncomp):
            new[("dphi", ck, cj)] = numpy.full(SHAPE, 1.0 if cj == ck else 0.0)
            if not numpy.any(old[("dphi", ck, cj)]):
                new[("dphi", ck, cj)] = numpy.zeros(SHAPE)
        if not numpy.any(old[("phi", ck)]):
            new[("phi", ck)] = numpy.zeros(SHAPE)
    bad = []
    for key in sorted(old, key=repr):
        if key[0] in skip:
            continue
        other = new.get(key, numpy.zeros_like(old[key]))
        o, n = _pick(old[key], points), _pick(other, points)
        if key[0] in up_to_constant:
            diff = (o - n).reshape(-1, o.shape[-1]) if key[0] == "f" else (o - n).reshape(-1, 1)
            scale = max(1.0, float(numpy.max(numpy.abs(o))))
            spread = float(numpy.max(diff.max(axis=0) - diff.min(axis=0)))
            if spread > 1e-10 * scale:
                bad.append((key, "differs by more than a constant, spread %g" % spread))
        elif not numpy.allclose(o, n, rtol=rtol, atol=atol):
            bad.append((key, float(numpy.max(numpy.abs(o - n)))))
    extra = [k for k in new if k not in old and numpy.any(new[k])]
    assert not extra, "the spec writes terms the legacy class has no storage for: %s" % extra
    assert not bad, "legacy and spec disagree: %s" % bad
    if points is not None:
        rest = [k for k in old if k[0] not in skip and numpy.any(_pick_rest(old[k], points))]
        assert not rest, "the legacy routine wrote beyond the first %d points: %s" % (points, rest)
    c = wrapped.last_c
    comps = adr["components"]
    scope = {"numpy": numpy, "x": s["x"][..., 0], "y": s["x"][..., 1], "z": s["x"][..., 2], "t": s["t"]}
    for i, name in enumerate(comps):
        scope[name] = s[("u", i)]
        for k in range(ND):
            scope["grad_%s_%d" % (name, k)] = s[("grad(u)", i)][..., k]
    badda = []
    for ci, eq in enumerate(adr["equations"]):
        for ck_name, d in eq.get("diffusion", {}).items():
            ck = comps.index(ck_name)
            for cj in range(len(comps)):
                o = _pick(_dense(c[("da", ci, ck, cj)], wrapped, ci, ck), points)
                n = numpy.zeros(SHAPE + (ND, ND))
                codes = d["da"].get(comps[cj])
                if codes is not None:
                    for row in range(ND):
                        for p in range(d["rowptr"][row], d["rowptr"][row + 1]):
                            n[..., row, d["colind"][p]] = numpy.broadcast_to(
                                eval(codes[p], {"__builtins__": {}}, scope), SHAPE)
                n = _pick(n, points)
                if not numpy.allclose(o, n, rtol=rtol, atol=atol):
                    badda.append((("da", ci, ck, cj), float(numpy.max(numpy.abs(o - n)))))
    assert not badda, "legacy and spec disagree on da: %s" % badda


def _pick_rest(arr, points):
    return arr.reshape((SHAPE[0] * SHAPE[1],) + arr.shape[2:])[points:]


def legacy_da(wrapped):
    """{(ci, ck, cj): dense (…, nd, nd) da} the legacy class wrote in its last evaluate."""
    c = wrapped.last_c
    return {(ci, ck, cj): _dense(c[("da", ci, ck, cj)], wrapped, ci, ck)
            for ci, ckdict in wrapped.diffusion.items() for ck in ckdict for cj in range(wrapped.nc)}


def generated_da(adr, s):
    """The spec's da in the same form (zeros where the spec has no entry)."""
    comps = adr["components"]
    scope = {"numpy": numpy, "x": s["x"][..., 0], "y": s["x"][..., 1], "z": s["x"][..., 2], "t": s["t"]}
    for i, name in enumerate(comps):
        scope[name] = s[("u", i)]
        for k in range(ND):
            scope["grad_%s_%d" % (name, k)] = s[("grad(u)", i)][..., k]
    out = {}
    for ci, eq in enumerate(adr["equations"]):
        for ck_name, d in eq.get("diffusion", {}).items():
            for cj, cname in enumerate(comps):
                n = numpy.zeros(SHAPE + (ND, ND))
                for row in range(ND):
                    for p in range(d["rowptr"][row], d["rowptr"][row + 1]):
                        codes = d["da"].get(cname)
                        if codes is not None:
                            n[..., row, d["colind"][p]] = numpy.broadcast_to(
                                eval(codes[p], {"__builtins__": {}}, scope), SHAPE)
                out[(ci, comps.index(ck_name), cj)] = n
    return out
