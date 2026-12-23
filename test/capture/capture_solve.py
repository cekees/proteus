"""One manufactured-solution solve per captured spec (C50 capture round, solve level of § 8).

The library spec states the physics only. :func:`mms_solve` adds what a solve needs: the exact solution ``u*`` (a
steady one, so a transient class is stepped from ``u*`` and stays on it), the source ``s`` that makes ``u*`` solve the
spec's strong form, a viscosity ``eps`` added to the equations so a pure advection class is well posed on a Galerkin
space, Dirichlet data from ``u*`` on the whole boundary, and a discretization. The source is the strong form's own
residual evaluated on ``u*`` with sympy, so the spec is the only place the physics is written down.
"""
import copy

import numpy
import pytest

sympy = pytest.importorskip("sympy")

from capture_harness import library_path, yaml  # noqa: E402

from ymf.symbolic.language import D, Dt  # noqa: E402
from ymf.symbolic.problem import adr_problem, strong_form_equations  # noqa: E402


def _on_exact(expr, space, exact):
    """``expr`` (a residual with ``D``/``Dt``) with every unknown replaced by its exact function and the
    derivatives carried out."""
    axes = sympy.symbols("x y z", real=True)
    t = sympy.Symbol("t", real=True)
    by_symbol = {s: exact[name] for name, s in zip(space.components, space.component_symbols)}

    def go(e):
        if isinstance(e, D):
            return sympy.diff(go(e.args[0]), axes[int(e.args[1])])
        if isinstance(e, Dt):
            return sympy.diff(go(e.args[0]), t)
        if e in by_symbol:
            return by_symbol[e]
        if not e.args:
            return e
        return e.func(*[go(a) for a in e.args])

    return go(expr)


def mms_solve(name, exact, coefficients=None, eps=0.5, cells=(8, 16), order=1, dim=2, dt=None, steps=2,
              tolerance=1e-11, extra_equation=None):
    """Solve library spec ``name`` against the manufactured ``exact`` ({component: sympy expr in x, y}) on the unit
    square; return the L2 errors per mesh. ``dt`` set steps a transient class ``steps`` times from ``exact``."""
    from proteus import ADRProblem, runtime
    with open(library_path(name)) as handle:
        doc = yaml.safe_load(handle)
    strong = doc["model"]["strong_form"]
    for key, value in (coefficients or {}).items():
        strong["coefficients"][key] = value
    unknowns = [u["name"] if isinstance(u, dict) else u for u in strong["unknowns"]]
    strong["domain"] = "Ω = [0, 1] × [0, 1]" + (",  t ∈ (0, %r]" % (dt * steps) if dt else "")
    strong["boundary_regions"] = [{"name": "walls", "where": "∂Ω"}]
    strong["coefficients"]["εmms"] = eps
    strong["equations"] = [text.replace("= 0  in Ω", "− ∇·(εmms ∇%s) = s_%s  in Ω" % (unknowns[i], unknowns[i]))
                           if "= 0  in Ω" in text else text
                           for i, text in enumerate(strong["equations"])]
    for u in unknowns:
        strong["coefficients"]["s_" + u] = 0.0
    space, residuals = strong_form_equations(doc)
    for u, residual in zip(unknowns, residuals):
        source = sympy.simplify(_on_exact(residual, space, exact))
        strong["coefficients"]["s_" + u] = {"formula": str(source).replace("Max(", "max(").replace("Min(", "min(").replace("Heaviside(", "heaviside(")}
    strong["boundary_conditions"] = [{"region": "walls", "variable": u, "type": "dirichlet",
                                      "formula": str(exact[u])} for u in unknowns]
    strong["initial_conditions"] = [{"field": u, "type": "function", "formula": str(exact[u])}
                                    for u in unknowns]
    doc["solution_paths"] = {"analytical": [{"name": "manufactured", "provenance": "human_specified",
                                             "method": "manufactured", "solution": {"formula": "; ".join(
                                                 "%s = %s" % (u, exact[u]) for u in unknowns)}}]}
    runtime.start(log=None)
    problem = adr_problem(doc)
    errors = []
    for n in cells:
        _, _, err = ADRProblem.run(copy.deepcopy(problem), {u: ("CG", order) for u in unknowns}, n,
                                   name="mms_%s_%d" % (name, n), tolerance=tolerance,
                                   time={"dt": dt} if dt else None)
        errors.append({u: err[u] for u in unknowns})
    return errors


def assert_converges(errors, order=1, floor=0.7):
    """L2 error falls at about order+1 under mesh halving, for every unknown."""
    for u in errors[0]:
        rate = numpy.log2(errors[0][u] / errors[1][u])
        assert rate > order + floor, "%s: rate %.2f from %s" % (u, rate, [e[u] for e in errors])
