"""Boundary value forms through the ymf dispatch path (C5 R2).

A ymf boundary condition's value is a number, an expression of x, y, z and t (``formula``; in ymf's plain data of the
split, ``value`` holds the expression as numpy code), or a table of [t, value] pairs (``series``: linear between samples,
the end values held). This module turns each into the function ``g(x, t)`` the apps' boundary conditions take, and
carries the value-carrying slots of the two-phase tank's BC_RANS setters (``setConstantInletVelocity``,
``setConstantOutletPressure``, ``setHydrostaticPressureOutletWithDepth``): the setter itself runs for everything it fixes
(the zero advective fluxes, the tangential velocity, the turbulence placeholders), and the functions of the slots that
carry a value are then the spec's. A number stays the apps' own constant closure, so a spec that states numbers is
bitwise the deck that does.

Data in, functions out: nothing here reads a file or builds a mesh.
"""
import numpy

from proteus.Dispatch import DispatchError

__all__ = ["BoundaryValueError", "form_of", "scalar_function", "vector_functions", "describe", "orientation", "SETTERS",
           "check", "apply"]


class BoundaryValueError(DispatchError):
    """A boundary value the realizer cannot take."""


def form_of(condition, component=None):
    """The value form of a condition of ymf's split, as plain data: ``{"value": code}`` (a number is its own code, a
    vector's ``code`` per component, as ymf writes it) or ``{"series": [[t, v], ...]}``. ``component`` picks one entry
    of a vector's value."""
    if condition.get("series") is not None:
        return {"series": [[float(t), float(v)] for t, v in condition["series"]]}
    value = condition.get("value")
    if isinstance(value, dict):
        if component is None:
            return {"value": dict(value)}
        value = value[component]
    if value is None:
        raise BoundaryValueError("the condition on %s of %s states no value (a number, a formula or a series)"
                                 % (condition.get("variable"), condition.get("region")))
    return {"value": value}


def _number(code):
    try:
        return float(code)
    except (TypeError, ValueError):
        return None


#: the names a value's code may read: the point's coordinates and time (and the scope's constants: the element size
#: ``h``, a regularized heaviside's width)
_NAMES = {"x", "y", "z", "t", "numpy", "abs"}


def scalar_function(form, dim=None, what="a boundary value", scope=None):
    """``g(x, t)`` of one scalar form (``{"value": number or code}`` or ``{"series": ...}``). A number is the apps'
    constant closure; code is evaluated with x, y, z (the point's coordinates, those it has) and t; a series is
    ``numpy.interp`` (linear, the end values held). ``scope`` gives the names the code may read besides those (``h``,
    the element size a regularization's width is made of)."""
    if form.get("series") is not None:
        pairs = form["series"]
        times = numpy.array([p[0] for p in pairs], dtype=float)
        values = numpy.array([p[1] for p in pairs], dtype=float)
        return lambda x, t, n=None: numpy.interp(t, times, values)
    value = form["value"]
    if isinstance(value, dict):
        raise BoundaryValueError("%s is a vector, and this boundary takes one number per component" % what)
    number = _number(value)
    if number is not None:
        return lambda x, t, n=None: number
    import ast
    from proteus.ADRProblem import _GLOBALS, _compile
    constants = dict(scope or {})
    try:
        tree = ast.parse(str(value), mode="eval")
        code = _compile(str(value))
    except SyntaxError as exc:
        raise BoundaryValueError("%s, %r, is not an expression: %s" % (what, value, exc)) from None
    unknown = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - _NAMES.union(constants))
    if unknown:
        raise BoundaryValueError("%s, %r, reads %s: only x, y, z, t%s" % (
            what, value, ", ".join(unknown), "".join(", " + k for k in sorted(constants))))

    def g(x, t, n=None):
        names = dict(constants, t=t, x=x[0])
        if len(x) > 1:
            names["y"] = x[1]
        if len(x) > 2:
            names["z"] = x[2]
        return eval(code, _GLOBALS, names)
    g.code = str(value)
    return g


def vector_functions(conditions, variable, dim, scope=None):
    """``[g_0, ..., g_{dim-1}]`` of the Dirichlet data a region states on a vector: one condition on the whole vector (a
    ``value`` per component, ymf's ``v_0``, ``v_1``) or conditions on Cartesian components (``component: x``, each a
    number, a formula or a series). A component with no datum is refused, and so is a ``normal`` or ``tangential``
    projection (the face's frame is the setter's)."""
    names = ["%s_%d" % (variable, i) for i in range(dim)]
    out = [None] * dim
    for c in conditions:
        if c["variable"] != variable or c["type"] != "dirichlet":
            continue
        component = c.get("component")
        if component in ("normal", "tangential"):
            raise BoundaryValueError("the %s of %s is stated as its %s part: this setter takes Cartesian components "
                                     "(component: x, y, z) or the whole vector" % (variable, c["region"], component))
        if component is None:
            value = c.get("value")
            if c.get("series") is not None:
                raise BoundaryValueError("a series is one number per time: state each component of %s on %s apart "
                                         "(component: x, ...)" % (variable, c["region"]))
            if not isinstance(value, dict):
                raise BoundaryValueError("the %s of %s has value %r, where a vector's value is one per component"
                                         % (variable, c["region"], value))
            for i, name in enumerate(names):
                out[i] = scalar_function({"value": value[name]}, dim, "%s of %s" % (name, c["region"]), scope)
        else:
            axis = "xyz".index(component)
            if axis >= dim:
                raise BoundaryValueError("a %d-dimensional vector has no %s component" % (dim, component))
            out[axis] = scalar_function(form_of(c), dim, "%s_%d of %s" % (variable, axis, c["region"]), scope)
    missing = [names[i] for i, g in enumerate(out) if g is None]
    if missing:
        raise BoundaryValueError("the Dirichlet data of %s lack %s: a velocity inlet states every component"
                                 % (variable, ", ".join(missing)))
    return out


def describe(conditions):
    """The conditions' value forms as plain data, ``{"variable.type[.component]": form}``: what the run records of a
    setter that took its values from the spec."""
    out = {}
    for c in conditions:
        key = ".".join(p for p in (c["variable"], c["type"], c.get("component")) if p)
        if c.get("series") is not None or c.get("value") is not None:
            out[key] = form_of(c)
    return out


# ---------------------------------------------------------------------------------------------------------------
# the two-phase tank's setters that take their values from the spec
# ---------------------------------------------------------------------------------------------------------------

def orientation(side):
    """The outward unit normal of a tank's side (``x-``, ``y+``, ..., a cut stretch ``y+#1`` as its side), as the
    tanks' ``b_or`` rows: the BC objects keep theirs out of Python's reach."""
    axis = "xyz".index(side[0])
    out = numpy.zeros(3)
    out[axis] = 1.0 if side[1] == "+" else -1.0
    return out


def _conditions_of(forms):
    """The conditions a recorded ``describe`` gives back, as ``scalar_function`` and ``vector_functions`` read them."""
    out = []
    for key, form in forms.items():
        parts = key.split(".")
        entry = {"variable": parts[0], "type": parts[1], "region": "the boundary"}
        if len(parts) > 2:
            entry["component"] = parts[2]
        entry.update(form)
        out.append(entry)
    return out


def _inlet(bc, forms, dim, scope, b_or):
    """setConstantInletVelocity: the setter runs with a zero velocity (the pressure's and the turbulence's fixed slots
    are its own), and the velocity's data are the spec's; the advective flux of the pressure and of its increment is
    the velocity through the face, ``U . b_or``, as the setter ramps it."""
    functions = vector_functions(_conditions_of(forms), "v", dim, scope)
    bc.setConstantInletVelocity(U=numpy.zeros(3), ramp=1.0, kk=0.0, dd=0.0, b_or=b_or)
    slots = [bc.u_dirichlet, bc.v_dirichlet, bc.w_dirichlet]
    for slot, g in zip(slots, functions):
        slot.uOfXT = g

    def through_the_face(x, t, n=None):
        total = functions[0](x, t) * b_or[0]
        for i in range(1, dim):
            total = total + functions[i](x, t) * b_or[i]
        return total
    bc.p_advective.uOfXT = through_the_face
    bc.pInc_advective.uOfXT = through_the_face


def _outlet(bc, forms, dim, scope, b_or):
    """setConstantOutletPressure: the setter's own fixed slots (zero velocity data, the zero normal diffusive flux), and
    the pressure's data, for the pressure and the spin-up pressure, are the spec's."""
    p = scalar_function(forms["p.dirichlet"], dim, "the pressure", scope)
    bc.setConstantOutletPressure(p=0.0, rho=0.0, g=numpy.zeros(3), kk=0.0, dd=0.0, b_or=b_or)
    bc.p_dirichlet.uOfXT = p
    bc.pInit_dirichlet.uOfXT = p


def _hydrostatic(bc, forms, dim, scope, b_or):
    """setHydrostaticPressureOutletWithDepth: the setter's own fixed slots (the tangential velocity, the normal
    diffusive flux), and the three profiles of the depth, the pressure, the level set and the phase indicator, are the
    spec's: the setter's own smoothed forms are one way to write them, the spec's formulas are another."""
    p = scalar_function(forms["p.dirichlet"], dim, "the pressure", scope)
    phi = scalar_function(forms["φ.dirichlet"], dim, "the level set", scope)
    chi = scalar_function(forms["χ.dirichlet"], dim, "the phase indicator", scope)
    bc.setHydrostaticPressureOutletWithDepth(seaLevel=0.0, rhoUp=0.0, rhoDown=0.0, g=numpy.zeros(3), refLevel=0.0,
                                             smoothing=0.0, orientation=b_or)
    bc.p_dirichlet.uOfXT = p
    bc.pInit_dirichlet.uOfXT = p
    bc.phi_dirichlet.uOfXT = phi
    bc.vof_dirichlet.uOfXT = chi


#: BC_RANS setter -> the installer that runs it with the spec's values; a setter not here is called with its keyword
#: arguments, as the table states them
SETTERS = {"setConstantInletVelocity": _inlet, "setConstantOutletPressure": _outlet,
           "setHydrostaticPressureOutletWithDepth": _hydrostatic}


def check(setter, forms, dim):
    """Refuse, by name, the value forms a value-carrying setter cannot take (a missing component, a name its code may
    not read), without building anything: what :func:`apply` would raise, said before the mesh is made."""
    scope = {"h": 1.0}
    if setter == "setConstantInletVelocity":
        vector_functions(_conditions_of(forms), "v", dim, scope)
    elif setter == "setConstantOutletPressure":
        scalar_function(forms["p.dirichlet"], dim, "the pressure", scope)
    elif setter == "setHydrostaticPressureOutletWithDepth":
        for key, what in (("p.dirichlet", "the pressure"), ("φ.dirichlet", "the level set"),
                          ("χ.dirichlet", "the phase indicator")):
            scalar_function(forms[key], dim, what, scope)


def apply(bc, setter, kwargs, dim, scope=None, side=None):
    """Set ``bc`` (a BC_RANS of a tank's side) as the table says: the installer of a value-carrying setter, else the
    setter itself with its arguments. ``side``: the tank's side the setter acts on (its outward normal is the setter's ``b_or``). ``scope``: constants the values' code may read (``{"h": element size}``)."""
    if setter in SETTERS:
        SETTERS[setter](bc, kwargs["forms"], dim, scope, orientation(side))
    else:
        getattr(bc, setter)(**kwargs)
