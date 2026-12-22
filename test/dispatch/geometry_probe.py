"""Make a mesh the way a deck does, or the way a spec's dispatch does, and write what it holds (C5 R3).

Run by ``test_dispatch_geometry*.py`` under ``mpiexec`` (1 and 2 ranks, ``-mat_partitioning_type current``), one
process each way, never imported by a test. Each way writes ``<out>.<rank>.npz``: the finest mesh's nodes, elements,
the flags of its nodes, elements and boundaries, and its global counts, as the rank holds them.

    geometry_probe.py tp-deck  DECK.py OUT [-C 'name=value ...']      a TwoPhaseFlow deck's domain, meshed
    geometry_probe.py tp-spec  SPEC.ymf ENTRY OUT REALIZATION_JSON    the dispatch's domain (DispatchRun._tank or
                                                                      DispatchGeometry), meshed the same way
    geometry_probe.py tp-shape NAME OUT                               a SpatialTools domain of SHAPES (the holes,
                                                                      obstacles and custom shapes the decks build)
    geometry_probe.py block    DECK.py|shape:NAME OUT.json [-C ...]   the deck's domain as a ymf block (JSON)
    geometry_probe.py sw-deck  DECK.py OUT [-C ...]                   an SWFlow deck's p and n modules, meshed
    geometry_probe.py sw-spec  SPEC.ymf ENTRY OUT REALIZATION_JSON    the dispatch's SWFlow p and n, meshed

``tp-deck`` and ``tp-shape`` take ``--regenerate`` (the domain is meshed from its own PSLG/PLC, written beside the
output, whatever the deck says about a stored mesh) and ``--constraint`` (with Proteus's options for the domain's ``he``,
``ADRProblem.mesh_constraint``, which the dispatch uses, in place of the deck's own).

The two-phase ways mesh a domain with the options Proteus's TwoPhaseFlow Parameters give n (what
``Parameters.initializeNumerics`` does) and nothing else, so what differs between a deck and its spec is the geometry,
not the boundary conditions (those are C5 R2's). The shallow-water ways mesh through the p and n modules both build.
"""
import json
import os
import sys

import numpy


def _mesh_arrays(ml_mesh):
    """The arrays of the finest level's subdomain mesh that say what mesh it is, with its partition."""
    mesh = ml_mesh.meshList[-1].subdomainMesh
    out = {
        "nodeArray": numpy.array(mesh.nodeArray),
        "elementNodesArray": numpy.array(mesh.elementNodesArray),
        "nodeMaterialTypes": numpy.array(mesh.nodeMaterialTypes),
        "elementMaterialTypes": numpy.array(mesh.elementMaterialTypes),
        "elementBoundaryMaterialTypes": numpy.array(mesh.elementBoundaryMaterialTypes),
        "elementBoundaryElementsArray": numpy.array(mesh.elementBoundaryElementsArray),
        "exteriorElementBoundariesArray": numpy.array(mesh.exteriorElementBoundariesArray),
        "counts": numpy.array([mesh.nNodes_global, mesh.nElements_global, mesh.nNodes_owned,
                               mesh.nElements_owned, mesh.nElementBoundaries_global,
                               len(mesh.exteriorElementBoundariesArray)]),
    }
    return out


def _mesh_two_phase(domain):
    """TwoPhaseFlow's mesh of a domain: Parameters.initializeNumerics' options on a bare n, as NS_base meshes it."""
    from proteus import MeshTools, defaults
    options = domain.MeshOptions
    p = defaults.Physics_base(nd=domain.nd, name="geometry")
    p.domain = domain
    p.genMesh = options.genMesh
    n = defaults.Numerics_base()
    n.nLevels = 1
    n.triangleFlag = options.triangleFlag
    n.nnx, n.nny, n.nnz = options.nnx, options.nny, options.nnz
    n.triangleOptions = options.triangleOptions
    n.parallelPartitioningType = options.parallelPartitioningType
    n.nLayersOfOverlapForParallel = options.nLayersOfOverlapForParallel
    n.restrictFineSolutionToAllMeshes = options.restrictFineSolutionToAllMeshes
    MeshTools.setDomainFromPhysics(p, n)
    return MeshTools.generateMesh(p, n, False)


def _mesh_pn(p, n):
    from proteus import MeshTools
    MeshTools.setDomainFromPhysics(p, n)
    return MeshTools.generateMesh(p, n, False)


def _split_context(argv):
    """(positional, the -C string): ``-C`` is the deck's context options, as parun's."""
    context = None
    rest = []
    it = iter(argv)
    for a in it:
        if a == "-C":
            context = next(it)
        else:
            rest.append(a)
    return rest, context


def _deck_module(path, context):
    import importlib
    from proteus import Context
    Context.contextOptionsString = context
    directory, name = os.path.split(os.path.abspath(path))
    sys.path.insert(0, directory)
    case = importlib.import_module(name[:-3])
    Context.setFromModule(case)
    return case


def _problem(case, cls):
    found = [v for v in vars(case).values() if isinstance(v, cls)]
    assert len(found) == 1, "%d problems in the deck" % len(found)
    return found[0]


def _spec(path, entry):
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    from proteus.Dispatch import dispatch
    doc, _, _ = load(path)
    doc = plain(doc)
    return doc, dispatch(doc, entry), split_problem(doc, entry)


def _two_phase_domain(split, realization, name, outdir):
    """The domain the two-phase realizer meshes (DispatchRun's box tank, DispatchGeometry's hand-built domain)."""
    from proteus import Comm, DispatchGeometry, DispatchRun
    comm = Comm.get()
    kind = DispatchGeometry.region_kind(split)
    if kind == "polygon":
        return DispatchGeometry.polygon_domain(split["domain"]["region"], float(realization["h"]), name, outdir,
                                               comm)
    stored = DispatchRun._stored(split)
    if stored is not None:
        # a stored mesh's own domain: its tags are the mesh's, whatever the tank's are (the conditions are R2's)
        return DispatchGeometry.stored_domain(stored, len(split["domain"]["lower"]))
    cells = None
    if "cells" in realization:
        lower, upper = DispatchRun._box(split)
        cells = DispatchGeometry.cells_of(realization, len(lower))
        he = DispatchGeometry.structured_spacing(lower, upper, cells)
    else:
        he = float(realization["h"])
    cwd = os.getcwd()
    os.chdir(outdir)
    try:
        domain, _ = DispatchRun._tank(split, he, name, outdir, comm, cells)
    finally:
        os.chdir(cwd)
    return domain


def _shape_domain(name):
    """A domain the decks build from SpatialTools shapes (the air-water-vv decks' obstacles and tanks, SWFlow's
    obstacle_flow and mach_flow), assembled."""
    from proteus import Domain
    from proteus import SpatialTools as st
    domain = Domain.PlanarStraightLineGraphDomain()
    if name == "tank_obstacles":
        st.TankWithObstacles2D(domain, dim=(10., 3.), obstacles=[[[2., 0.], [3., 1.], [4., 0.]], [[6., 0.], [10., 1.]]])
    elif name == "rectangle_hole":
        st.Tank2D(domain, (6., 3.))
        box = st.Rectangle(domain, dim=(1., 0.5), coords=(3., 1.5))
        box.setHoles([[3., 1.5]])
    elif name == "circle_hole":
        # SWFlow's obstacle_flow: a CustomShape rectangle with a Circle hole
        bt = {'inflow': 1, 'reflecting': 99}
        st.CustomShape(domain, boundaryTags=bt, vertices=[[0.0, 0.0], [40.0, 0.0], [40.0, 10.0], [0.0, 10.0]],
                       vertexFlags=[bt['inflow'], bt['reflecting'], bt['reflecting'], bt['inflow']],
                       segments=[[0, 1], [1, 2], [2, 3], [3, 0]],
                       segmentFlags=[bt['reflecting'], bt['reflecting'], bt['reflecting'], bt['inflow']])
        circle = st.Circle(domain=domain, radius=1., barycenter=[10., 5.], coords=[10., 5.], nPoints=20,
                           boundaryTag={'reflecting': 99 - 2})
        circle.setHoles([[10., 5.]])
    elif name == "custom_shape":
        # SWFlow's mach_flow: a pentagon with a ramp
        bt = {'inflow': 1, 'reflecting': 99}
        st.CustomShape(domain, boundaryTags=bt, vertices=[[0.0, 0.0], [3.0, 0.0], [10.0, 3.2], [10.0, 10.0], [0.0, 10.0]],
                       vertexFlags=[bt['inflow'], bt['reflecting'], bt['reflecting'], bt['reflecting'], bt['reflecting']],
                       segments=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]],
                       segmentFlags=[bt['reflecting'], bt['reflecting'], bt['reflecting'], bt['reflecting'],
                                     bt['inflow']])
    else:
        raise SystemExit("unknown shape " + name)
    st.assembleDomain(domain)
    domain.MeshOptions.he = 0.5
    return domain


def _regenerate(domain, comm, constraint):
    """Mesh the domain from its own PSLG/PLC, whatever a stored mesh the deck names: written here, read by the mesher."""
    from proteus.ADRProblem import mesh_constraint
    options = domain.MeshOptions
    options.genMesh = True
    if constraint:
        options.triangleOptions = mesh_constraint(float(options.he), domain.nd)
    domain.polyfile = os.path.join(os.getcwd(), "regenerated")
    if comm.isMaster():
        domain.writePoly("regenerated")
    comm.barrier()


def main(argv):
    from proteus import runtime
    comm = runtime.init(None, None)
    mode, *rest = argv
    flags = [a for a in rest if a.startswith("--")]
    rest = [a for a in rest if not a.startswith("--")]
    rest, context = _split_context(rest)
    rank = comm.rank()
    if mode in ("tp-deck", "block") and not rest[0].startswith("shape:"):
        case = _deck_module(rest[0], context)
        from proteus.TwoPhaseFlow.TwoPhaseFlowProblem import TwoPhaseFlowProblem
        deck_domain = _problem(case, TwoPhaseFlowProblem).domain
    elif mode == "tp-shape" or (mode == "block" and rest[0].startswith("shape:")):
        deck_domain = _shape_domain(rest[0].split(":")[-1] if mode == "block" else rest[0])
    if mode == "block":
        from proteus import DomainYMF
        if comm.isMaster():
            with open(rest[1], "w") as f:
                json.dump({"block": DomainYMF.to_ymf(deck_domain), "he": float(deck_domain.MeshOptions.he)}, f)
        comm.barrier()
        return
    if mode in ("tp-deck", "tp-shape"):
        out = rest[1]
        if "--regenerate" in flags or "--constraint" in flags:
            _regenerate(deck_domain, comm, "--constraint" in flags)
        mesh = _mesh_two_phase(deck_domain)
    elif mode == "tp-spec":
        spec, entry, out, realization = rest
        outdir = os.path.dirname(os.path.abspath(out))
        doc, found, split = _spec(spec, entry)
        mesh = _mesh_two_phase(_two_phase_domain(split, json.loads(realization), "geometry", outdir))
    elif mode == "sw-deck":
        deck, out = rest
        case = _deck_module(deck, context)
        import types
        import proteus
        from proteus import Context, defaults
        from proteus.SWFlow import SWFlowProblem as SWF
        problem = _problem(case, SWF.SWFlowProblem)
        if os.environ.get("GEOMETRY_PROBE_GENMESH") == "1":
            problem.genMesh = True        # the decks that name a stored mesh for their tests mesh it too
        sw_model = problem.sw_model
        module = types.ModuleType("deck_case")
        module.mySWFlowProblem = problem
        Context.setFromModule(module)
        path = os.path.join(os.path.dirname(proteus.__file__), "SWFlow", "models")
        p_name, n_name = ("sw_p", "sw_n") if sw_model == 0 else ("GN_sw_p", "GN_sw_n")
        p = defaults.load_physics(p_name, path=path)
        n = defaults.load_numerics(n_name, path=path)
        mesh = _mesh_pn(p, n)
    elif mode == "sw-spec":
        spec, entry, out, realization = rest
        outdir = os.path.dirname(os.path.abspath(out))
        doc, found, split = _spec(spec, entry)
        from proteus import DispatchRun
        cwd = os.getcwd()
        os.chdir(outdir)
        try:
            realized = DispatchRun.shallow_water(doc, found, split, json.loads(realization), "geometry", outdir,
                                                 comm.size())
        finally:
            os.chdir(cwd)
        mesh = _mesh_pn(realized.pList[0], realized.nList[0])
    else:
        raise SystemExit("unknown mode " + mode)
    numpy.savez("%s.%d.npz" % (out, rank), **_mesh_arrays(mesh))
    comm.barrier()


if __name__ == "__main__":
    main(sys.argv[1:])
