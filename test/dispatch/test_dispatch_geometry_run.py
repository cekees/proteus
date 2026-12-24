"""C5 R3: runs from specs whose geometry is new, bitwise the deck's on one rank and on two.

* a two-phase dam break on a structured triangle mesh (``mesh: {cells: {x: 20, y: 11}}``): damBreakLevelSet.py with
  the tank on a ``RectangularDomain`` meshed by ``nnx``/``nny`` (``structured``, ``triangleFlag`` 1), as risingBubble.py
  meshes its tank, three output intervals;
* SWFlow's obstacle_flow.py (a rectangle with a cylinder cut out, ``CustomShape`` and ``Circle``): the spec states the
  polygon SpatialTools assembles (``kind: piecewise_linear`` with its hole) and meshes it by triangle at h = 4, the mesh
  the deck's test reads from ``for_testMeshes``.

Every numeric array the two archives hold (every model's unknowns at every output time, the mesh, the material types)
must be bitwise equal, as in ``test_dispatch_run.py``.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic.split")
h5py = pytest.importorskip("h5py")
numpy = pytest.importorskip("numpy")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_dispatch_geometry as geo                                       # noqa: E402

HERE = geo.HERE
TIMEOUT = 900


def _run(command, cwd, ranks):
    if ranks > 1:
        command = [geo.MPIEXEC, "-n", str(ranks)] + command
    ran = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=TIMEOUT, env=geo._env())
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    return ran


def _arrays(path, stem):
    out = {}
    with h5py.File(str(path), "r") as f:
        def visit(key, item):
            if not isinstance(item, h5py.Dataset):
                return
            value = item[()]
            if isinstance(value, numpy.ndarray) and value.dtype.kind in "SOU":
                value = numpy.array([v.replace(stem.encode() + b".h5", b"<archive>.h5") for v in value])
            elif isinstance(value, bytes):
                value = value.replace(stem.encode() + b".h5", b"<archive>.h5")
            out[key] = value
        f.visititems(visit)
    return out


def _parun():
    found = shutil.which("parun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    return [found] if found else [sys.executable, os.path.join(os.path.dirname(geo.TEST), "scripts", "parun")]


def _compare(deck, spec, deck_stem, moving):
    (archive,) = [f for f in os.listdir(str(spec)) if f.endswith(".h5")]
    expected = _arrays(deck / (deck_stem + ".h5"), deck_stem)
    found = _arrays(spec / archive, archive[:-3])
    assert sorted(found) == sorted(expected)
    assert float(numpy.abs(found[moving]).max()) > 0.01                   # the water moved
    different = [key for key in expected if not numpy.array_equal(found[key], expected[key])]
    assert not different, "%d of %d datasets differ: %s" % (len(different), len(expected), different[:10])
    return found


@geo.RANKS
def test_a_structured_two_phase_dam_break_runs_as_the_deck_does(tmp_path, ranks):
    geo._skip_without_mpi(ranks)
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    text = open(os.path.join(geo.TWO_PHASE, "damBreakLevelSet.py")).read()
    # the tank on a RectangularDomain meshed by nodes (21 x 12), as risingBubble.py does
    old_domain = "    nnx = nny = None\n    domain = Domain.PlanarStraightLineGraphDomain()\n"
    assert old_domain in text
    text = text.replace(old_domain, "    nnx = nny = None\n    domain = Domain.RectangularDomain(tank_dim)\n")
    old_options = "domain.MeshOptions.genMesh=opts.genMesh\nif opts.genMesh:\n    domain.writePoly(\"meshDambreak\")\n"
    assert old_options in text
    text = text.replace(old_options, "domain.MeshOptions.genMesh = True\ndomain.MeshOptions.nnx = 21\n"
                        "domain.MeshOptions.nny = 12\ndomain.MeshOptions.structured = True\n"
                        "domain.MeshOptions.triangleFlag = 1\n")
    (deck / "damBreakStructured.py").write_text(text)
    # the deck's he is 3.22 * opts.he; the run's is 3.22 / 20 (the node spacing): the same double
    he = (3.22 / 20) / 3.22
    while 3.22 * he != 3.22 / 20 and 3.22 * he < 3.22 / 20 * (1 + 1e-9):
        he = numpy.nextafter(he, 1.0)
    assert 3.22 * he == 3.22 / 20
    options = "final_time=0.03 dt_output=0.01 he=%r genMesh=True" % float(he)
    _run(_parun() + ["--TwoPhaseFlow", "damBreakStructured.py", "-l1", "-C", options], deck, ranks)
    path = geo._spec(spec, "dambreak_cells", "dambreak_short.ymf",
                     {"kind": "box", "lower": [0.0, 0.0], "upper": [3.22, 1.8]}, "{cells: {x: 20, y: 11}}")
    _run([sys.executable, "-m", "proteus.cli", "run", path, "--outdir", str(spec)], spec, ranks)
    (record,) = [f for f in os.listdir(str(spec)) if f.endswith(".archive.ymf")]
    assert "structured, 21 x 12 nodes" in (spec / record).read_text()
    _compare(deck, spec, "damBreakStructured", "velocity_t4")


@geo.RANKS
def test_the_obstacle_flow_deck_runs_from_a_spec_with_its_hole(tmp_path, ranks):
    geo._skip_without_mpi(ranks)
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    shutil.copy(os.path.join(geo.SW, "obstacle_flow.py"), str(deck))
    shutil.copytree(os.path.join(geo.SW, "for_testMeshes"), str(deck / "for_testMeshes"))      # the deck's stored mesh
    # The spec runs first: it states the deck's polygon and hole (the circle's vertices are cos and sin of this platform's
    # libm) and writes the PSLG it meshes as <name>.poly.
    geo._probe(["block", "shape:circle_hole", tmp_path / "block.json"], tmp_path, 1)
    block = {k: v for k, v in json.loads((tmp_path / "block.json").read_text())["block"].items()
             if k not in ("name", "units")}
    path = geo._spec(spec, "obstacle_flow", "box_inflow.ymf", block, "{h: 4.0}", entry="convex_limited", time="[0, 0.5]")
    # the deck's still water is 0.75 deep; its inflow (h 1, q 1.5) is box_inflow's
    _write_initial_depth(path, 0.75)
    _run([sys.executable, "-m", "proteus.cli", "run", path, "--outdir", str(spec)], spec, ranks)
    # The deck reads a stored mesh (its genMesh is off): triangle's of that PSLG, made here. The mesh stored with the deck was
    # triangle's of the same polygon on another platform, and a circle vertex that differs in the last digit (libm) or a node
    # that differs from this platform's triangle is a different triangulation: the runs would then differ in the mesh, not
    # in what the dispatch does. That the dispatched PSLG is the deck's is test_dispatch_geometry.py's mesh comparison.
    (poly,) = [f for f in os.listdir(str(spec)) if f.endswith(".poly") and not f.endswith(".1.poly")]
    triangle = shutil.which("triangle", path=geo._env()["PATH"])
    assert triangle, "triangle is not installed"
    stored = deck / "for_testMeshes"
    shutil.copy(str(spec / poly), str(stored / "obstacle.poly"))
    subprocess.run([triangle, "-VApq30Dena8.000000", "-e", "-n", "obstacle.poly"], cwd=str(stored), check=True,
                   capture_output=True, timeout=TIMEOUT)
    for suffix in ("node", "ele", "edge"):
        os.replace(str(stored / ("obstacle.1." + suffix)), str(stored / ("obstacle." + suffix)))
    _run(_parun() + ["--SWEs", "obstacle_flow.py", "-l1", "-C", "final_time=0.5 dt_output=0.1 he=4.0"], deck, ranks)
    _compare(deck, spec, "obstacle_flow", "h_u_t4")


def _write_initial_depth(path, depth):
    """The spec's still water as deep as the deck's (initial_conditions merge by field)."""
    text = open(path).read()
    head, tail = text.split("\n\nsolution_paths:", 1)
    head = head.replace("model:\n  strong_form:\n",
                        "model:\n  strong_form:\n    initial_conditions:\n      - {field: h, type: constant, value: %r, "
                        "units: m}\n" % depth, 1)
    open(path, "w").write(head + "\n\nsolution_paths:" + tail)


@geo.RANKS
def test_a_stored_3d_tank_mesh_runs_as_the_deck_does(tmp_path, ranks):
    """damBreakLevelSet3D.py meshes its tank with TetGen and runs on it; the spec reads that mesh (its .node, .ele, .face
    and .edge) as a stored 3-D mesh, each face's setter chosen from the flag the mesh stores for it."""
    geo._skip_without_mpi(ranks)
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    # TetGen meshes the tank once (he = 0.4); the deck then reads that mesh (genMesh off) with its he the element size the
    # run measures on it (a mesh that is already made has no h to state), as test_dispatch_run.py does in 2-D
    made = tmp_path / "made"
    made.mkdir()
    shutil.copy(os.path.join(geo.TWO_PHASE, "damBreakLevelSet3D.py"), str(made))
    geo._probe(["tp-deck", "damBreakLevelSet3D.py", "out", "-C", "he=0.4"], made, 1)
    for suffix in (".node", ".ele", ".face", ".edge", ".poly"):
        shutil.copy(str(made / ("meshDamBreak3D" + suffix)), str(deck / ("meshDamBreak3D" + suffix)))
        if suffix != ".poly":
            shutil.copy(str(made / ("meshDamBreak3D" + suffix)), str(spec / ("tank3d" + suffix)))
    from proteus.DispatchGeometry import stored_element_size
    measured = stored_element_size(str(spec / "tank3d"))
    text = open(os.path.join(geo.TWO_PHASE, "damBreakLevelSet3D.py")).read()
    assert "domain.MeshOptions.genMesh = True" in text
    (deck / "damBreakStored3D.py").write_text(text.replace("domain.MeshOptions.genMesh = True",
                                                           "domain.MeshOptions.genMesh = False"))
    _run(_parun() + ["--TwoPhaseFlow", "damBreakStored3D.py", "-l1", "-C",
                     "final_time=0.03 dt_output=0.01 he=%r" % measured], deck, ranks)
    path = geo._spec(
        spec, "stored3d_run", "dambreak3d_short.ymf",
        {"kind": "file", "format": "tetgen", "path": str(spec / "tank3d"),
         "bounds": {"lower": [0.0, 0.0, 0.0], "upper": [3.22, 1.0, 1.8]},
         "boundary_tags": {"zmin": 1, "xmin": 2, "ymax": 3, "xmax": 4, "ymin": 5, "top": 6}}, "{levels: 1}",
        strong_form={"boundary_regions": [{"name": "walls", "tags": ["zmin", "xmin", "ymax", "xmax", "ymin"]},
                                          {"name": "top", "tags": ["top"]}]},
        remove=["model.strong_form.boundary_regions[walls]", "model.strong_form.boundary_regions[top]"])
    _run([sys.executable, "-m", "proteus.cli", "run", path, "--outdir", str(spec)], spec, ranks)
    (record,) = [f for f in os.listdir(str(spec)) if f.endswith(".archive.ymf")]
    assert "mesh: stored " in (spec / record).read_text()
    _compare(deck, spec, "damBreakStored3D", "velocity_t4")
