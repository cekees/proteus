"""C5 R2: the two-phase tank's boundary setters and value forms through the ymf dispatch path.

``pro run SPEC.ymf`` imposes, per side of the tank, what a region's closed conditions say: ``no_slip`` (setNoSlip),
a velocity inlet (setConstantInletVelocity), a pressure outlet (setConstantOutletPressure), a hydrostatic outlet
(setHydrostaticPressureOutletWithDepth). Each run is compared with the hand-written deck's (``bc_dambreak.py``, the
dam break of damBreakLevelSet.py with the sides set by option, and damBreakLevelSet3D.py ``noSlip=True``) on one rank and
on two (the partition pinned): bitwise where the spec's arithmetic is the setter's, by an error norm where the setter's
smoothed profile is not the spec's sharp one.
"""
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic.split")
h5py = pytest.importorskip("h5py")
numpy = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.join(os.path.dirname(HERE), "TwoPhaseFlow")


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _mpiexec()


def _run(command, cwd, ranks):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    if ranks > 1:
        command = [MPIEXEC, "-n", str(ranks)] + command
    return subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=900, env=env)


def _parun():
    found = shutil.which("parun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    return [found] if found else [sys.executable, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts",
                                                               "parun")]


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


TWO_PHASE = ("--TwoPhaseFlow", "level_set_five -- split, dispatched to flow RANS2P", "velocity_t4")
SHALLOW = ("--SWEs", "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6")
DAM = "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True "
BOX = "final_time=1.0 dt_output=0.2 he=4.0 "

#: case -> (the app, the deck's folder, the deck, its parun options, the spec, bitwise? else the largest relative
#: difference allowed of a field)
CASES = {
    "no_slip": (TWO_PHASE, HERE, "bc_dambreak.py", DAM + "left='no_slip' right='no_slip' bottom='no_slip'",
                "bc_no_slip.ymf", None),
    "inlet": (TWO_PHASE, HERE, "bc_dambreak.py", DAM + "left='inlet'", "bc_inlet.ymf", None),
    "outlet": (TWO_PHASE, HERE, "bc_dambreak.py", DAM + "right='pressure_outlet'", "bc_outlet.ymf", None),
    "hydrostatic": (TWO_PHASE, HERE, "bc_dambreak.py", DAM + "right='hydrostatic'", "bc_hydrostatic.ymf", 1e-10),
    # the 3-D tank: damBreakLevelSet3D.py's noSlip walls
    "no_slip_3d": (TWO_PHASE, DECKS, "damBreakLevelSet3D.py", "final_time=0.03 dt_output=0.01 he=0.4 noSlip=True",
                   "bc_no_slip3d.ymf", None),
    # shallow water: a state that varies in t, in y and as a table; a weak state; walls on parts of the boundary
    "sw_forms": (SHALLOW, HERE, "bc_box_flow.py", BOX + "forms=1", "bc_sw_forms.ymf", None),
    "sw_weak": (SHALLOW, HERE, "bc_box_flow.py", BOX + "weak=1", "bc_sw_weak.ymf", None),
    "sw_walls": (SHALLOW, HERE, "bc_box_flow.py", BOX + "walls=1", "bc_sw_walls.ymf", None),
}


@pytest.fixture(scope="module")
def free_slip_run(tmp_path_factory):
    """The deck with every side free slip: what a run is when the boundary setters do nothing."""
    folder = tmp_path_factory.mktemp("free")
    shutil.copy(os.path.join(HERE, "bc_dambreak.py"), str(folder))
    ran = _run(_parun() + ["--TwoPhaseFlow", "bc_dambreak.py", "-l1", "-C",
                           "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True"], folder, 1)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    return _arrays(folder / "bc_dambreak.h5", "bc_dambreak")


@pytest.fixture(scope="module")
def plain_box_run(tmp_path_factory):
    """The box deck with constant states, strong, and the whole boundary open: what a run is when the value forms,
    the weak face and the walls do nothing."""
    folder = tmp_path_factory.mktemp("plain")
    shutil.copy(os.path.join(HERE, "bc_box_flow.py"), str(folder))
    ran = _run(_parun() + ["--SWEs", "bc_box_flow.py", "-l1", "-C", BOX], folder, 1)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    return _arrays(folder / "bc_box_flow.h5", "bc_box_flow")


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_spec_runs_the_deck(tmp_path, case, ranks, free_slip_run, plain_box_run):
    if ranks > 1 and MPIEXEC is None:
        pytest.skip("mpiexec not available")
    (flag, banner, moving), folder, script, options, spec_file, tolerance = CASES[case]
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    shutil.copy(os.path.join(folder, script), str(deck))
    ran = _run(_parun() + [flag, script, "-l1", "-C", options], deck, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    ran = _run([sys.executable, "-m", "proteus.cli", "run", os.path.join(HERE, spec_file), "--outdir", str(spec)],
               spec, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    assert banner in ran.stdout
    (archive,) = [f for f in os.listdir(str(spec)) if f.endswith(".h5")]
    expected = _arrays(deck / (script[:-3] + ".h5"), script[:-3])
    found = _arrays(spec / archive, archive[:-3])
    assert sorted(found) == sorted(expected)
    assert float(numpy.abs(found[moving]).max()) > 0.0
    if case != "no_slip_3d":
        # the boundary was imposed: the run is not the one with every side free slip (every side open)
        control = free_slip_run if flag == "--TwoPhaseFlow" else plain_box_run
        assert not numpy.array_equal(found[moving], control[moving])
    if tolerance is None:
        different = [key for key in expected if not numpy.array_equal(found[key], expected[key])]
        assert not different, "%d of %d datasets differ: %s" % (len(different), len(expected), different[:10])
        return
    worst = 0.0
    for key, want in expected.items():
        got = found[key]
        if want.dtype.kind != "f" or key.startswith("solver_state/"):
            continue
        scale = max(float(numpy.abs(want).max()), 1e-300)
        worst = max(worst, float(numpy.abs(got - want).max()) / scale)
    assert worst <= tolerance, "the largest relative difference of a field is %g (allowed %g)" % (worst, tolerance)


# ---------------------------------------------------------------------------------------------------------------
# in process: what each spec sets, the value forms, and what is refused by name
# ---------------------------------------------------------------------------------------------------------------

def _split_of(name, entry="level_set_five", mutate=None):
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    doc, _, _ = load(os.path.join(HERE, name))
    doc = plain(doc)
    if mutate:
        mutate(doc)
    return split_problem(doc, entry)


def _slots(bc):
    """{slot: function or None} of a BC_RANS: every BoundaryCondition it holds."""
    from proteus.BoundaryConditions import BoundaryCondition
    return {k: getattr(bc, k).uOfXT for k in dir(bc) if isinstance(getattr(bc, k, None), BoundaryCondition)
            and not isinstance(getattr(bc, k).uOfXT, float)}


def _tank_bc(split, tmp_path, side):
    from proteus import Comm
    from proteus.DispatchRun import _tank
    domain, record = _tank(split, 0.2576, "bc", str(tmp_path), Comm.get())
    return domain.shape_list[0].BC[side], record


def _reference_bc(side, setter, **arguments):
    from proteus import Domain
    from proteus.SpatialTools import Tank2D
    tank = Tank2D(Domain.PlanarStraightLineGraphDomain(), (3.22, 1.8))
    getattr(tank.BC[side], setter)(**arguments)
    return tank.BC[side]


SAMPLES = [((3.22, 0.9, 0.0), 0.0), ((0.0, 0.1, 0.0), 0.03), ((0.0, 1.7, 0.0), 0.5), ((3.22, 0.6, 0.0), 0.0625)]


def _same_slots(got, want, rtol=0.0):
    """Every slot of ``got`` is ``want``'s: unset where it is unset, the same value at the sample points."""
    assert sorted(got) == sorted(want)
    for slot, g in got.items():
        assert (g is None) == (want[slot] is None), slot
        if g is None:
            continue
        for x, t in SAMPLES:
            a, b = float(g(x, t)), float(want[slot](x, t))
            assert a == b or abs(a - b) <= rtol * max(abs(a), abs(b)), (slot, x, t, a, b)


def test_a_velocity_inlet_sets_every_slot_the_setter_does_and_the_velocity_the_spec_states(tmp_path):
    bc, record = _tank_bc(_split_of("bc_inlet.ymf"), tmp_path, "x-")
    assert record["x-"]["setter"] == "setConstantInletVelocity" and "forms" in record["x-"]["kwargs"]
    import numpy as np
    want = _slots(_reference_bc("x-", "setConstantInletVelocity", U=np.array([0.125, 0.0, 0.0]), ramp=0.0625, kk=1e-4, dd=1e-4,
                         b_or=np.array([-1.0, 0.0, 0.0])))
    got = _slots(bc)
    # the k and ε placeholders are the setter's own arguments, not the spec's: they differ from the reference's here
    for slot in ("k_dirichlet", "dissipation_dirichlet"):
        got.pop(slot), want.pop(slot)
    _same_slots(got, want)


def test_a_pressure_outlet_sets_every_slot_the_setter_does_and_the_pressure_the_spec_states(tmp_path):
    bc, record = _tank_bc(_split_of("bc_outlet.ymf"), tmp_path, "x+")
    import numpy as np
    want = _slots(_reference_bc("x+", "setConstantOutletPressure", p=6000.0, rho=1000.0, g=np.array([0.0, -10.0, 0.0]),
                         kk=1e-4, dd=1e-4, b_or=np.array([1.0, 0.0, 0.0])))
    got = _slots(bc)
    for slot in ("k_dirichlet", "dissipation_dirichlet"):
        got.pop(slot), want.pop(slot)
    _same_slots(got, want)


def test_a_hydrostatic_outlet_sets_every_slot_the_setter_does_and_the_profiles_the_spec_states(tmp_path):
    bc, record = _tank_bc(_split_of("bc_hydrostatic.ymf"), tmp_path, "x+")
    import numpy as np
    want = _slots(_reference_bc("x+", "setHydrostaticPressureOutletWithDepth", seaLevel=0.5123, rhoUp=1.205, rhoDown=998.2,
                         g=np.array([0.0, -9.8, 0.0]), refLevel=1.8, smoothing=1e-9,
                         orientation=np.array([1.0, 0.0, 0.0])))
    got = _slots(bc)
    # the profiles are the setter's smooth ones away from the interface (the samples are well off it)
    _same_slots(got, want, rtol=1e-10)


def test_the_setters_the_table_names_are_chosen_from_the_conditions(tmp_path):
    from proteus.DispatchRun import tank_sides
    sides = tank_sides(_split_of("bc_no_slip.ymf"))
    assert {s: v[1] for s, v in sides.items()} == {"x-": "setNoSlip", "x+": "setNoSlip", "y-": "setNoSlip",
                                                    "y+": "setAtmosphere"}
    assert tank_sides(_split_of("bc_inlet.ymf"))["x-"][1] == "setConstantInletVelocity"
    assert tank_sides(_split_of("bc_outlet.ymf"))["x+"][1] == "setConstantOutletPressure"
    assert tank_sides(_split_of("bc_hydrostatic.ymf"))["x+"][1] == "setHydrostaticPressureOutletWithDepth"


def test_a_velocity_inlet_stated_per_component_with_a_series_is_the_setters_with_that_series(tmp_path):
    def per_component(doc):
        strong = doc["model"]["strong_form"]
        strong["boundary_conditions"] = [
            {"region": "left", "variable": "v", "type": "dirichlet", "component": "x",
             "series": [[0.0, 0.0], [0.5, 0.25], [1.0, 0.5]]},
            {"region": "left", "variable": "v", "type": "dirichlet", "component": "y", "formula": "0.1 t"}]
    bc, record = _tank_bc(_split_of("bc_inlet.ymf", mutate=per_component), tmp_path, "x-")
    u, v = _slots(bc)["u_dirichlet"], _slots(bc)["v_dirichlet"]
    assert float(u((0.0, 0.5, 0.0), 0.25)) == 0.125 and float(u((0.0, 0.5, 0.0), 2.0)) == 0.5     # linear, the end held
    assert float(v((0.0, 0.5, 0.0), 0.5)) == 0.05
    through = _slots(bc)["p_advective"]
    assert float(through((0.0, 0.5, 0.0), 0.25)) == -0.125                      # U . n, n = (-1, 0)


def test_what_a_setter_cannot_take_is_refused_by_name(tmp_path):
    from proteus.DispatchRun import RealizeError, tank_sides

    def mutated(conditions):
        def change(doc):
            doc["model"]["strong_form"]["boundary_conditions"] = conditions
        return change
    # a velocity stated for one component only
    with pytest.raises(RealizeError, match="lack v_1"):
        tank_sides(_split_of("bc_inlet.ymf", mutate=mutated(
            [{"region": "left", "variable": "v", "type": "dirichlet", "component": "x", "value": 0.1}])))
    # code that reads a name no value has (ymf's own functions are numpy's by the time the split holds them)
    split = _split_of("bc_outlet.ymf")
    (pressure,) = [c for sub in split["subproblems"] for c in sub.get("boundary_conditions") or []
                   if c["variable"] == "p" and c["region"] == "right"]
    pressure["value"] = "100*sin(t)"
    with pytest.raises(RealizeError, match="reads sin"):
        tank_sides(split)
    # an inlet's velocity as its normal part is a frame the setter does not take: no setter imposes it
    with pytest.raises(RealizeError, match="no BC_RANS setter imposes"):
        tank_sides(_split_of("bc_inlet.ymf", mutate=mutated(
            [{"region": "left", "variable": "v", "type": "dirichlet", "component": "normal", "value": 0.1}])))


def test_a_values_code_may_read_the_element_size_when_the_realizer_knows_it():
    from proteus.DispatchBoundary import BoundaryValueError, scalar_function
    g = scalar_function({"value": "2*h + x - t"}, 2, scope={"h": 0.5})
    assert g((3.0, 0.0), 1.0) == 3.0
    with pytest.raises(BoundaryValueError, match="reads h"):
        scalar_function({"value": "2*h"}, 2)
    with pytest.raises(BoundaryValueError, match="not an expression"):
        scalar_function({"value": "2 *"}, 2)
    with pytest.raises(BoundaryValueError, match="is a vector"):
        scalar_function({"value": {"v_0": "1", "v_1": "2"}}, 2)


def test_a_number_is_the_apps_constant_a_series_holds_its_ends_and_a_vector_is_per_component():
    from proteus.DispatchBoundary import (BoundaryValueError, describe, form_of, orientation, scalar_function,
                                          vector_functions)
    assert scalar_function({"value": "0.25"})((1.0, 2.0, 0.0), 7.0) == 0.25
    series = scalar_function({"series": [[0.0, 1.0], [2.0, 3.0]]})
    assert (series(None, -1.0), series(None, 1.0), series(None, 9.0)) == (1.0, 2.0, 3.0)
    condition = {"variable": "v", "type": "dirichlet", "region": "r", "value": {"v_0": "x", "v_1": "2*t"}}
    f0, f1 = vector_functions([condition], "v", 2)
    assert f0((4.0, 0.0), 1.0) == 4.0 and f1((4.0, 0.0), 1.5) == 3.0
    assert describe([condition]) == {"v.dirichlet": {"value": {"v_0": "x", "v_1": "2*t"}}}
    assert form_of({"variable": "v", "region": "r", "value": {"v_0": "1", "v_1": "2"}}, "v_1") == {"value": "2"}
    with pytest.raises(BoundaryValueError, match="states no value"):
        form_of({"variable": "p", "region": "r"})
    with pytest.raises(BoundaryValueError, match="series is one number per time"):
        vector_functions([dict(condition, value=None, series=[[0, 0], [1, 1]])], "v", 2)
    with pytest.raises(BoundaryValueError, match="where a vector's value is one per component"):
        vector_functions([dict(condition, value="1.0")], "v", 2)
    with pytest.raises(BoundaryValueError, match="no z component"):
        vector_functions([dict(condition, value=None, component="z")], "v", 2)
    assert list(orientation("y+")) == [0.0, 1.0, 0.0] and list(orientation("x-#1")) == [-1.0, 0.0, 0.0]


def test_the_orientation_is_the_tanks_outward_normal():
    from proteus import Domain
    from proteus.DispatchBoundary import orientation
    from proteus.SpatialTools import Tank2D, Tank3D
    t2 = Tank2D(Domain.PlanarStraightLineGraphDomain(), (1.0, 1.0))
    for side, index in (("y-", 0), ("x+", 1), ("y+", 2), ("x-", 3)):
        assert list(orientation(side)) == list(t2.b_or[index])
    t3 = Tank3D(Domain.PiecewiseLinearComplexDomain(), (1.0, 1.0, 1.0))
    for side, index in (("z-", 0), ("x-", 1), ("y+", 2), ("x+", 3), ("y-", 4), ("z+", 5)):
        assert list(orientation(side)) == list(t3.b_or[index])


def test_the_shallow_water_states_take_value_forms_and_their_kind():
    from proteus import BoundaryKinds as kbk
    from proteus.DispatchRun import RealizeError, _state_fields, _state_function, auxiliary_states
    unknowns = {"h": ["h"], "q": ["q_0", "q_1"]}
    state = {"variable": "q", "type": "dirichlet", "region": "r", "components": ["q_0", "q_1"]}
    fields = _state_fields(dict(state, value={"q_0": "1.5", "q_1": "0.5*y"}), unknowns)
    assert fields["q_0"] == 1.5 and fields["q_1"]((0.0, 4.0), 0.0) == 2.0
    series = _state_fields(dict(state, component="y", components=["q_1"], series=[[0, 0], [1, 2]]), unknowns)
    assert series["q_1"](None, 0.25) == 0.5
    with pytest.raises(RealizeError, match="state each component"):
        _state_fields(dict(state, series=[[0, 0], [1, 2]]), unknowns)
    with pytest.raises(RealizeError, match="reads sin"):
        _state_fields(dict(state, component="x", components=["q_0"], value="sin(t)"), unknowns)
    # a squared function is the dispersive family's h eta
    derived = auxiliary_states([{"field": "water_height", "value": lambda x, t: 2.0 + t, "what": "h", "holds": None}])
    assert derived[0]["value"](None, 1.0) == 9.0
    # a variable with no weak state is the plain function; one with is declared, each state as its kind
    states = [{"field": "water_height", "value": 1.0, "kind": "strong", "holds": lambda x, flag: x[0] == 0.0},
              {"field": "water_height", "value": lambda x, t: 3.0, "kind": "weak", "holds": lambda x, flag: x[0] == 1.0}]
    assert not kbk.declaresKinds(_state_function("water_height", states[:1]))
    plain = _state_function("water_height", states[:1])
    assert plain((0.0, 0.0), 0)(None, 0.0) == 1.0 and plain((1.0, 0.0), 0) is None
    declared = _state_function("water_height", states)
    assert kbk.declaresKinds(declared)
    strong, weak = declared((0.0, 0.0), 0), declared((1.0, 0.0), 0)
    assert (strong.kind, strong(None, 0.0), weak.kind, weak(None, 0.0)) == ("strong", 1.0, "weak", 3.0)
