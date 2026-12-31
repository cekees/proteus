"""The FCT limiter's local bounds across a soil interface (Coefficients.FCT_PRESSURE_BOUNDS).

Zalesak's bounds at node i come from its neighbours. Between two soils the neighbour's moisture content says nothing about what is
admissible at i, because moisture content jumps there and pressure head does not: bounding theta_i by the other soil's theta_j let the
limiter take the pressure head metres outside the range of the low-order solution around it. A neighbour in another soil now enters
through its pressure head on node i's own retention curve.

Measured with 60 steps of infiltration through sand over loam (serial, macOS arm64): the corrected pressure head leaves the range of
its neighbours by 1.5 m with the moisture-content bounds and 3e-15 m with the pressure bounds; the limited fluxes conserve mass to
5e-18 with both.
"""
import pytest

from kinds_harness import runner_fixture

run = runner_fixture("richards_layered_fct_mpi.py")
CASE = dict(NSTEPS=60)


def test_the_moisture_content_bounds_let_the_pressure_head_leave_the_range_of_its_neighbours(run):
    r = run(1, BOUNDS=0, **CASE)
    assert r["rejected"] == 0
    assert r["violInterface"] > 1.0                         # measured 1.50 m: the control, the problem is there to be fixed


def test_the_pressure_bounds_keep_it_inside_and_the_correction_is_not_switched_off(run):
    r = run(1, BOUNDS=1, **CASE)
    assert r["steps"] == 60 and r["rejected"] == 0
    assert r["viol"] <= 1.0e-9                              # measured 3.3e-15 m
    assert r["corrected"] > 0.1                             # measured 1.46 m: FCT acts
    assert r["cons"] <= 1.0e-13 and r["clip"] <= 1.0e-10    # measured 5.0e-18, 1.3e-13


def test_one_soil_is_bitwise_unchanged(run):
    old, new = run(1, BOUNDS=0, SOILS=1, **CASE), run(1, BOUNDS=1, SOILS=1, **CASE)
    assert old == new


@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_equal_serial(run, part, ranks):
    s, r = run(1, BOUNDS=1, PART_TYPE=part, **CASE), run(ranks, BOUNDS=1, PART_TYPE=part, **CASE)
    assert r["nodes"] == s["nodes"] and r["viol"] <= 1.0e-9
    for key in ("norm2", "umin", "umax"):
        assert abs(s[key] - r[key]) <= 1.0e-8 * abs(s[key])
