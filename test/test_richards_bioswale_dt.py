"""engine-2 B4 (a): the step size of WRR_draft/2d_bioswale (STABILIZATION_TYPE 2 with FCT), which stayed at 1e-8.

* The Jacobian is not the cause: with LSCHEME_L = 0 the edge kernel assembles the exact Newton Jacobian of its residual,
  and a central difference of the residual agrees with J du to round-off (1e-6 relative at a 1e-6 perturbation).
* The cause is one top-boundary node at the edge of the pond (VG n = 1.89 < 2: k_r has an unbounded slope at psi = 0),
  where the first Newton update of each step jumps to the dry side and the solve then takes 10-13 iterations, above the
  old nonlinearIterationsFloor / Ceil 6 / 12, so dt never grew. The deck now damps the update (maxLineSearches 5) and
  takes the window 10 / 16: T = 1e-5 in 18 steps (was 7009, 50415 Newton iterations, 335 s), T = 0.3 in 227 (did not
  finish before).
"""
import pytest

from kinds_harness import runner_fixture

run = runner_fixture("richards_bioswale_dt_mpi.py")


def test_the_edge_kernel_jacobian_is_the_newton_jacobian_of_its_residual(run):
    r = run(1, FD="1", TEND="2e-7", OUT="1")
    assert r["lscheme_L"] == 0.0 and r["stabilization"] == 2
    assert r["fd_err"] <= 1e-4 * r["fd_max"], r


def test_the_step_grows_with_the_line_search_and_the_window(run):
    r = run(1, TEND="1e-5", OUT="5")
    assert (r["floor"], r["ceil"], r["maxLineSearches"]) == (10, 16, 5)
    assert r["t"] == pytest.approx(1e-5) and r["failed"] == 0, r
    assert r["steps"] <= 40 and r["dt_max"] >= 1e-6, r


def test_without_them_the_step_stays_at_the_first_one(run):
    """The control: the old settings (floor / ceil 6 / 12, no line search) take 101 steps to 1e-6, dt at most 2e-8."""
    old = run(1, TEND="1e-6", OUT="5", nonlinearIterationsFloor="6", nonlinearIterationsCeil="12", maxLineSearches="0")
    new = run(1, TEND="1e-6", OUT="5")
    assert old["dt_max"] <= 2.1e-8 and old["steps"] >= 90, old
    assert new["steps"] * 3 <= old["steps"], (new, old)
