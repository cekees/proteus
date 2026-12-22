"""test/dispatch/box_inflow.py with the inflow's value forms, its kind and walls on parts of the boundary by option (C5 R2).

The hand-written deck of ``bc_sw_forms.ymf``, ``bc_sw_weak.ymf`` and ``bc_sw_walls.ymf`` (test_dispatch_bc.py): a 40 m x 10 m
box of still water, the state at x = 0 imposed on the nodes there.

* ``forms=1``: h = 1 + 0.0625 sin(t), hu = 1.5 + 0.125 y, hv a table of [t, value] pairs (numpy.interp); else the numbers of
  box_inflow.py.
* ``weak=1``: the state is a weak face (the scheme's ghost-state flux; BoundaryKinds.weak), else strong.
* ``walls=1``: the sides y = 0 and y = 10 are walls (SW2DCV's ``walls`` function marks their nodes) and x = 40 is open.
Run as ``parun --SWEs bc_box_flow.py -C "final_time=1.0 dt_output=0.2 he=4.0 forms=1"``.
"""
import numpy as np
from proteus import BoundaryKinds as kbk
from proteus import Context
from proteus.Domain import RectangularDomain, PlanarStraightLineGraphDomain
import proteus.SWFlow.SWFlowProblem as SWFlowProblem

opts = Context.Options([
    ("sw_model", 0, "sw_model = {0,1} for {SWEs, Disperisve SWEs}}"),
    ("final_time", 20.0, "Final time for simulation"),
    ("dt_output", 1.0, "Time interval to output solution"),
    ("cfl", 0.25, "Desired CFL restriction"),
    ("he", 0.5, "Mesh size"),
    ("mannings", 0.02, "Mannings roughness coefficient"),
    ("forms", 0, "1: the inflow's state is a function of t, of y, and a table"),
    ("weak", 0, "1: the state is a weak face"),
    ("walls", 0, "1: walls on y = 0 and y = 10, open at x = 40 (a walls function), else the whole boundary open"),
])

L = (40.0, 10.0)
rectangle = RectangularDomain(L=L)
rectangle.writePoly("bc_box_flow")
domain = PlanarStraightLineGraphDomain(fileprefix="bc_box_flow")
domain.MeshOptions.triangleOptions = "pAq30Dena%f" % (0.5 * opts.he**2,)

TIMES, VALUES = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.125, 0.0])


def bathymetry_function(X):
    return 0.0 * X[0]


class water_height_at_t0(object):
    def uOfXT(self, X, t):
        return max(1.0 - bathymetry_function(X), 0.)


class Zero(object):
    def uOfXT(self, X, t):
        return 0.0


if opts.forms:
    h_state = lambda x, t: 1.0 + 0.0625 * np.sin(t)
    qx_state = lambda x, t: 1.5 + 0.125 * x[1]
    qy_state = lambda x, t: np.interp(t, TIMES, VALUES)
else:
    h_state = lambda x, t: 1.0
    qx_state = lambda x, t: 1.5
    qy_state = lambda x, t: 0.0


def setter(g):
    def dirichlet(X, flag):
        if X[0] == 0.0:
            return kbk.weak(g) if opts.weak else g
    return kbk.declare(dirichlet) if opts.weak else dirichlet


outputStepping = SWFlowProblem.OutputStepping(opts.final_time, dt_output=opts.dt_output)
initialConditions = {"water_height": water_height_at_t0(), "x_mom": Zero(), "y_mom": Zero(),
                     "h_times_eta": Zero(), "h_times_w": Zero(), "h_times_beta": Zero()}
boundaryConditions = {"water_height": setter(h_state), "x_mom": setter(qx_state), "y_mom": setter(qy_state),
                      "h_times_eta": lambda x, flag: None, "h_times_w": lambda x, flag: None,
                      "h_times_beta": lambda x, flag: None}
if opts.walls:
    boundaryConditions["walls"] = lambda X: (X[1] < 1.0e-8) | (X[1] > 10.0 - 1.0e-8)
mySWFlowProblem = SWFlowProblem.SWFlowProblem(sw_model=opts.sw_model, cfl=opts.cfl, outputStepping=outputStepping,
                                              structured=False, he=opts.he, nnx=None, nny=None, domain=domain,
                                              initialConditions=initialConditions,
                                              boundaryConditions=boundaryConditions,
                                              reflectingBCs=False, bathymetry=bathymetry_function)
mySWFlowProblem.physical_parameters["mannings"] = opts.mannings
