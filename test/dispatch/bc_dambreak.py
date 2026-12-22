"""test/TwoPhaseFlow/damBreakLevelSet.py with the tank's sides set by option (C5 R2): the deck that
test_dispatch_bc.py runs against the specs ``bc_*.ymf``. The dam break of dambreak_short.ymf (he=0.08), the top open, and
each of the left, right and bottom sides one of free_slip, no_slip, inlet (setConstantInletVelocity), pressure_outlet
(setConstantOutletPressure) or hydrostatic (setHydrostaticPressureOutletWithDepth), with the numbers the specs state.
"""
import os

import numpy as np
from proteus import Context, Domain
from proteus import SpatialTools as st
from proteus.SpatialTools import Tank2D
from proteus.ctransportCoefficients import smoothedHeaviside
import proteus.TwoPhaseFlow.TwoPhaseFlowProblem as TpFlow

opts = Context.Options([
    ("final_time", 0.03, "Final time for simulation"),
    ("dt_output", 0.01, "Time interval to output solution"),
    ("cfl", 0.25, "Desired CFL restriction"),
    ("he", 0.08, "he relative to Length of domain in x"),
    ("genMesh", True, "generate the mesh on the fly"),
    ("left", "free_slip", "the x- side"),
    ("right", "free_slip", "the x+ side"),
    ("bottom", "free_slip", "the y- side"),
])

tank_dim = (3.22, 1.8)
domain = Domain.PlanarStraightLineGraphDomain()
tank = Tank2D(domain, tank_dim)

SEA = 0.5123          # the sea level of the hydrostatic outlet (a depth no node of the mesh sits on)


def set_side(side, kind):
    bc = tank.BC[side]
    b_or = {'x-': np.array([-1., 0., 0.]), 'x+': np.array([1., 0., 0.]), 'y-': np.array([0., -1., 0.])}[side]
    if kind == "free_slip":
        bc.setFreeSlip()
    elif kind == "no_slip":
        bc.setNoSlip()
    elif kind == "inlet":
        bc.setConstantInletVelocity(U=np.array([0.125, 0.0, 0.0]), ramp=0.0625, kk=1.0e-4, dd=1.0e-4, b_or=b_or)
    elif kind == "pressure_outlet":
        bc.setConstantOutletPressure(p=6000.0, rho=1000.0, g=np.array([0.0, -10.0, 0.0]), kk=1.0e-4, dd=1.0e-4,
                                     b_or=b_or)
    elif kind == "hydrostatic":
        bc.setHydrostaticPressureOutletWithDepth(seaLevel=SEA, rhoUp=1.205, rhoDown=998.2,
                                                 g=np.array([0.0, -9.8, 0.0]), refLevel=1.8, smoothing=1.0e-9,
                                                 orientation=b_or)
    else:
        raise ValueError(kind)


tank.BC['y+'].setAtmosphere()
set_side('y-', opts.bottom)
set_side('x+', opts.right)
set_side('x-', opts.left)

he = tank_dim[0] * opts.he
domain.MeshOptions.he = he
st.assembleDomain(domain)
domain.MeshOptions.triangleOptions = "VApq30Dena%8.8f" % ((he**2) / 2.0,)
domain.polyfile = os.path.dirname(os.path.abspath(__file__)) + "/" + "meshDambreak"
domain.MeshOptions.triangleFlag = 0
domain.MeshOptions.genMesh = opts.genMesh
if opts.genMesh:
    domain.writePoly("meshDambreak")


class zero(object):
    def uOfXT(self, x, t):
        return 0.0


waterLine_y = 0.6
waterLine_x = 1.2
myTpFlowProblem = TpFlow.TwoPhaseFlowProblem()
myTpFlowProblem.domain = domain
myTpFlowProblem.outputStepping.final_time = opts.final_time
myTpFlowProblem.outputStepping.dt_output = opts.dt_output
myTpFlowProblem.outputStepping.systemStepExact = True
myTpFlowProblem.SystemPhysics.setDefaults()
myTpFlowProblem.SystemPhysics.useDefaultModels(flowModel=0, interfaceModel=0)
myTpFlowProblem.SystemNumerics.cfl = opts.cfl
myTpFlowProblem.SystemNumerics.useSuperlu = True


class phi_init(object):
    def uOfXT(self, x, t):
        dx, dy = x[0] - waterLine_x, x[1] - waterLine_y
        if dx < 0 and dy < 0:
            return max(dx, dy)
        if dx > 0 and dy > 0:
            return np.hypot(dx, dy)
        return max(dx, dy)


class vof_init(object):
    def uOfXT(self, x, t):
        return smoothedHeaviside(1.5 * he, phi_init().uOfXT(x, t))


m = myTpFlowProblem.SystemPhysics.modelDict
m['flow'].p.initialConditions['p'] = zero()
m['flow'].p.initialConditions['u'] = zero()
m['flow'].p.initialConditions['v'] = zero()
m['vof'].p.initialConditions['vof'] = vof_init()
m['ncls'].p.initialConditions['phi'] = phi_init()
m['rdls'].p.initialConditions['phid'] = phi_init()
m['mcorr'].p.initialConditions['phiCorr'] = zero()
myTpFlowProblem.SystemPhysics.gravity = np.array([0.0, -9.8, 0.0])
m['flow'].n.ShockCapturingOptions.shockCapturingFactor = 0.5
m['flow'].p.coefficients.useVF = 1.0
m['flow'].p.coefficients.eb_penalty_constant = 1e6
