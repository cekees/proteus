"""
A class hierarchy for subgrid error estimation methods (multiscale methods)

.. inheritance-diagram:: proteus.SubgridError
   :parts: 1
"""
import numpy
from . import csubgridError
from . import FemTools
from .Profiling import logEvent


def _c_char_flag(stabFlag):
    """The csubgridError tau kernels take a C char ('1' or '2'); Python 3 must pass its code."""
    if isinstance(stabFlag, (str, bytes)):
        assert len(stabFlag) == 1, "stabFlag must be a single character, got %r" % (stabFlag,)
        return ord(stabFlag)
    return int(stabFlag)


class SGE_base(object):
    def __init__(self,coefficients,nd,lag=False,trackSubScales=False):
        self.nc = coefficients.nc
        self.nd = nd
        self.components=list(range(self.nc))
        self.lag=lag
        self.lagRequested=lag
        self.coefficients=coefficients
        self.trackSubScales = trackSubScales
        self.usesGradientStabilization = False
    def state(self):
        """Nothing to carry beyond the solution (the state contract, see TimeIntegration.TI_base.state)."""
        return None

    def set_state(self, state):
        """Restore what ``state()`` returned; see TimeIntegration.TI_base.state."""
        pass

    def _diagonalDiffusion(self,a):
        """True if the diffusion tensor ``a`` (q[('a',ci,ci)]) holds only its diagonal, nd entries
        per quadrature point: the layout the *_sd kernels index. Coefficients that use sparse
        diffusion without declaring a diagonal layout (Stokes) get Transport's full layout, nd*nd
        entries per point, which is the dense one."""
        return self.coefficients.sd and a.shape[-1] == self.nd and a.size == a.shape[0]*a.shape[1]*self.nd

    def initializeElementQuadrature(self,mesh,t,cq):
        self.mesh=mesh
        self.tau=[]
        self.tau_last=[]
        for ci in range(self.nc):
            if self.lag:
                self.tau_last.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
            else:
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
            for cj in range(self.nc):
                if ('df',ci,cj) in cq:
                    cq[('df_sge',ci,cj)]=cq[('df',ci,cj)]
                if ('dH',ci,cj) in cq:
                    cq[('dH_sge',ci,cj)]=cq[('dH',ci,cj)]
                if ('dm',ci,cj) in cq:
                    cq[('dm_sge',ci,cj)]=cq[('dm',ci,cj)]
                if ('dmt',ci,cj) in cq:
                    cq[('dmt_sge',ci,cj)]=cq[('dmt',ci,cj)]
        for ci,ckDict in self.coefficients.diffusion.items():
            for ck,cjDict in ckDict.items():
                cq[('grad(phi)_sge',ck)]=cq[('grad(phi)',ck)]
                for cj in list(cjDict.keys()):
                    cq[('dphi_sge',ck,cj)]=cq[('dphi',ck,cj)]
                    cq[('da_sge',ci,ck,cj)]=cq[('da',ci,ck,cj)]
    def initializeTimeIntegration(self,timeIntegration):
        """
        allow for connection with time integration method if tracking subscales
        """
        pass
    def calculateSubgridError(self,q):
        pass
    def updateSubgridErrorHistory(self,initializationPhase=False):
        if self.lag:
            for ci in range(self.nc):
                self.tau_last[ci][:] = self.tau[ci]
    def accumulateSubgridMassHistory(self,q):
        """
        incorporate subgrid scale mass accumulation
        \\delta m^{n}/\\delta t^{n+1}
        """
        pass
class LaggedSGEState(object):
    """state()/set_state() for the subgrid errors that lag: ``tau_last`` (where the class has it) and every ``*_sge``
    quadrature array that is its own copy of the live coefficient (initializeElementQuadrature deep-copies them when
    ``lag`` and updateSubgridErrorHistory refreshes them once per step). A hot start spins up with the history
    taken from the restart solution, so the first step after it would stabilise with a different tau than the run it
    continues (C14 note, section 3.2 rows 10-11). None when not lagging: the ``_sge`` arrays are then the live ones.
    List ``tau_last`` and the arrays are written back in place, other holders keep seeing them."""

    def _lagged_arrays(self):
        out = {}
        cq = getattr(self, "cq", None) or {}
        for key in sorted(cq, key=repr):
            if isinstance(key, tuple) and isinstance(key[0], str) and key[0].endswith("_sge") \
               and not numpy.shares_memory(cq[key], cq.get((key[0][:-4],) + key[1:], ())):
                out["sge_%r" % (key,)] = cq[key]
        for ci, tau in enumerate(getattr(self, "tau_last", None) or []):
            out["tau_last_%d" % ci] = tau
        return out

    def state(self):
        if not self.lag:
            return None
        return {name: numpy.array(a, copy=True) for name, a in self._lagged_arrays().items()}

    def set_state(self, state):
        if not self.lag or not state:
            return
        arrays = self._lagged_arrays()
        for name, a in arrays.items():
            a[...] = state[name]


class Advection_ASGS(SGE_base):
    def __init__(self,coefficients,nd,stabFlag='1',lag=False):
        SGE_base.__init__(self,coefficients,nd,lag)
        self.stabilizationFlag = _c_char_flag(stabFlag)
    def initializeElementQuadrature(self,mesh,t,cq):
        import copy
        self.mesh=mesh
        self.tau=[]
        self.tau_last=[]
        self.df_last={}
        self.cq=cq
        for ci in range(self.nc):
            if self.lag:
                self.tau_last.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                if ('df',ci,ci) in cq:
                    self.df_last = copy.deepcopy(cq[('df',ci,ci)])
                    cq[('df_sge',ci,ci)] = self.df_last
            else:
                if ('df',ci,ci) in cq:
                    cq[('df_sge',ci,ci)] = cq[('df',ci,ci)]
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
    def updateSubgridErrorHistory(self,initializationPhase=False):
        if self.lag:
            for ci in range(self.nc):
                self.tau_last[ci][:] = self.tau[ci]
                self.df_last[:] = self.cq[('df',ci,ci)]
    def calculateSubgridError(self,q):
        for ci in range(self.nc):
            csubgridError.calculateSubgridError_A_tau(self.stabilizationFlag,
                                                      self.mesh.elementDiametersArray,
                                                      q[('dmt',ci,ci)],
                                                      q[('df',ci,ci)],
                                                      q[('cfl',ci)],
                                                      self.tau[ci])
            if self.lag:
                tau=self.tau_last[ci]
            else:
                tau=self.tau[ci]
            for cj in range(self.nc):
                if ('dpdeResidual',ci,cj) in q:
                    csubgridError.calculateSubgridError_tauRes(tau,
                                                               q[('pdeResidual',ci)],
                                                               q[('dpdeResidual',ci,cj)],
                                                               q[('subgridError',ci)],
                                                               q[('dsubgridError',ci,cj)])

class AdvectionDiffusionReaction_ASGS(LaggedSGEState, SGE_base):
    def __init__(self,coefficients,nd,stabFlag='1',lag=False,metric="reference"):
        """``metric`` is the element metric of the tau (:data:`METRICS`): ``equilateral`` hands the tau kernel
        ``R inverse(J)`` instead of ``inverse(J)`` (see :func:`metric_inverse_j`)."""
        SGE_base.__init__(self,coefficients,nd,lag)
        self.stabilizationFlag = _c_char_flag(stabFlag)
        self.metric=check_metric(metric)
    def initializeElementQuadrature(self,mesh,t,cq):
        import copy
        self.mesh=mesh
        self.tau=[]
        self.tau_last=[]
        self.cq=cq
        for ci in range(self.nc):
            if self.lag:
                self.tau_last.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                if ('df',ci,ci) in cq:
                    cq[('df_sge',ci,ci)] = copy.deepcopy(cq[('df',ci,ci)])
                if ('dm',ci,ci) in cq:
                    cq[('dm_sge',ci,ci)] = copy.deepcopy(cq[('dm',ci,ci)])
                if ('dmt',ci,ci) in cq:
                    cq[('dmt_sge',ci,ci)] = copy.deepcopy(cq[('dmt',ci,ci)])
            else:
                if ('df',ci,ci) in cq:
                    cq[('df_sge',ci,ci)] = cq[('df',ci,ci)]
                if ('dm',ci,ci) in cq:
                    cq[('dm_sge',ci,ci)] = cq[('dm',ci,ci)]
                if ('dmt',ci,ci) in cq:
                    cq[('dmt_sge',ci,ci)] = cq[('dmt',ci,ci)]
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))

        for ci,ckDict in self.coefficients.diffusion.items():
            if self.lag:#mwf looks like this was missing if lag May 7 09
                for ck,cjDict in ckDict.items():
                    cq[('grad(phi)_sge',ck)]=copy.deepcopy(cq[('grad(phi)',ck)])
                    for cj in list(cjDict.keys()):
                        cq[('dphi_sge',ck,cj)]=copy.deepcopy(cq[('dphi',ck,cj)])
                        cq[('da_sge',ci,ck,cj)]=copy.deepcopy(cq[('da',ci,ck,cj)])
            else:
                for ck,cjDict in ckDict.items():
                    cq[('grad(phi)_sge',ck)]=cq[('grad(phi)',ck)]
                    for cj in list(cjDict.keys()):
                        cq[('dphi_sge',ck,cj)]=cq[('dphi',ck,cj)]
                        cq[('da_sge',ci,ck,cj)]=cq[('da',ci,ck,cj)]

    def updateSubgridErrorHistory(self,initializationPhase=False):
        if self.lag:
            for ci in range(self.nc):
                self.tau_last[ci][:] = self.tau[ci]
                #mwf should these be deep copies?
                self.cq[('df_sge',ci,ci)][:] = self.cq[('df',ci,ci)]
                self.cq[('dm_sge',ci,ci)][:] = self.cq[('dm',ci,ci)]
            for ci,ckDict in self.coefficients.diffusion.items():
                for ck,cjDict in ckDict.items():
                    self.cq[('grad(phi)_sge',ck)][:]=self.cq[('grad(phi)',ck)]
                    for cj in list(cjDict.keys()):
                        self.cq[('dphi_sge',ck,cj)][:]=0.0 #grad(phi) will be a constant when lagged so dphi=0 not 1
                        self.cq[('da_sge',ci,ck,cj)][:]=self.cq[('da',ci,ck,cj)]
    def calculateSubgridError(self,q):
        oldTau=False#True #mwf oldTau not working with sd!
        inverseJ=metric_inverse_j(q['inverse(J)'],self.metric)
        for ci in range(self.nc):
            if oldTau:
                if self.coefficients.sd:
                    csubgridError.calculateSubgridError_ADR_tau_sd(self.stabilizationFlag,
                                                                   self.coefficients.sdInfo[(ci,ci)][0],self.coefficients.sdInfo[(ci,ci)][1],
                                                                   self.mesh.elementDiametersArray,
                                                                   q[('dmt',ci,ci)],
                                                                   q[('df',ci,ci)],
                                                                   q[('a',ci,ci)],
                                                                   q[('da',ci,ci,ci)],
                                                                   q[('grad(phi)',ci)],
                                                                   q[('dphi',ci,ci)],
                                                                   q[('dr',ci,ci)],
                                                                   q[('pe',ci)],
                                                                   q[('cfl',ci)],
                                                                   self.tau[ci])
                else:
                    csubgridError.calculateSubgridError_ADR_tau(self.stabilizationFlag,
                                                                self.mesh.elementDiametersArray,
                                                                q[('dmt',ci,ci)],
                                                                q[('df',ci,ci)],
                                                                q[('a',ci,ci)],
                                                                q[('da',ci,ci,ci)],
                                                                q[('grad(phi)',ci)],
                                                                q[('dphi',ci,ci)],
                                                                q[('dr',ci,ci)],
                                                                q[('pe',ci)],
                                                                q[('cfl',ci)],
                                                                self.tau[ci])
            else:
                if self.coefficients.sd:
                    csubgridError.calculateSubgridError_ADR_generic_tau_sd(self.coefficients.sdInfo[(ci,ci)][0],self.coefficients.sdInfo[(ci,ci)][1],
                                                                           inverseJ,
                                                                           q[('dmt',ci,ci)],
                                                                           q[('df',ci,ci)],
                                                                           q[('a',ci,ci)],
                                                                           q[('da',ci,ci,ci)],
                                                                           q[('grad(phi)',ci)],
                                                                           q[('dphi',ci,ci)],
                                                                           q[('dr',ci,ci)],
                                                                           q[('pe',ci)],
                                                                           q[('cfl',ci)],
                                                                           self.tau[ci])
                else:
                    csubgridError.calculateSubgridError_ADR_generic_tau(inverseJ,
                                                                        q[('dmt',ci,ci)],
                                                                        q[('df',ci,ci)],
                                                                        q[('a',ci,ci)],
                                                                        q[('da',ci,ci,ci)],
                                                                        q[('grad(phi)',ci)],
                                                                        q[('dphi',ci,ci)],
                                                                        q[('dr',ci,ci)],
                                                                        q[('pe',ci)],
                                                                        q[('cfl',ci)],
                                                                        self.tau[ci])
            if self.lag:
                tau=self.tau_last[ci]
            else:
                tau=self.tau[ci]
            for cj in range(self.nc):
                if ('dpdeResidual',ci,cj) in q:
                    csubgridError.calculateSubgridError_tauRes(tau,
                                                               q[('pdeResidual',ci)],
                                                               q[('dpdeResidual',ci,cj)],
                                                               q[('subgridError',ci)],
                                                               q[('dsubgridError',ci,cj)])
#             print "tau",tau
#             print "pdeResidual",q[('pdeResidual',ci)]
#             print "dpdeResidual",q[('dpdeResidual',ci,ci)]
#             print "subgrid error",q[('subgridError',ci)]
#             print "dsubgrid error",q[('dsubgridError',ci,ci)]
class HamiltonJacobi_ASGS(LaggedSGEState, SGE_base):
    def __init__(self,coefficients,nd,stabFlag='1',lag=False):
        SGE_base.__init__(self,coefficients,nd,lag)
        self.stabilizationFlag = _c_char_flag(stabFlag)
    def initializeElementQuadrature(self,mesh,t,cq):
        import copy
        self.cq=cq
        self.mesh=mesh
        self.tau={}
        for ci in range(self.nc):
            self.tau[ci]=numpy.zeros(cq[('u',ci)].shape,'d')
            if self.lag:
                cq[('dH_sge',ci,ci)]=copy.deepcopy(cq[('dH',ci,ci)])
            else:
                cq[('dH_sge',ci,ci)]=cq[('dH',ci,ci)]
    def calculateSubgridError(self,q):
        for ci in range(self.nc):
            csubgridError.calculateSubgridError_HJ_tau(self.stabilizationFlag,
                                                       self.mesh.elementDiametersArray,
                                                       q[('dmt',ci,ci)],
                                                       q[('dH_sge',ci,ci)],
                                                       q[('cfl',ci)],
                                                       self.tau[ci])
            csubgridError.calculateSubgridError_tauRes(self.tau[ci],
                                                       q[('pdeResidual',ci)],
                                                       q[('dpdeResidual',ci,ci)],
                                                       q[('subgridError',ci)],
                                                       q[('dsubgridError',ci,ci)])
    def updateSubgridErrorHistory(self,initializationPhase=False):
        if self.lag:
            for ci in range(self.nc):
                self.cq[('dH_sge',ci,ci)][:]= self.cq[('dH',ci,ci)]

class HamiltonJacobiDiffusionReaction_ASGS(LaggedSGEState, SGE_base):
    def __init__(self,coefficients,nd,stabFlag='1',lag=False):
        SGE_base.__init__(self,coefficients,nd,lag)
        self.stabilizationFlag = _c_char_flag(stabFlag)
    def initializeElementQuadrature(self,mesh,t,cq):
        import copy
        self.mesh=mesh
        self.tau=[]
        self.tau_last=[]
        self.cq=cq
        for ci in range(self.nc):
            if self.lag:
                self.tau_last.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                if ('dH',ci,ci) in cq:
                    cq[('dH_sge',ci,ci)] = copy.deepcopy(cq[('dH',ci,ci)])
                if ('dm',ci,ci) in cq:
                    cq[('dm_sge',ci,ci)] = copy.deepcopy(cq[('dm',ci,ci)])
                if ('dmt',ci,ci) in cq:
                    cq[('dmt_sge',ci,ci)] = copy.deepcopy(cq[('dmt',ci,ci)])
            else:
                if ('dH',ci,ci) in cq:
                    cq[('dH_sge',ci,ci)] = cq[('dH',ci,ci)]
                if ('dm',ci,ci) in cq:
                    cq[('dm_sge',ci,ci)] = cq[('dm',ci,ci)]
                if ('dmt',ci,ci) in cq:
                    cq[('dmt_sge',ci,ci)] = cq[('dmt',ci,ci)]
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))

        for ci,ckDict in self.coefficients.diffusion.items():
            if self.lag:#mwf looks like this was missing if lag May 7 09
                for ck,cjDict in ckDict.items():
                    cq[('grad(phi)_sge',ck)]=copy.deepcopy(cq[('grad(phi)',ck)])
                    for cj in list(cjDict.keys()):
                        cq[('dphi_sge',ck,cj)]=copy.deepcopy(cq[('dphi',ck,cj)])
                        cq[('da_sge',ci,ck,cj)]=copy.deepcopy(cq[('da',ci,ck,cj)])
            else:
                for ck,cjDict in ckDict.items():
                    cq[('grad(phi)_sge',ck)]=cq[('grad(phi)',ck)]
                    for cj in list(cjDict.keys()):
                        cq[('dphi_sge',ck,cj)]=cq[('dphi',ck,cj)]
                        cq[('da_sge',ci,ck,cj)]=cq[('da',ci,ck,cj)]

    def updateSubgridErrorHistory(self,initializationPhase=False):
        if self.lag:
            for ci in range(self.nc):
                self.tau_last[ci][:] = self.tau[ci]
                #mwf should these be deep copies?
                self.cq[('dH_sge',ci,ci)][:] = self.cq[('dH',ci,ci)]
                self.cq[('dm_sge',ci,ci)][:] = self.cq[('dm',ci,ci)]
            for ci,ckDict in self.coefficients.diffusion.items():
                for ck,cjDict in ckDict.items():
                    self.cq[('grad(phi)_sge',ck)][:]=self.cq[('grad(phi)',ck)]
                    for cj in list(cjDict.keys()):
                        self.cq[('dphi_sge',ck,cj)][:]=0.0 #grad(phi) will be a constant when lagged so dphi=0 not 1
                        self.cq[('da_sge',ci,ck,cj)][:]=self.cq[('da',ci,ck,cj)]

    def calculateSubgridError(self,q):
        oldTau=False#True #mwf oldTau not working with sd!
        for ci in range(self.nc):
            if oldTau:
                if self.coefficients.sd:
                    csubgridError.calculateSubgridError_ADR_tau_sd(self.stabilizationFlag,
                                                                   self.coefficients.sdInfo[(ci,ci)][0],self.coefficients.sdInfo[(ci,ci)][1],
                                                                   self.mesh.elementDiametersArray,
                                                                   q[('dmt',ci,ci)],
                                                                   q[('dH',ci,ci)],
                                                                   q[('a',ci,ci)],
                                                                   q[('da',ci,ci,ci)],
                                                                   q[('grad(phi)',ci)],
                                                                   q[('dphi',ci,ci)],
                                                                   q[('dr',ci,ci)],
                                                                   q[('pe',ci)],
                                                                   q[('cfl',ci)],
                                                                   self.tau[ci])
                else:
                    csubgridError.calculateSubgridError_ADR_tau(self.stabilizationFlag,
                                                                self.mesh.elementDiametersArray,
                                                                q[('dmt',ci,ci)],
                                                                q[('dH',ci,ci)],
                                                                q[('a',ci,ci)],
                                                                q[('da',ci,ci,ci)],
                                                                q[('grad(phi)',ci)],
                                                                q[('dphi',ci,ci)],
                                                                q[('dr',ci,ci)],
                                                                q[('pe',ci)],
                                                                q[('cfl',ci)],
                                                                self.tau[ci])
            else:
                if self.coefficients.sd:
                    csubgridError.calculateSubgridError_ADR_generic_tau_sd(self.coefficients.sdInfo[(ci,ci)][0],self.coefficients.sdInfo[(ci,ci)][1],
                                                                           q['inverse(J)'],
                                                                           q[('dmt',ci,ci)],
                                                                           q[('dH',ci,ci)],
                                                                           q[('a',ci,ci)],
                                                                           q[('da',ci,ci,ci)],
                                                                           q[('grad(phi)',ci)],
                                                                           q[('dphi',ci,ci)],
                                                                           q[('dr',ci,ci)],
                                                                           q[('pe',ci)],
                                                                           q[('cfl',ci)],
                                                                           self.tau[ci])
                else:
                    csubgridError.calculateSubgridError_ADR_generic_tau(q['inverse(J)'],
                                                                        q[('dmt',ci,ci)],
                                                                        q[('dH',ci,ci)],
                                                                        q[('a',ci,ci)],
                                                                        q[('da',ci,ci,ci)],
                                                                        q[('grad(phi)',ci)],
                                                                        q[('dphi',ci,ci)],
                                                                        q[('dr',ci,ci)],
                                                                        q[('pe',ci)],
                                                                        q[('cfl',ci)],
                                                                        self.tau[ci])
            if self.lag:
                tau=self.tau_last[ci]
            else:
                tau=self.tau[ci]
            for cj in range(self.nc):
                if ('dpdeResidual',ci,cj) in q:
                    csubgridError.calculateSubgridError_tauRes(tau,
                                                               q[('pdeResidual',ci)],
                                                               q[('dpdeResidual',ci,cj)],
                                                               q[('subgridError',ci)],
                                                               q[('dsubgridError',ci,cj)])

class HamiltonJacobi_ASGS_opt(SGE_base):
    def __init__(self,coefficients,nd,stabFlag='1',lag=False):
        SGE_base.__init__(self,coefficients,nd,lag)
        self.stabilizationFlag = _c_char_flag(stabFlag)
    def initializeElementQuadrature(self,mesh,t,cq):
        import copy
        self.cq=cq
        self.mesh=mesh
        self.tau=[]
        self.tau_last=[]
        for ci in range(self.nc):
            if self.lag:
                cq[('dH_sge',ci,ci)]=copy.deepcopy(cq[('dH',ci,ci)])
            else:
                cq[('dH_sge',ci,ci)]=cq[('dH',ci,ci)]
    def calculateSubgridError(self,q):
        pass
    def updateSubgridErrorHistory(self,initializationPhase=False):
        if self.lag:
            for ci in range(self.nc):
                self.cq[('dH_sge',ci,ci)][:]= self.cq[('dH',ci,ci)]
    def state(self):
        """The lagged dH_sge, the only history this class keeps; None when
        not lagging (dH_sge is then dH itself)."""
        if not self.lag:
            return None
        return {'dH_sge_%d' % ci: numpy.array(self.cq[('dH_sge',ci,ci)], copy=True)
                for ci in range(self.nc)}
    def set_state(self, state):
        for ci in range(self.nc):
            self.cq[('dH_sge',ci,ci)][:] = state['dH_sge_%d' % ci]

class StokesASGS_velocity(SGE_base):
    def __init__(self,coefficients,nd):
        SGE_base.__init__(self,coefficients,nd,lag=False)
        self.stabilizationFlag = '1'
        coefficients.stencil[0].add(0)
        if nd == 2:
            coefficients.stencil[1].add(2)
            coefficients.stencil[2].add(1)
        elif nd == 3:
            coefficients.stencil[1].add(2)
            coefficients.stencil[1].add(3)
            coefficients.stencil[2].add(1)
            coefficients.stencil[2].add(3)
            coefficients.stencil[3].add(1)
            coefficients.stencil[3].add(2)
    def calculateSubgridError(self,q):
        if self.nd == 2:
            if self._diagonalDiffusion(q[('a',1,1)]):
                csubgridError.calculateSubgridErrorStokes2D_GLS_velocity_sd(self.mesh.elementDiametersArray,
                                                                            q[('a',1,1)],
                                                                            q[('pdeResidual',1)],
                                                                            q[('dpdeResidual',1,0)],
                                                                            q[('dpdeResidual',1,1)],
                                                                            q[('pdeResidual',2)],
                                                                            q[('dpdeResidual',2,0)],
                                                                            q[('dpdeResidual',2,2)],
                                                                            q[('subgridError',1)],
                                                                            q[('dsubgridError',1,0)],
                                                                            q[('dsubgridError',1,1)],
                                                                            q[('subgridError',2)],
                                                                            q[('dsubgridError',2,0)],
                                                                            q[('dsubgridError',2,2)])
            else:
                csubgridError.calculateSubgridErrorStokes2D_GLS_velocity(self.mesh.elementDiametersArray,
                                                                         q[('a',1,1)],
                                                                         q[('pdeResidual',1)],
                                                                         q[('dpdeResidual',1,0)],
                                                                         q[('dpdeResidual',1,1)],
                                                                         q[('pdeResidual',2)],
                                                                         q[('dpdeResidual',2,0)],
                                                                         q[('dpdeResidual',2,2)],
                                                                         q[('subgridError',1)],
                                                                         q[('dsubgridError',1,0)],
                                                                         q[('dsubgridError',1,1)],
                                                                         q[('subgridError',2)],
                                                                         q[('dsubgridError',2,0)],
                                                                         q[('dsubgridError',2,2)])
        elif self.nd == 3:
            if self._diagonalDiffusion(q[('a',1,1)]):
                csubgridError.calculateSubgridErrorStokes3D_GLS_velocity_sd(self.mesh.elementDiametersArray,
                                                                            q[('a',1,1)],
                                                                            q[('pdeResidual',1)],
                                                                            q[('dpdeResidual',1,0)],
                                                                            q[('dpdeResidual',1,1)],
                                                                            q[('pdeResidual',2)],
                                                                            q[('dpdeResidual',2,0)],
                                                                            q[('dpdeResidual',2,2)],
                                                                            q[('pdeResidual',3)],
                                                                            q[('dpdeResidual',3,0)],
                                                                            q[('dpdeResidual',3,3)],
                                                                            q[('subgridError',1)],
                                                                            q[('dsubgridError',1,0)],
                                                                            q[('dsubgridError',1,1)],
                                                                            q[('subgridError',2)],
                                                                            q[('dsubgridError',2,0)],
                                                                            q[('dsubgridError',2,2)],
                                                                            q[('subgridError',3)],
                                                                            q[('dsubgridError',3,0)],
                                                                            q[('dsubgridError',3,3)])
            else:
                csubgridError.calculateSubgridErrorStokes3D_GLS_velocity(self.mesh.elementDiametersArray,
                                                                         q[('a',1,1)],
                                                                         q[('pdeResidual',1)],
                                                                         q[('dpdeResidual',1,0)],
                                                                         q[('dpdeResidual',1,1)],
                                                                         q[('pdeResidual',2)],
                                                                         q[('dpdeResidual',2,0)],
                                                                         q[('dpdeResidual',2,2)],
                                                                         q[('pdeResidual',3)],
                                                                         q[('dpdeResidual',3,0)],
                                                                         q[('dpdeResidual',3,3)],
                                                                         q[('subgridError',1)],
                                                                         q[('dsubgridError',1,0)],
                                                                         q[('dsubgridError',1,1)],
                                                                         q[('subgridError',2)],
                                                                         q[('dsubgridError',2,0)],
                                                                         q[('dsubgridError',2,2)],
                                                                         q[('subgridError',3)],
                                                                         q[('dsubgridError',3,0)],
                                                                         q[('dsubgridError',3,3)])
    def updateSubgridErrorHistory(self,initializationPhase=False):
        pass

#: The constants of the metric tau (``oldTau=False``): ``Ct`` weighs the time derivative, ``Cd`` the diffusion, ``epsilon``
#: the pressure tau (the porosity). They are the generator's ASGS template's (``experimental/adrh/vms.h``) and RANS2P's
#: ``Ct_sge``, ``Cd_sge``.
METRIC_TAU = {"Ct": 4.0, "Cd": 36.0, "epsilon": 1.0}

#: The element metric ``G = J^-T J^-1`` of the metric taus, as the ADR path computes it. ``reference``: ``J`` the Jacobian of the
#: map from the right reference simplex (vertices 0, e_1, ..., e_d), which is what ``inverse(J)`` holds and what every metric tau
#: of Proteus has always used; the right simplex is not equilateral, so a renumbering of an element's vertices (not a symmetry of
#: it) changes ``G`` and with it tau. ``equilateral``: ``J`` the Jacobian of the map from the unit-edge equilateral simplex,
#: ``J_eq^-1 = R J^-1`` (``R`` = :data:`EQUILATERAL_R`); a vertex permutation is then an orthogonal map of the reference element,
#: ``G`` does not change (to round-off), and an equilateral element of edge h has ``G h^2 = I``. The option reaches the ADR path
#: only (``AdvectionDiffusionReaction_ASGS`` and ``NavierStokesASGS_velocity_pressure`` with ``oldTau=False``); the mprans kernels
#: and ``CompKernel.h``'s ``calculateG`` keep the reference metric (C51 close-out; C53 round 2 finding 1).
METRICS = ("reference", "equilateral")

#: ``R`` of the unit-edge equilateral simplex: its columns are ``v_i - v_0``, for the vertices (0,0,0), (1,0,0), (1/2, sqrt(3)/2, 0),
#: (1/2, sqrt(3)/6, sqrt(6)/3) (the first ``d + 1``).
EQUILATERAL_R = {1: ((1.0,),),
                 2: ((1.0, 0.5), (0.0, 3.0**0.5/2.0)),
                 3: ((1.0, 0.5, 0.5), (0.0, 3.0**0.5/2.0, 3.0**0.5/6.0), (0.0, 0.0, 6.0**0.5/3.0))}


def check_metric(metric):
    """``metric`` if it is one of :data:`METRICS`; ValueError otherwise."""
    if metric not in METRICS:
        raise ValueError("metric %r is not one of %s" % (metric, ", ".join(METRICS)))
    return metric


def metric_inverse_j(inverse_j, metric="reference"):
    """The inverse Jacobian the metric tau reads: ``inverse_j`` itself (``reference``, the same array) or ``R inverse_j``
    (``equilateral``), (..., nd, nd)."""
    if check_metric(metric) == "reference":
        return inverse_j
    R = numpy.array(EQUILATERAL_R[inverse_j.shape[-1]])
    return numpy.ascontiguousarray(numpy.einsum("ik,...kj->...ij", R, inverse_j))


def metric_asgs_taus(v, rho, dmt, inverse_j, nu, Ct=None, Cd=None, epsilon=None, metric="reference"):
    """``(tau_v, tau_p, sqrt(a*ᵀ G a*))`` of the metric tau, vectorized over every quadrature point.

    With ``a* = rho v`` (``rho`` the momentum equations' mass coefficient ``dm``), ``G = J⁻ᵀ J⁻¹`` and ``nu`` the smallest
    diagonal entry of the momentum diffusion tensor,

        tau_v = 1/sqrt(Ct dmt² + a*ᵀ G a* + 1e-12 + Cd nu² G:G),    tau_p = 1/(epsilon tr(G) tau_v).

    ``v`` (…, nd) the velocity, ``rho``, ``dmt``, ``nu`` (…) the mass coefficient, its time derivative and the viscosity,
    ``inverse_j`` (…, nd, nd) the inverse of the element map's Jacobian. ``Ct``, ``Cd``, ``epsilon`` default to
    :data:`METRIC_TAU`; ``metric`` is one of :data:`METRICS`.
    """
    Ct, Cd, epsilon = (METRIC_TAU[k] if x is None else x for k, x in (("Ct", Ct), ("Cd", Cd), ("epsilon", epsilon)))
    inverse_j = metric_inverse_j(inverse_j, metric)
    G = numpy.einsum("...ki,...kj->...ij", inverse_j, inverse_j)
    a_star = rho[..., None] * v
    vGv = numpy.einsum("...i,...ij,...j->...", a_star, G, a_star)
    G_dd_G = numpy.einsum("...ij,...ij->...", G, G)
    tr_G = numpy.einsum("...ii->...", G)
    tau_v = 1.0 / numpy.sqrt(Ct * dmt * dmt + vGv + 1.0e-12 + Cd * nu * nu * G_dd_G)
    return tau_v, 1.0 / (epsilon * tr_G * tau_v), numpy.sqrt(vGv)


class NavierStokesASGS_velocity_pressure(SGE_base):
    def __init__(self,coefficients,nd,stabFlag='1',lag=False,delayLagSteps=5,hFactor=1.0,noPressureStabilization=False,
                 oldTau=True,metric="reference"):
        """``oldTau`` selects the stabilization parameters: True (the default, what the class always did) the
        element-size tau of ``calculateSubgridErrorNavierStokes2D_GLS_tau`` (``hFactor`` times the element diameter);
        False the metric tau of :func:`metric_asgs_taus` (G = J^-T J^-1; the tau of RANS2P's kernel and of the
        generator's ASGS template), which sees the element's shape and not only its diameter. Everything after tau
        (the residuals it multiplies, the lagging) is the same. ``metric`` (``reference`` or ``equilateral``, see
        :data:`METRICS`) is the element metric of the metric tau; it has no meaning for ``oldTau=True``."""
        self.oldTau=oldTau
        self.metric=check_metric(metric)
        self.noPressureStabilization=noPressureStabilization
        SGE_base.__init__(self,coefficients,nd,lag)
        self.stabilizationFlag = _c_char_flag(stabFlag)
        coefficients.stencil[0].add(0)
        self.nSteps=0
        self.delayLagSteps=delayLagSteps
        self.hFactor=hFactor
    def initializeElementQuadrature(self,mesh,t,cq):
        import copy
        self.mesh=mesh
        self.tau=[]
        self.tau_last=[]
        self.df_last={}
        self.cq=cq
        self.v_last = copy.deepcopy(cq[('f',0)])
        for ci in range(self.nc):
            if self.lag:
                self.tau_last.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
                for cj in range(self.nc):
                    if ('df',ci,cj) in cq:
                        if ci ==0:
                            cq[('df_sge',ci,cj)]=cq[('df',ci,cj)]
                        else:
                            #cek for incompressible form weshould just be able to use v_last
                            #cq[('df_sge',ci,cj)] = numpy.zeros(cq[('df',ci,cj)].shape,'d')
                            if ci == cj:
                                cq[('df_sge',ci,cj)] = self.v_last
                            else:
                                cq[('df_sge',ci,cj)] = numpy.zeros(cq[('df',ci,cj)].shape,'d')
            else:
                for cj in range(self.nc):
                    if ('df',ci,cj) in cq:
                        cq[('df_sge',ci,cj)]=cq[('df',ci,cj)]
                self.tau.append(numpy.zeros(cq[('u',ci)].shape,'d'))
        for ci,ckDict in self.coefficients.diffusion.items():
            for ck,cjDict in ckDict.items():
                cq[('grad(phi)_sge',ck)]=cq[('grad(phi)',ck)]
                for cj in list(cjDict.keys()):
                    cq[('dphi_sge',ck,cj)]=cq[('dphi',ck,cj)]
                    cq[('da_sge',ci,ck,cj)]=cq[('da',ci,ck,cj)]
        for ci,cjDict in self.coefficients.hamiltonian.items():
            for cj in cjDict:
                cq[('dH_sge',ci,cj)]=cq[('dH',ci,cj)]
        if self.lag:
            if self._diagonalDiffusion(cq[('a',1,1)]):
                csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau_sd(self.hFactor,
                                                                             self.mesh.elementDiametersArray,
                                                                             cq[('dmt',1,1)],
                                                                             cq[('dm',1,1)],
                                                                             cq[('f',0)],
                                                                             cq[('a',1,1)],
                                                                             self.tau[0],
                                                                             self.tau[1],
                                                                             cq[('cfl',0)])
            else:
                csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau(self.hFactor,
                                                                          self.mesh.elementDiametersArray,
                                                                          cq[('dmt',1,1)],
                                                                          cq[('dm',1,1)],
                                                                          cq[('f',0)],
                                                                          cq[('a',1,1)],
                                                                          self.tau[0],
                                                                          self.tau[1],
                                                                          cq[('cfl',0)])
            self.v_last[:]=self.cq[('f',0)]
    def updateSubgridErrorHistory(self,initializationPhase=False):
        self.nSteps+=1
        if self.lag:
            for ci in range(self.nc):
                self.tau_last[ci][:] = self.tau[ci]
                self.v_last[:]=self.cq[('f',0)]
#cek for incompressible form we can just use v_last
#                 for cj in range(self.nc):
#                     if self.cq.has_key(('df',ci,cj)):
#                         if ci != 0:
#                             self.cq[('df_sge',ci,cj)][:] = self.cq[('df',ci,cj)]
    def _metricTau(self,q,v):
        """tau_v, tau_p and the cfl number of the metric tau (``oldTau=False``), at every quadrature point."""
        nd=self.nd
        a=q[('a',1,1)]
        if self._diagonalDiffusion(a) or a.shape[-1] == nd:
            diagonal = a
        elif a.shape[-1] == nd*nd:
            diagonal = a[...,[I*nd+I for I in range(nd)]]
        else:
            rowptr,colind=self.coefficients.sdInfo[(1,1)]
            diagonal = a[...,[m for I in range(nd) for m in range(rowptr[I],rowptr[I+1]) if colind[m]==I]]
        self.tau[0][...],self.tau[1][...],q[('cfl',0)][...]=metric_asgs_taus(
            v,q[('dm',1,1)],q[('dmt',1,1)],q['inverse(J)'],diagonal.min(axis=-1),metric=self.metric)
    def calculateSubgridError(self,q):
        from . import LinearAlgebraTools
        oldTau=self.oldTau
        if self.nd == 2:
            if self.lag and self.nSteps < self.delayLagSteps:
                v = q[('f',0)]
            elif self.lag:
                v = self.v_last
            else:
                v = q[('f',0)]
            if oldTau:
                if self._diagonalDiffusion(q[('a',1,1)]):
                    csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau_sd(self.hFactor,
                                                                                 self.mesh.elementDiametersArray,
                                                                                 q[('dmt',1,1)],
                                                                                 q[('dm',1,1)],
                                                                                 v,
                                                                                 q[('a',1,1)],
                                                                                 self.tau[0],
                                                                                 self.tau[1],
                                                                                 q[('cfl',0)])
                else:
                    csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau(self.hFactor,
                                                                              self.mesh.elementDiametersArray,
                                                                              q[('dmt',1,1)],
                                                                              q[('dm',1,1)],
                                                                              v,
                                                                              q[('a',1,1)],
                                                                              self.tau[0],
                                                                              self.tau[1],
                                                                              q[('cfl',0)])
            else:
                self._metricTau(q,v)
            tau0=self.tau[0]
            tau1=self.tau[1]
            csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tauRes(tau0,
                                                                         tau1,
                                                                         q[('pdeResidual',0)],
                                                                         q[('dpdeResidual',0,1)],
                                                                         q[('dpdeResidual',0,2)],
                                                                         q[('pdeResidual',1)],
                                                                         q[('dpdeResidual',1,0)],
                                                                         q[('dpdeResidual',1,1)],
                                                                         q[('dpdeResidual',1,2)],
                                                                         q[('pdeResidual',2)],
                                                                         q[('dpdeResidual',2,0)],
                                                                         q[('dpdeResidual',2,1)],
                                                                         q[('dpdeResidual',2,2)],
                                                                         q[('subgridError',0)],
                                                                         q[('dsubgridError',0,1)],
                                                                         q[('dsubgridError',0,2)],
                                                                         q[('subgridError',1)],
                                                                         q[('dsubgridError',1,0)],
                                                                         q[('dsubgridError',1,1)],
                                                                         q[('dsubgridError',1,2)],
                                                                         q[('subgridError',2)],
                                                                         q[('dsubgridError',2,0)],
                                                                         q[('dsubgridError',2,1)],
                                                                         q[('dsubgridError',2,2)])
            if self.noPressureStabilization:
                q[('subgridError',0)][:]=0.0
                q[('dsubgridError',0,1)][:]=0.0
                q[('dsubgridError',0,2)][:]=0.0
        elif self.nd == 3:
            if self.lag and self.nSteps < self.delayLagSteps:
                v = q[('f',0)]
            elif self.lag:
                v = self.v_last
            else:
                v = q[('f',0)]
            if oldTau:
                if self._diagonalDiffusion(q[('a',1,1)]):
                    csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau_sd(self.hFactor,
                                                                                 self.mesh.elementDiametersArray,
                                                                                 q[('dmt',1,1)],
                                                                                 q[('dm',1,1)],
                                                                                 v,
                                                                                 q[('a',1,1)],
                                                                                 self.tau[0],
                                                                                 self.tau[1],
                                                                                 q[('cfl',0)])
                else:
                    csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau(self.hFactor,
                                                                              self.mesh.elementDiametersArray,
                                                                              q[('dmt',1,1)],
                                                                              q[('dm',1,1)],
                                                                              v,
                                                                              q[('a',1,1)],
                                                                              self.tau[0],
                                                                              self.tau[1],
                                                                              q[('cfl',0)])
            else:
                self._metricTau(q,v)
            tau0=self.tau[0]
            tau1=self.tau[1]
            csubgridError.calculateSubgridErrorNavierStokes3D_GLS_tauRes(tau0,
                                                                         tau1,
                                                                         q[('pdeResidual',0)],
                                                                         q[('dpdeResidual',0,1)],
                                                                         q[('dpdeResidual',0,2)],
                                                                         q[('dpdeResidual',0,3)],
                                                                         q[('pdeResidual',1)],
                                                                         q[('dpdeResidual',1,0)],
                                                                         q[('dpdeResidual',1,1)],
                                                                         q[('dpdeResidual',1,2)],
                                                                         q[('dpdeResidual',1,3)],
                                                                         q[('pdeResidual',2)],
                                                                         q[('dpdeResidual',2,0)],
                                                                         q[('dpdeResidual',2,1)],
                                                                         q[('dpdeResidual',2,2)],
                                                                         q[('dpdeResidual',2,3)],
                                                                         q[('pdeResidual',3)],
                                                                         q[('dpdeResidual',3,0)],
                                                                         q[('dpdeResidual',3,1)],
                                                                         q[('dpdeResidual',3,2)],
                                                                         q[('dpdeResidual',3,3)],
                                                                         q[('subgridError',0)],
                                                                         q[('dsubgridError',0,1)],
                                                                         q[('dsubgridError',0,2)],
                                                                         q[('dsubgridError',0,3)],
                                                                         q[('subgridError',1)],
                                                                         q[('dsubgridError',1,0)],
                                                                         q[('dsubgridError',1,1)],
                                                                         q[('dsubgridError',1,2)],
                                                                         q[('dsubgridError',1,3)],
                                                                         q[('subgridError',2)],
                                                                         q[('dsubgridError',2,0)],
                                                                         q[('dsubgridError',2,1)],
                                                                         q[('dsubgridError',2,2)],
                                                                         q[('dsubgridError',2,3)],
                                                                         q[('subgridError',3)],
                                                                         q[('dsubgridError',3,0)],
                                                                         q[('dsubgridError',3,1)],
                                                                         q[('dsubgridError',3,2)],
                                                                         q[('dsubgridError',3,3)])
            if self.noPressureStabilization:
                q[('subgridError',0)][:]=0.0
                q[('dsubgridError',0,1)][:]=0.0
                q[('dsubgridError',0,2)][:]=0.0
                q[('dsubgridError',0,3)][:]=0.0
        for ci in range(self.nd):
            q[('cfl',ci+1)][:] = q[('cfl',0)]

#mwf orig
#         if self.nd == 2:
#             if self.coefficients.sd:
#                 csubgridError.calculateSubgridErrorNavierStokes2D_generic_withBodyForce_tau_sd(q['inverse(J)'],
#                                                                                                q[('dmt',1,1)],
#                                                                                                q[('dm',1,1)],
#                                                                                                q[('df',1,1)],
#                                                                                                q[('a',1,1)],
#                                                                                                q[('dr',1,1)],
#                                                                                                self.tau[0],
#                                                                                                self.tau[1],
#                                                                                                q[('cfl',0)])
#             else:
#                 csubgridError.calculateSubgridErrorNavierStokes2D_generic_withBodyForce_tau(q['inverse(J)'],
#                                                                                             q[('dmt',1,1)],
#                                                                                             q[('dm',1,1)],
#                                                                                             q[('df',1,1)],
#                                                                                             q[('a',1,1)],
#                                                                                             q[('dr',1,1)],
#                                                                                             self.tau[0],
#                                                                                             self.tau[1],
#                                                                                             q[('cfl',0)])
#             if self.lag:#TODO: make sure up to date with delaySteps flag
#                 tau0=self.tau_last[0]
#                 tau1=self.tau_last[1]
#             else:
#                 tau0=self.tau[0]
#                 tau1=self.tau[1]
#             csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tauRes(tau0,
#                                                                          tau1,
#                                                                          q[('pdeResidual',0)],
#                                                                          q[('dpdeResidual',0,1)],
#                                                                          q[('dpdeResidual',0,2)],
#                                                                          q[('pdeResidual',1)],
#                                                                          q[('dpdeResidual',1,0)],
#                                                                          q[('dpdeResidual',1,1)],
#                                                                          q[('pdeResidual',2)],
#                                                                          q[('dpdeResidual',2,0)],
#                                                                          q[('dpdeResidual',2,2)],
#                                                                          q[('subgridError',0)],
#                                                                          q[('dsubgridError',0,1)],
#                                                                          q[('dsubgridError',0,2)],
#                                                                          q[('subgridError',1)],
#                                                                          q[('dsubgridError',1,0)],
#                                                                          q[('dsubgridError',1,1)],
#                                                                          q[('subgridError',2)],
#                                                                          q[('dsubgridError',2,0)],
#                                                                          q[('dsubgridError',2,2)])
#         elif self.nd == 3:
#             return NavierStokesASGS_velocity_pressure.calculateSubgridError(q)

class StokesASGS_velocity_pressure(SGE_base):
    def __init__(self,coefficients,nd):
        SGE_base.__init__(self,coefficients,nd,lag=False)
        coefficients.stencil[0].add(0)
        if nd == 2:
            coefficients.stencil[1].add(2)
            coefficients.stencil[2].add(1)
        elif nd == 3:
            coefficients.stencil[1].add(2)
            coefficients.stencil[1].add(3)
            coefficients.stencil[2].add(1)
            coefficients.stencil[2].add(3)
            coefficients.stencil[3].add(1)
            coefficients.stencil[3].add(3)
    def calculateSubgridError(self,q):
        if self.nd == 2:
            if self.coefficients.sd:
                csubgridError.calculateSubgridErrorStokes_GLS_tau_sd(self.mesh.elementDiametersArray,
                                                                     q[('dH',1,0)],
                                                                     q[('a',1,1)],
                                                                     self.tau[0],
                                                                     self.tau[1])
            else:
                csubgridError.calculateSubgridErrorStokes_GLS_tau(self.mesh.elementDiametersArray,
                                                                  q[('dH',1,0)],
                                                                  q[('a',1,1)],
                                                                  self.tau[0],
                                                                  self.tau[1])
            csubgridError.calculateSubgridErrorStokes2D_GLS_tauRes(self.tau[0],
                                                                   self.tau[1],
                                                                   q[('pdeResidual',0)],
                                                                   q[('dpdeResidual',0,1)],
                                                                   q[('dpdeResidual',0,2)],
                                                                   q[('pdeResidual',1)],
                                                                   q[('dpdeResidual',1,0)],
                                                                   q[('dpdeResidual',1,1)],
                                                                   q[('pdeResidual',2)],
                                                                   q[('dpdeResidual',2,0)],
                                                                   q[('dpdeResidual',2,2)],
                                                                   q[('subgridError',0)],
                                                                   q[('dsubgridError',0,1)],
                                                                   q[('dsubgridError',0,2)],
                                                                   q[('subgridError',1)],
                                                                   q[('dsubgridError',1,0)],
                                                                   q[('dsubgridError',1,1)],
                                                                   q[('subgridError',2)],
                                                                   q[('dsubgridError',2,0)],
                                                                   q[('dsubgridError',2,2)])
        elif self.nd == 3:
            if self.coefficients.sd:
                csubgridError.calculateSubgridErrorStokes_GLS_tau_sd(self.mesh.elementDiametersArray,
                                                                     q[('dH',1,0)],
                                                                     q[('a',1,1)],
                                                                     self.tau[0],
                                                                     self.tau[1])
            else:
                csubgridError.calculateSubgridErrorStokes_GLS_tau(self.mesh.elementDiametersArray,
                                                                  q[('dH',1,0)],
                                                                  q[('a',1,1)],
                                                                  self.tau[0],
                                                                  self.tau[1])
                self.tau[0][:] = 0.0
                csubgridError.calculateSubgridErrorStokes3D_GLS_tauRes(self.tau[0],
                                                                       self.tau[1],
                                                                       q[('pdeResidual',0)],
                                                                       q[('dpdeResidual',0,1)],
                                                                       q[('dpdeResidual',0,2)],
                                                                       q[('dpdeResidual',0,3)],
                                                                       q[('pdeResidual',1)],
                                                                       q[('dpdeResidual',1,0)],
                                                                       q[('dpdeResidual',1,1)],
                                                                       q[('pdeResidual',2)],
                                                                       q[('dpdeResidual',2,0)],
                                                                       q[('dpdeResidual',2,2)],
                                                                       q[('pdeResidual',3)],
                                                                       q[('dpdeResidual',3,0)],
                                                                       q[('dpdeResidual',3,3)],
                                                                       q[('subgridError',0)],
                                                                       q[('dsubgridError',0,1)],
                                                                       q[('dsubgridError',0,2)],
                                                                       q[('dsubgridError',0,3)],
                                                                       q[('subgridError',1)],
                                                                       q[('dsubgridError',1,0)],
                                                                       q[('dsubgridError',1,1)],
                                                                       q[('subgridError',2)],
                                                                       q[('dsubgridError',2,0)],
                                                                       q[('dsubgridError',2,2)],
                                                                       q[('subgridError',3)],
                                                                       q[('dsubgridError',3,0)],
                                                                       q[('dsubgridError',3,3)])

class ShallowWater_CFL(SGE_base):
    def __init__(self,coefficients,nd,g):
        SGE_base.__init__(self,coefficients,nd,lag=False)
        self.g=g
        self.nc=nd+1
        self.nd=nd
    def calculateSubgridError(self,q):
        if self.nd==1:
            csubgridError.calculateSubgridErrorShallowWater1D(self.g,
                                                              self.mesh.elementDiametersArray,
                                                              q[('u',0)],
                                                              q[('u',1)],
                                                              q[('cfl',0)],
                                                              q[('cfl',1)])
        if self.nd==2:
            csubgridError.calculateSubgridErrorShallowWater2D(self.g,
                                                              self.mesh.elementDiametersArray,
                                                              q[('u',0)],
                                                              q[('u',1)],
                                                              q[('u',2)],
                                                              q[('cfl',0)],
                                                              q[('cfl',1)],
                                                              q[('cfl',2)])

    #

    #
