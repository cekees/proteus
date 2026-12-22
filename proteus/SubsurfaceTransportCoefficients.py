"""
TransportCoefficients for flow and transport in porous media

.. inheritance-diagram:: proteus.SubsurfaceTransportCoefficients
   :parts: 1

"""
from math import *
from .TransportCoefficients import TC_base
import numpy
from .Profiling import logEvent
from proteus import FemTools
from proteus import Transport
from . import subsurfaceTransportFunctions as stfuncs

######################################################################
#Utility classes for dealing with common aspects of flow and transport
######################################################################

class BlockHeterogeneousCoefficients(object):
    """Basic data structures and functionality for keeping track of a
    block heterogeneity

    """
    def __init__(self,mesh):
        self.mesh = mesh
    def initializeMaterialTypes(self):
        """returns material type identifiers for mesh topology in tuple
        element,exterior_element_boundaries,element_boundaries

        note element_boundaries is nElementBoundaries_global x 2 and
        gives the element material property to the left and right of a
        global element boundary

        """
        elementMaterialTypes = self.mesh.elementMaterialTypes
        exteriorElementBoundaryTypes =  numpy.zeros((self.mesh.nExteriorElementBoundaries_global),'i')
        stfuncs.setExteriorElementBoundaryTypes(self.mesh.nExteriorElementBoundaries_global,
                                                self.mesh.exteriorElementBoundariesArray,
                                                self.mesh.elementBoundaryElementsArray,
                                                elementMaterialTypes,
                                                exteriorElementBoundaryTypes)
        elementBoundaryTypes = numpy.zeros((self.mesh.nElementBoundaries_global,2),'i')
        stfuncs.setElementBoundariesArray(self.mesh.nElementBoundaries_global,
                                          self.mesh.elementBoundaryElementsArray,
                                          self.mesh.elementMaterialTypes,
                                          elementBoundaryTypes)
        return elementMaterialTypes,exteriorElementBoundaryTypes,elementBoundaryTypes
##################################################
#Single-phase flow
##################################################
class SinglePhaseDarcyCoefficients(TC_base):
    """:math:`S_s h_t -\\deld ( K_i(x,t) \\grad h_i ) + r(x,t) = 0 i=1,nc`

    """
    def __init__(self,K_types,source_types,S_s_types=None,
                 nc=1,nd=2,
                 timeVaryingCoefficients=False,
                 materialValuesLocallyConstant=False):
        self.K_types = K_types
        self.source_types = source_types
        if S_s_types is None:
            self.S_s_types = {}
            for mat in list(self.K_types.keys()):
                self.S_s_types[mat] = lambda x,t: 0.0
        else:
            self.S_s_types = S_s_types
            assert timeVaryingCoefficients == True, "Transient Simulation (S_s > 0) requires timeVaryingCoefficients == True"
        self.nd = nd
        self.timeVaryingCoefficients=timeVaryingCoefficients
        self.materialValuesLocallyConstant = materialValuesLocallyConstant
        self.K_types_const=None
        self.source_types_const=None
        self.S_s_types_const=None
        if self.materialValuesLocallyConstant:
            self.K_types_const = {}; self.source_types_const= {}; self.S_s_types_const = {}
            x = numpy.zeros((3,),'d'); t0 = 0.0
            for mat in list(self.K_types.keys()):
                self.K_types_const[mat]     =self.K_types[mat](x,t0)
            for mat in list(self.source_types.keys()):
                self.source_types_const[mat]=self.source_types[mat](x,t0)
            for mat in list(self.S_s_types.keys()):
                self.S_s_types_const[mat]=self.S_s_types[mat](x,t0)
        #for matching shapes of quadrature arrays
        self.q_x_shape = None;  self.ebqe_x_shape=None
        self.ebq_global_x_shape=None;  self.ebq_shape=None
        mass = {}
        advection = {}
        diffusion = {}
        potential = {}
        reaction  = {}
        hamiltonian = {}
        for i in range(nc):
            diffusion[i] = {i : {i:'constant'}}
            reaction[i]  = {i : 'constant'}
            advection[i] = {i : 'constant'} #now include for gravity type terms
            potential[i] = {i : 'u'}
            mass[i] = {i : 'linear'}
        #end i
        sparseDiffusionTensors = {}
        for ci in range(nc):
            sparseDiffusionTensors[(ci,ci)]=(numpy.arange(start=0,stop=nd**2+1,step=nd,dtype='i'),
                                             numpy.array([list(range(nd)) for row in range(nd)],dtype='i'))
        TC_base.__init__(self,
                         nc,
                         mass,
                         advection,
                         diffusion,
                         potential,
                         reaction,
                         hamiltonian,
                         sparseDiffusionTensors = sparseDiffusionTensors,
                         useSparseDiffusion = True)


    def initializeMesh(self,mesh):
        self.elementMaterialTypes,self.exteriorElementBoundaryTypes,self.elementBoundaryTypes = BlockHeterogeneousCoefficients(mesh).initializeMaterialTypes()
        self.elementBoundariesArray = mesh.elementBoundariesArray
    def initializeElementQuadrature(self,t,cq):
        self.evaluateHeterogeneity_element(t,cq)
        self.q_x_shape = cq['x'].shape
    def initializeElementBoundaryQuadrature(self,t,cebq,cebq_global):
        self.evaluateHeterogeneity_globalElementBoundary(t,cebq_global)
        self.ebq_global_x_shape = cebq_global['x'].shape
        self.evaluateHeterogeneity_elementBoundary(t,cebq)
        self.ebq_x_shape = cebq['x'].shape
    def initializeGlobalExteriorElementBoundaryQuadrature(self,t,cebqe):
        self.evaluateHeterogeneity_exteriorElementBoundary(t,cebqe)
        self.ebqe_x_shape = cebqe['x'].shape
    def evaluateHeterogeneity_element(self,t,cq):
        if self.materialValuesLocallyConstant:
            x = numpy.zeros((3,),'d'); t0 = 0.0
            for mat in list(self.K_types.keys()):
                self.K_types_const[mat]     =self.K_types[mat](x,t0)
            for mat in list(self.source_types.keys()):
                self.source_types_const[mat]=self.source_types[mat](x,t0)
            for mat in list(self.S_s_types.keys()):
                self.S_s_types_const[mat]=self.S_s_types[mat](x,t0)

            for ci in range(self.nc):
                cq[('f',ci)].flat[:] = 0.0

                stfuncs.setScalarMaterialFunctionOverElements(self.elementMaterialTypes,
                                                              cq[('r',ci)],
                                                              self.source_types_const)
                cq[('r',ci)] *= -1.0
                #sparse matrix storage for tensors
                stfuncs.setVectorMaterialFunctionOverElements(self.elementMaterialTypes,
                                                              cq[('a',ci,ci)],
                                                              self.K_types_const)
                if ('dm',ci,ci) in cq:
                    stfuncs.setScalarMaterialFunctionOverElements(self.elementMaterialTypes,
                                                                  cq[('dm',ci,ci)],
                                                                  self.S_s_types_const)
                    cq[('m',ci)].flat[:] = cq[('u',ci)].flat
                    cq[('m',ci)] *= cq[('dm',ci,ci)]
        else:
            for ci in range(self.nc):
                cq[('f',ci)].flat[:] = 0.0

                stfuncs.evaluateScalarMaterialFunctionOverElements(t,self.elementMaterialTypes,
                                                                  cq['x'],
                                                                  cq[('r',ci)],
                                                                  self.source_types)
                cq[('r',ci)] *= -1.0
                #sparse matrix storage for tensors
                stfuncs.evaluateVectorMaterialFunctionOverElements(t,self.elementMaterialTypes,
                                                                   cq['x'],
                                                                   cq[('a',ci,ci)],
                                                                   self.K_types)

                if ('dm',ci,ci) in cq:
                    stfuncs.evaluateScalarMaterialFunctionOverElements(t,self.elementMaterialTypes,
                                                                       cq['x'],
                                                                       cq[('dm',ci,ci)],
                                                                       self.S_s_types)
                    cq[('m',ci)].flat[:] = cq[('u',ci)].flat
                    cq[('m',ci)] *= cq[('dm',ci,ci)]
    def evaluateHeterogeneity_elementBoundary(self,t,cebq):
        #use harmonic average for a, arith average for f
        if self.materialValuesLocallyConstant:
            x = numpy.zeros((3,),'d'); t0 = 0.0
            for mat in list(self.K_types.keys()):
                self.K_types_const[mat]     =self.K_types[mat](x,t0)
            for mat in list(self.source_types.keys()):
                self.source_types_const[mat]=self.source_types[mat](x,t0)
            for mat in list(self.S_s_types.keys()):
                self.S_s_types_const[mat]=self.S_s_types[mat](x,t0)
            for ci in range(self.nc):
                if ('f',ci) in cebq: cebq[('f',ci)].flat[:] = 0.0
                if ('r',ci) in cebq:
                    stfuncs.setScalarMaterialFunctionOverElementBoundaries_arithmeticAverage(self.elementBoundariesArray,
                                                                                             self.elementBoundaryTypes,
                                                                                             cebq[('r',ci)],
                                                                                             self.source_types_const)
                    cebq[('r',ci)] *= -1.0
                if ('a',ci,ci) in cebq:
                    stfuncs.setSparseTensorMaterialFunctionOverElementBoundaries_harmonicAverage(self.nd,
                                                                                                 self.elementBoundariesArray,
                                                                                                 self.elementBoundaryTypes,
                                                                                                 cebq[('a',ci,ci)],
                                                                                                 self.K_types_const)

                if ('dm',ci,ci) in cebq:
                    stfuncs.setScalarMaterialFunctionOverElementBoundaries_arithmeticAverage(self.elementBoundariesArray,
                                                                                             self.elementBoundaryTypes,
                                                                                             cebq[('dm',ci,ci)],
                                                                                             self.S_s_types_const)
                    cebq[('m',ci)].flat[:] = cebq[('u',ci)].flat
                    cebq[('m',ci)] *= cebq[('dm',ci,ci)]

        else:
            for ci in range(self.nc):
                if ('f',ci) in cebq: cebq[('f',ci)].fill(0.0)
                if ('r',ci) in cebq:
                    stfuncs.evaluateScalarMaterialFunctionOverElementBoundaries_arithmeticAverage(t,
                                                                                                  self.elementBoundariesArray,
                                                                                                  self.elementBoundaryTypes,
                                                                                                  cebq['x'],
                                                                                                  cebq[('r',ci)],
                                                                                                  self.source_types)
                    cebq[('r',ci)] *= -1.0
                if ('a',ci,ci) in cebq:
                    stfuncs.evaluateSparseTensorMaterialFunctionOverElementBoundaries_harmonicAverage(self.nd,
                                                                                                      t,
                                                                                                      self.elementBoundariesArray,
                                                                                                      self.elementBoundaryTypes,
                                                                                                      cebq['x'],
                                                                                                      cebq[('a',ci,ci)],
                                                                                                      self.K_types)
                if ('dm',ci,ci) in cebq:
                    stfuncs.evaluateScalarMaterialFunctionOverElementBoundaries_arithmeticAverage(t,
                                                                                                  self.elementBoundariesArray,
                                                                                                  self.elementBoundaryTypes,
                                                                                                  cebq['x'],
                                                                                                  cebq[('dm',ci,ci)],
                                                                                                  self.S_s_types)

                    cebq[('m',ci)].flat[:] = cebq[('u',ci)].flat
                    cebq[('m',ci)] *= cebq[('dm',ci,ci)]

    def evaluateHeterogeneity_globalElementBoundary(self,t,cebq_global):
        #use harmonic average for a, arith average for f
        if self.materialValuesLocallyConstant:
            x = numpy.zeros((3,),'d'); t0 = 0.0
            for mat in list(self.K_types.keys()):
                self.K_types_const[mat]     =self.K_types[mat](x,t0)
            for mat in list(self.source_types.keys()):
                self.source_types_const[mat]=self.source_types[mat](x,t0)
            for mat in list(self.S_s_types.keys()):
                self.S_s_types_const[mat]=self.S_s_types[mat](x,t0)
            for ci in range(self.nc):
                if ('f',ci) in cebq_global: cebq_global[('f',ci)].flat[:] = 0.0
                if ('r',ci) in cebq_global:
                    stfuncs.setScalarMaterialFunctionOverGlobalElementBoundaries_arithmeticAverage(self.elementBoundariesArray,
                                                                                                   self.elementBoundaryTypes,
                                                                                                   cebq_global[('r',ci)],
                                                                                                   self.source_types_const)
                    cebq_global[('r',ci)] *= -1.0
                if ('a',ci,ci) in cebq_global:
                    stfuncs.setSparseTensorMaterialFunctionOverGlobalElementBoundaries_harmonicAverage(self.nd,
                                                                                                       self.elementBoundariesArray,
                                                                                                       self.elementBoundaryTypes,
                                                                                                       cebq_global[('a',ci,ci)],
                                                                                                       self.K_types_const)

                if ('dm',ci,ci) in cebq_global:
                    stfuncs.setScalarMaterialFunctionOverGlobalElementBoundaries_arithmeticAverage(self.elementBoundariesArray,
                                                                                                   self.elementBoundaryTypes,
                                                                                                   cebq_global[('dm',ci,ci)],
                                                                                                   self.S_s_types_const)
                    cebq_global[('m',ci)].flat[:] = cebq_global[('u',ci)].flat
                    cebq_global[('m',ci)] *= cebq_global[('dm',ci,ci)]
        else:
            for ci in range(self.nc):
                if ('f',ci) in cebq_global: cebq_global[('f',ci)].flat[:] = 0.0
                if ('r',ci) in cebq_global:
                    stfuncs.evaluateScalarMaterialFunctionOverGlobalElementBoundaries_arithmeticAverage(t,
                                                                                                        self.elementBoundariesArray,
                                                                                                        self.elementBoundaryTypes,
                                                                                                        cebq_global['x'],
                                                                                                        cebq_global[('r',ci)],
                                                                                                        self.source_types)
                    cebq_global[('r',ci)] *= -1.0
                if ('a',ci,ci) in cebq_global:
                    stfuncs.evaluateSparseTensorMaterialFunctionOverGlobalElementBoundaries_harmonicAverage(self.nd,
                                                                                                            t,
                                                                                                            self.elementBoundariesArray,
                                                                                                            self.elementBoundaryTypes,
                                                                                                            cebq_global['x'],
                                                                                                            cebq_global[('a',ci,ci)],
                                                                                                            self.K_types)

                if ('dm',ci,ci) in cebq_global:
                    stfuncs.evaluateScalarMaterialFunctionOverGlobalElementBoundaries_arithmeticAverage(t,
                                                                                                        self.elementBoundariesArray,
                                                                                                        self.elementBoundaryTypes,
                                                                                                        cebq_global['x'],
                                                                                                        cebq_global[('dm',ci,ci)],
                                                                                                        self.S_s_types)
                    cebq_global[('m',ci)].flat[:] = cebq_global[('u',ci)].flat
                    cebq_global[('m',ci)] *= cebq_global[('dm',ci,ci)]
    def evaluateHeterogeneity_exteriorElementBoundary(self,t,cebqe):
        if self.materialValuesLocallyConstant:
            x = numpy.zeros((3,),'d'); t0 = 0.0
            for mat in list(self.K_types.keys()):
                self.K_types_const[mat]     =self.K_types[mat](x,t0)
            for mat in list(self.source_types.keys()):
                self.source_types_const[mat]=self.source_types[mat](x,t0)
            for mat in list(self.S_s_types.keys()):
                self.S_s_types_const[mat]=self.S_s_types[mat](x,t0)
            for ci in range(self.nc):
                cebqe[('f',ci)].flat[:] = 0.0

                stfuncs.setScalarMaterialFunctionOverElements(self.exteriorElementBoundaryTypes,
                                                              cebqe[('r',ci)],
                                                              self.source_types_const)
                cebqe[('r',ci)] *= -1.0
                #sparse matrix storage for tensors
                stfuncs.setVectorMaterialFunctionOverElements(self.exteriorElementBoundaryTypes,
                                                              cebqe[('a',ci,ci)],
                                                              self.K_types_const)

                if ('dm',ci,ci) in cebqe:
                    stfuncs.setScalarMaterialFunctionOverElements(self.exteriorElementBoundaryTypes,
                                                                  cebqe[('dm',ci,ci)],
                                                                  self.S_s_types_const)
                    cebqe[('m',ci)].flat[:] = cebqe[('u',ci)].flat
                    cebqe[('m',ci)] *= cebqe[('dm',ci,ci)]
        else:
            for ci in range(self.nc):
                cebqe[('f',ci)].flat[:] = 0.0

                stfuncs.evaluateScalarMaterialFunctionOverElements(t,self.exteriorElementBoundaryTypes,
                                                                  cebqe['x'],
                                                                  cebqe[('r',ci)],
                                                                  self.source_types)
                cebqe[('r',ci)] *= -1.0
                #sparse matrix storage for tensors
                stfuncs.evaluateVectorMaterialFunctionOverElements(t,self.exteriorElementBoundaryTypes,
                                                                   cebqe['x'],
                                                                   cebqe[('a',ci,ci)],
                                                                   self.K_types)

                if ('dm',ci,ci) in cebqe:
                    stfuncs.evaluateScalarMaterialFunctionOverElements(t,self.exteriorElementBoundaryTypes,
                                                                       cebqe['x'],
                                                                       cebqe[('dm',ci,ci)],
                                                                       self.S_s_types)
                    cebqe[('m',ci)].flat[:] = cebqe[('u',ci)].flat
                    cebqe[('m',ci)] *= cebqe[('dm',ci,ci)]

    def evaluate(self,t,c):
        if self.timeVaryingCoefficients == True:
            if c['x'].shape == self.q_x_shape:
                self.evaluateHeterogeneity_element(t,c)
            elif c['x'].shape == self.ebqe_x_shape:
                self.evaluateHeterogeneity_exteriorElementBoundary(t,c)
            elif c['x'].shape == self.ebq_global_x_shape:
                self.evaluateHeterogeneity_globalElementBoundary(t,c)
            elif c['x'].shape == self.ebq_x_shape:
                self.evaluateHeterogeneity_elementBoundary(t,c)
            else:
                raise NotImplementedError
#         #mwf debug
#         if c[('u',0)].shape == self.q_shape:
#             c[('visPerm',0)]=c[('a',0,0)][:,:,0,0]

from proteus import cfemIntegrals
#         #mwf do some debugging
#         assert self.elementMaterialTypes.max() < self.nMaterialTypes
#         assert self.elementMaterialTypes.min() == 0
#         assert self.exteriorElementBoundaryTypes.max()  < self.nMaterialTypes
#         assert self.exteriorElementBoundaryTypes.min() == 0
#         assert self.elementBoundaryTypes.max() <  self.nMaterialTypes
#         assert self.elementBoundaryTypes.min() == 0
    #

#

########################################
#Single-phase species transport
########################################
class GroundwaterTransportCoefficients(TC_base):
    from proteus.ctransportCoefficients import groundwaterTransportCoefficientsEvaluate_hetMat
    # staticmethod: Cython 3 functions bind self like Python functions (C47)
    groundwaterTransportCoefficientsEvaluate_hetMat = staticmethod(groundwaterTransportCoefficientsEvaluate_hetMat)
    """ groundwater advection-dispersion equation with coefficients
    varying by material type and variable velocity """
    def __init__(self,nc=1,nd=2,
                 omega_types=numpy.array([0.3]),
                 alpha_L_types=numpy.array([1.0]),
                 alpha_T_types=numpy.array([0.1]),
                 d=numpy.array([1.3e-9]),
                 meModelId = 0,
                 flowModelId = None,
                 velocityFunctions = None):

        self.alpha_L_types = alpha_L_types
        self.alpha_T_types = alpha_T_types
        self.omega_types   = omega_types
        self.d = d
        self.nd = nd
        self.flowModelId = flowModelId
        self.flowModel   = None
        self.meModelId   = meModelId

        mass = {}
        advection = {}
        diffusion = {}
        potential = {}
        reaction  = {}
        hamiltonian = {}
        for i in range(nc):
            diffusion[i] = {i : {i:'constant'}}
            advection[i] = {i : {i:'linear'}}
            mass[i] = {i : {i:'linear'}}
            reaction[i] = {i : {i:'constant'}}
            potential[i] = {i : 'u'}
        #end i
        sparseDiffusionTensors = {}
        for ci in range(nc):
            sparseDiffusionTensors[(ci,ci)]=(numpy.arange(start=0,stop=nd**2+1,step=nd,dtype='i'),
                                             numpy.array([list(range(nd)) for row in range(nd)],dtype='i'))
        names = ['C_%s' % ci for ci in range(nc)]
        TC_base.__init__(self,
                         nc,
                         mass,
                         advection,
                         diffusion,
                         potential,
                         reaction,
                         hamiltonian,
                         sparseDiffusionTensors = sparseDiffusionTensors,
                         useSparseDiffusion = True)

        self.q={}; self.ebqe={}; self.ebq ={}; self.ebq_global = {}
        self.velocityFunctions = velocityFunctions
    def initializeMesh(self,mesh):
        self.elementMaterialTypes,self.exteriorElementBoundaryTypes,self.elementBoundaryTypes = BlockHeterogeneousCoefficients(mesh).initializeMaterialTypes()
        self.elementBoundariesArray = mesh.elementBoundariesArray
    def initializeElementQuadrature(self,t,cq):
        self.materialTypes_q = self.elementMaterialTypes
        self.q_shape = cq[('u',0)].shape
        for ci in range(self.nc):
            self.q[('velocity',ci)] = numpy.zeros((cq['x'].shape[0],cq['x'].shape[1],self.nd),'d')
    def initializeElementBoundaryQuadrature(self,t,cebq,cebq_global):
        self.materialTypes_ebq = numpy.zeros(cebq[('u',0)].shape[0:2],'i')
        self.ebq_shape = cebq[('u',0)].shape
        for ebN_local in range(self.ebq_shape[1]):
            self.materialTypes_ebq[:,ebN_local] = self.elementMaterialTypes
        for ci in range(self.nc):
            self.ebq[('velocity',ci)] = numpy.zeros((cebq['x'].shape[0],cebq['x'].shape[1],cebq['x'].shape[2],self.nd),'d')
            self.ebq_global[('velocity',ci)] = numpy.zeros((cebq_global['x'].shape[0],cebq_global['x'].shape[1],self.nd),'d')
    def initializeGlobalExteriorElementBoundaryQuadrature(self,t,cebqe):
        self.materialTypes_ebqe = self.exteriorElementBoundaryTypes
        self.ebqe_shape = cebqe[('u',0)].shape
        for ci in range(self.nc):
            self.ebqe[('velocity',ci)] = numpy.zeros((cebqe['x'].shape[0],cebqe['x'].shape[1],self.nd),'d')
    def attachModels(self,modelList):
        self.vt = modelList[self.meModelId]
        if self.flowModelId is not None:
            self.flowModel = modelList[self.flowModelId]
            for ci in range(self.nc):
                self.q[('velocity',ci)]    = self.flowModel.q[('velocity',ci)]
                self.ebqe[('velocity',ci)] = self.flowModel.ebqe[('velocity',ci)]
                if ('velocity',ci) in self.flowModel.ebq:
                    self.ebq[('velocity',ci)] = self.flowModel.ebq[('velocity',ci)]
                if ('velocity',ci) in self.flowModel.ebq_global:
                    self.ebq_global[('velocity',ci)] = self.flowModel.ebq_global[('velocity',ci)]

    def evaluateVelocity(self,t,c):
        if self.velocityFunctions is not None:
            for ci in range(self.nc):
                if len(c['x'].shape) == 3:
                    for i in range(c['x'].shape[0]):
                        for j in range(c['x'].shape[1]):
                            c[('velocity',ci)][i,j,:] = self.velocityFunctions[ci](c['x'][i,j],t)
                elif len(c['x'].shape) == 4:
                    for i in range(c['x'].shape[0]):
                        for j in range(c['x'].shape[1]):
                            for k in range(c['x'].shape[2]):
                                c[('velocity',ci)][i,j,k,:] = self.velocityFunctions[ci](c['x'][i,j,k],t)

    def evaluate(self,t,c):
#        TODO
#          evaluate velocity is currently setting ebqe when c=q but need to make sure this is done
#          before evaluate is called with c=ebqe
        #mwf debug
        #import pdb
        #pdb.set_trace()
        if self.velocityFunctions is not None:
            self.evaluateVelocity(t,c)
        #
        for ci in range(self.nc):
            if self.q[('velocity',ci)].shape == c[('df',ci,ci)].shape:
                v = self.q[('velocity',ci)]
                materialTypes = self.materialTypes_q
            elif self.ebqe[('velocity',ci)].shape == c[('df',ci,ci)].shape:
                v = self.ebqe[('velocity',ci)]
                materialTypes = self.materialTypes_ebqe
            elif self.ebq[('velocity',ci)].shape == c[('df',ci,ci)].shape:
                v = self.ebq[('velocity',ci)]
                materialTypes = self.materialTypes_ebq
            else:
                print(c[('df',ci,ci)].shape)
                print("no v---------------------")
                raise RuntimeError

            self.groundwaterTransportCoefficientsEvaluate_hetMat(self.d[ci],
                                                                 materialTypes,
                                                                 self.omega_types,
                                                                 self.alpha_L_types,
                                                                 self.alpha_T_types,
                                                                 v,
                                                                 c[('u',ci)],
                                                                 c[('m',ci)],
                                                                 c[('dm',ci,ci)],
                                                                 c[('f',ci)],
                                                                 c[('df',ci,ci)],
                                                                 c[('a',ci,ci)])
