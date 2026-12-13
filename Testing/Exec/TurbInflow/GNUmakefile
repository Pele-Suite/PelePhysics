# define the location of the PELE_PHYSICS top directory
PELE_PHYSICS_HOME    ?= ../../..

# AMReX
DIM        = 3
PRECISION  = DOUBLE
PROFILE    = FALSE
VERBOSE    = FALSE
DEBUG      = FALSE

# Compiler
COMP       = gnu
USE_MPI    = FALSE
USE_OMP    = FALSE
USE_CUDA   = FALSE
USE_HIP    = FALSE

# PelePhysics
TINY_PROFILE = FALSE

Eos_Model       = GammaLaw
Chemistry_Model = Null
Transport_Model = Constant

Bpack   := ./Make.package
# TestCheck.H
Blocs   := . $(PELE_PHYSICS_HOME)/Testing/Exec

include $(PELE_PHYSICS_HOME)/Testing/Exec/Make.PelePhysics
