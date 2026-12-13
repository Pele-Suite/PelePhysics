#ifndef PHYSICSCONSTANTS_H
#define PHYSICSCONSTANTS_H

#include <AMReX_REAL.H>

namespace pele::physics {

struct Constants
{
  static constexpr amrex::Real gamma = 1.4;
  static constexpr amrex::Real RU = 8.31446261815324e7;
  // RU in cal/mol/K (thermochemical calorie), as CEPTR's Rc
  static constexpr amrex::Real RUC = 8.31446261815324 / 4.184;
  static constexpr amrex::Real PATM = 1.01325e+06;
  static constexpr amrex::Real AIRMW = 28.97;
  static constexpr amrex::Real Avna = 6.022140857e23;
};
} // namespace pele::physics
#endif
