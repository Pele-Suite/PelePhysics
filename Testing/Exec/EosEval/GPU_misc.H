#ifndef GPU_MISC_H
#define GPU_MISC_H

#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>
#include <cmath>

#include <PelePhysics.H>

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
initialize_data(
  int i,
  int j,
  int k,
  amrex::Array4<amrex::Real> const& mf,
  amrex::Array4<amrex::Real> const& temp,
  amrex::Array4<amrex::Real> const& rho,
  amrex::Array4<amrex::Real> const& energy,
  amrex::GeometryData const& geomdata,
  const pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
    eosparm) noexcept
{
  const amrex::Real* plo = geomdata.ProbLo();
  const amrex::Real* phi = geomdata.ProbHi();
  const amrex::Real* dx = geomdata.CellSize();

  amrex::Real dTemp = 5.0;
  amrex::Real dRho = 0.005;
  amrex::Real denergy = 1000000.0;
  amrex::Real y = plo[1] + (j + 0.5) * dx[1];
  amrex::Real x = plo[0] + (i + 0.5) * dx[0];
  amrex::Real pi = 3.1415926535897932;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> L;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> P;
  amrex::GpuArray<amrex::Real, NUM_SPECIES> Y_lo;
  amrex::GpuArray<amrex::Real, NUM_SPECIES> Y_hi;

  for (int n = 0; n < AMREX_SPACEDIM; n++) {
    L[n] = phi[n] - plo[n];
    P[n] = L[n] / 4.0;
  }
#ifdef USE_MANIFOLD_EOS
  for (int n = 0; n < NUM_SPECIES - 1; n++) {
    Y_lo[n] = 0.0;
    Y_hi[n] = 1.0 / (NUM_SPECIES - 1);
  }
  Y_lo[NUM_SPECIES - 1] = 1.0;
  Y_hi[NUM_SPECIES - 1] = 1.0;
#else
  for (int n = 0; n < NUM_SPECIES; n++) {
    Y_lo[n] = 0.0;
    Y_hi[n] = 1.0 / NUM_SPECIES;
  }
  Y_lo[0] = 1.0;
#endif

  // T, Yk, rho
#if (AMREX_SPACEDIM == 1)
  temp(i, j, k) = 500.0;
  rho(i, j, k) = 0.01;
#else
  temp(i, j, k) = 500.0 + dTemp * std::sin(2.0 * pi * (y - plo[1]) / P[1]);
  rho(i, j, k) = 0.01 + dRho * std::sin(2.0 * pi * (y - plo[1]) / P[1]);
#endif
  for (int n = 0; n < NUM_SPECIES; n++) {
    mf(i, j, k, n) = Y_lo[n] + (Y_hi[n] - Y_lo[n]) * (x - plo[0]) / L[0];
  }

  // compute real E + perturb it for future tests
  auto eos = pele::physics::PhysicsType::eos(eosparm);
  amrex::GpuArray<amrex::Real, NUM_SPECIES> mf_pt;
  for (int n = 0; n < NUM_SPECIES; n++) {
    mf_pt[n] = mf(i, j, k, n);
  }

#ifdef USE_MANIFOLD_EOS
  energy(i, j, k) = 0.0;
#else
  eos.RTY2E(rho(i, j, k), temp(i, j, k), mf_pt.arr, energy(i, j, k));
#endif
#if (AMREX_SPACEDIM != 1)
  energy(i, j, k) += denergy * std::sin(2.0 * pi * (y - plo[1]) / P[1]);
#endif
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
get_cp(
  int i,
  int j,
  int k,
  amrex::Array4<const amrex::Real> const& mf,
  amrex::Array4<const amrex::Real> const& temp,
  amrex::Array4<const amrex::Real> const& rho,
  amrex::Array4<amrex::Real> const& cp,
  const pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
    eosparm) noexcept
{

  amrex::GpuArray<amrex::Real, NUM_SPECIES> mf_pt;
  for (int n = 0; n < NUM_SPECIES; n++) {
    mf_pt[n] = mf(i, j, k, n);
  }

  auto eos = pele::physics::PhysicsType::eos(eosparm);
  eos.RTY2Cp(rho(i, j, k), temp(i, j, k), mf_pt.arr, cp(i, j, k));
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
get_wdot(
  int i,
  int j,
  int k,
  amrex::Array4<const amrex::Real> const& mf,
  amrex::Array4<const amrex::Real> const& temp,
  amrex::Array4<const amrex::Real> const& rho,
  amrex::Array4<amrex::Real> const& wdot,
  const pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
    eosparm) noexcept
{

  amrex::GpuArray<amrex::Real, NUM_SPECIES> mf_pt, rxn_pt;
  for (int n = 0; n < NUM_SPECIES; n++) {
    mf_pt[n] = mf(i, j, k, n);
  }

  auto eos = pele::physics::PhysicsType::eos(eosparm);
  eos.RTY2WDOT(rho(i, j, k), temp(i, j, k), mf_pt.arr, rxn_pt.arr);

  for (int n = 0; n < NUM_SPECIES; n++) {
    wdot(i, j, k, n) = rxn_pt[n];
  }
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
get_T_from_EY(
  int i,
  int j,
  int k,
  amrex::Array4<const amrex::Real> const& mf,
  amrex::Array4<amrex::Real> const& temp,
  amrex::Array4<const amrex::Real> const& rho,
  amrex::Array4<const amrex::Real> const& energy,
  const pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
    eosparm) noexcept
{

  amrex::GpuArray<amrex::Real, NUM_SPECIES> mf_pt;
  for (int n = 0; n < NUM_SPECIES; n++) {
    mf_pt[n] = mf(i, j, k, n);
  }

  auto eos = pele::physics::PhysicsType::eos(eosparm);
  eos.REY2T(rho(i, j, k), energy(i, j, k), mf_pt.arr, temp(i, j, k));
}

#endif
