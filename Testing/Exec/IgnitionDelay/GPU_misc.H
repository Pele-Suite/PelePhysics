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
  [[maybe_unused]] int fuel_id,
  int energy_type,
  amrex::Array4<amrex::Real> const& rhoY,
  amrex::Array4<amrex::Real> const& frcExt,
  amrex::Array4<amrex::Real> const& rhoE,
  amrex::Array4<amrex::Real> const& frcEExt,
  amrex::Real t0,
  [[maybe_unused]] amrex::Real equiv_ratio,
  amrex::Real p,
  const pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
    eosparm) noexcept
{
  amrex::Real pressure = p;
  amrex::Real density = 0.0;
  amrex::Real energy = 0.0;
  amrex::Real temp = 0.0;
  amrex::GpuArray<amrex::Real, NUM_SPECIES> Y;

  // Y
  auto eos = pele::physics::PhysicsType::eos(eosparm);

#ifndef USE_MANIFOLD_EOS
  amrex::GpuArray<amrex::Real, NUM_SPECIES> X = {0.0};
  // Assumes n-Dodecane
  X[O2_ID] = 1.0 / (equiv_ratio / 18.5 + 1 + 0.79 / 0.21);
  X[N2_ID] = 0.79 * X[O2_ID] / 0.21;
  X[fuel_id] = 1.0 - X[O2_ID] - X[N2_ID];
  eos.X2Y(X.data(), Y.data());
#else
  Y[0] = 0.0; // Progress variable
  Y[1] = 1.0; // Density
#endif

  // T
  temp = t0;
  if (energy_type == 1) {
    // get rho and E
    eos.PYT2R(pressure, Y.data(), temp, density);
    eos.RTY2E(density, temp, Y.data(), energy);
  } else {
    // get rho and H
    eos.PYT2R(pressure, Y.data(), temp, density);
    eos.TY2H(temp, Y.data(), energy);
  }
  // Fill vect
  for (int n = 0; n < NUM_SPECIES; n++) {
    rhoY(i, j, k, n) = Y[n] * density;
    frcExt(i, j, k, n) = 0.0;
  }
  rhoY(i, j, k, NUM_SPECIES) = temp;

  rhoE(i, j, k) = energy * density;

  frcEExt(i, j, k) = 0.0;
}

#endif
