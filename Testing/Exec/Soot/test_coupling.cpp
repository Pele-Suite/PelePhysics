// The coupling inputs of computeSootSourceTerm (SootForcing), the
// instantaneous rate (computeSootSourceRate) and the CVODE integrator
// (soot.integrator = cvode):
//   a zero forcing gives the unforced source; with a forcing, the source
//   returned is the soot part alone, which tends to the unforced one as dt
//   goes to 0 (the forcing only moves the state the source sees)
//   Qstate_end holds the gas temperature at the midpoint of the step
//   computeSootSourceRate is the dt -> 0 limit of computeSootSourceTerm
//   CVODE gives the limit of the subcycles (one explicit Euler step each) as
//   their number grows, unforced and forced, and keeps conserve_mass's
//   balance (6 moments: with soot.closure_split)

#include <AMReX_Print.H>

#include <cmath>
#include <string>

#include <PelePhysics.H>
#include "SootTest.H"

namespace soottest {

namespace {

// max over the components of max |a - b| / max |b| over the box, skipping
// components where b is zero everywhere
amrex::Real
relDiff(
  const amrex::Box& bx,
  amrex::Array4<const amrex::Real> const& a,
  amrex::Array4<const amrex::Real> const& b)
{
  amrex::Real worst = 0.;
  for (int c = 0; c < nS; ++c) {
    amrex::Real err = 0.;
    amrex::Real ref = 0.;
    amrex::LoopOnCpu(bx, [&](int i, int j, int k) {
      err = amrex::max(err, std::abs(a(i, j, k, c) - b(i, j, k, c)));
      ref = amrex::max(ref, std::abs(b(i, j, k, c)));
    });
    if (ref > 0.) {
      worst = amrex::max(worst, err / ref);
    }
  }
  return worst;
}

// The model's source on the box of q into s (zeroed first), with forcing
void
forcedSourceOn(
  const SootModel& sm,
  const amrex::FArrayBox& q,
  const amrex::FArrayBox& mu,
  amrex::FArrayBox& s,
  const amrex::Real dt,
  const SootModel::SootForcing& forcing)
{
  s.setVal<amrex::RunOn::Host>(0.);
  sm.computeSootSourceTerm(
    q.box(), q.const_array(), mu.const_array(), s.array(), 0., dt, true,
    forcing);
  amrex::Gpu::streamSynchronize();
}

void
checkZeroForcing(const SootModel& soot, Checker& check)
{
  const amrex::Real dt = 1.e-4;
  const amrex::Box bx = stateBox();
  Fabs f(bx);
  amrex::FArrayBox zero(bx, nS, amrex::The_Managed_Arena());
  amrex::FArrayBox sf(bx, nS, amrex::The_Managed_Arena());
  zero.setVal<amrex::RunOn::Host>(0.);
  fillStates(*soot.getSootData(), f.q);
  sourceOn(soot, f.q, f.mu, f.s, dt);
  forcedSourceOn(soot, f.q, f.mu, sf, dt, {.forcing = zero.const_array()});
  const amrex::Real err = relDiff(bx, sf.const_array(), f.s.const_array());
  amrex::Print() << "zero forcing: max relative difference " << err << "\n";
  check(err <= 1.e-12, "a zero forcing gives the unforced source");
}

void
checkForcingLimit(const SootModel& soot, Checker& check)
{
  // A forcing as large as the soot source: the source returned differs
  // from the unforced one at first order in dt (fresh soot changes on about
  // 1e-5 s, so dt well below that)
  const amrex::Box bx = stateBox();
  Fabs f(bx);
  amrex::FArrayBox sf(bx, nS, amrex::The_Managed_Arena());
  amrex::FArrayBox frc(bx, nS, amrex::The_Managed_Arena());
  fillStates(*soot.getSootData(), f.q);
  amrex::Real err[2];
  const amrex::Real dts[2] = {1.e-7, 1.e-8};
  for (int n = 0; n < 2; ++n) {
    sourceOn(soot, f.q, f.mu, f.s, dts[n]);
    frc.copy<amrex::RunOn::Host>(f.s);
    forcedSourceOn(soot, f.q, f.mu, sf, dts[n], {.forcing = frc.const_array()});
    err[n] = relDiff(bx, sf.const_array(), f.s.const_array());
  }
  amrex::Print() << "forcing: soot source against the unforced, " << err[0]
                 << " at dt = 1e-7, " << err[1] << " at 1e-8\n";
  check(
    err[1] < 0.2 * err[0] && err[1] < 1.e-2,
    "with a forcing, the soot source tends to the unforced one at first "
    "order in dt (the forcing is not returned)");
}

void
checkEndState(const SootModel& soot, Checker& check)
{
  // T at the end of the step 400 K above: the source is that at T + 200 K
  const amrex::Real dt = 1.e-4;
  const amrex::Box bx = stateBox();
  Fabs f(bx);
  Fabs mid(bx);
  amrex::FArrayBox qend(bx, nQ, amrex::The_Managed_Arena());
  amrex::FArrayBox send(bx, nS, amrex::The_Managed_Arena());
  fillStates(*soot.getSootData(), f.q);
  qend.copy<amrex::RunOn::Host>(f.q);
  mid.q.copy<amrex::RunOn::Host>(f.q);
  auto const& qe = qend.array();
  auto const& qm = mid.q.array();
  amrex::LoopOnCpu(bx, [&](int i, int j, int k) {
    qe(i, j, k, qTemp) += 400.;
    qm(i, j, k, qTemp) += 200.;
  });
  forcedSourceOn(soot, f.q, f.mu, send, dt, {.Qstate_end = qend.const_array()});
  sourceOn(soot, mid.q, mid.mu, mid.s, dt);
  const amrex::Real err = relDiff(bx, send.const_array(), mid.s.const_array());
  amrex::Print() << "end state: against the midpoint temperature, " << err
                 << "\n";
  check(err <= 1.e-12, "Qstate_end holds T at the midpoint of the step");
}

void
checkInstantaneous(const SootModel& soot, Checker& check)
{
  const amrex::Box bx = stateBox();
  Fabs f(bx);
  amrex::FArrayBox rate(bx, nS, amrex::The_Managed_Arena());
  fillStates(*soot.getSootData(), f.q);
  rate.setVal<amrex::RunOn::Host>(0.);
  soot.computeSootSourceRate(
    bx, f.q.const_array(), f.mu.const_array(), rate.array());
  amrex::Gpu::streamSynchronize();
  amrex::Real err[2];
  const amrex::Real dts[2] = {1.e-7, 1.e-8};
  for (int n = 0; n < 2; ++n) {
    sourceOn(soot, f.q, f.mu, f.s, dts[n]);
    err[n] = relDiff(bx, f.s.const_array(), rate.const_array());
  }
  amrex::Print() << "instantaneous rate: integrated source against it, "
                 << err[0] << " at dt = 1e-7, " << err[1] << " at 1e-8\n";
  check(
    err[1] < 0.2 * err[0] && err[1] < 1.e-2,
    "computeSootSourceRate is the dt -> 0 limit of the integrated source");
  const auto [imbalance, ref] = massBalance(bx, rate.const_array());
  check(
    imbalance <= 1.e-10 * ref,
    "computeSootSourceRate keeps conserve_mass's balance");
}

void
checkCvode(const SootModel& soot, Checker& check)
{
  // On a step of 1e-4 s, N subcycles of one explicit Euler step each
  // converge to CVODE's source at first order in 1/N
  const amrex::Real dt = 1.e-4;
  // With 6 moments, the closure splits a broad second mode, without which
  // the bimodal row's source becomes too stiff for CVODE
  const amrex::Real split = NUM_SOOT_MOMENTS == 6 ? 2. : 0.;
  SootModel cv;
  defineSoot(
    cv, {.integrator = "cvode",
         .cvode_rtol = 1.e-10,
         .cvode_atol = 1.e-14,
         .closure_split = split});
  const amrex::Box bx = stateBox();
  Fabs f(bx);
  amrex::FArrayBox scv(bx, nS, amrex::The_Managed_Arena());
  amrex::FArrayBox frc(bx, nS, amrex::The_Managed_Arena());
  fillStates(*soot.getSootData(), f.q);
  // A forcing as large as the soot source
  sourceOn(soot, f.q, f.mu, frc, dt);
  const int nsub[2] = {1000, 10000};
  for (const bool forced : {false, true}) {
    SootModel::SootForcing forcing;
    if (forced) {
      forcing.forcing = frc.const_array();
    }
    forcedSourceOn(cv, f.q, f.mu, scv, dt, forcing);
    const std::string what = forced ? "forced" : "unforced";
    if (!forced) {
      const auto [imbalance, ref] = massBalance(bx, scv.const_array());
      check(imbalance <= 1.e-10 * ref, "CVODE keeps conserve_mass's balance");
    }
    amrex::Real err[2];
    for (int n = 0; n < 2; ++n) {
      SootModel sub;
      defineSoot(
        sub, {.num_subcycles = nsub[n],
              .max_subcycles = nsub[n],
              .closure_split = split});
      forcedSourceOn(sub, f.q, f.mu, f.s, dt, forcing);
      err[n] = relDiff(bx, f.s.const_array(), scv.const_array());
      sub.cleanup();
    }
    amrex::Print() << "CVODE, " << what << ": subcycles against it, " << err[0]
                   << " with " << nsub[0] << ", " << err[1] << " with "
                   << nsub[1] << "\n";
    check(
      err[1] < 0.2 * err[0] && err[1] < 1.e-3,
      "CVODE (" + what +
        ") is the limit of the subcycles, which converge "
        "at first order (" +
        str(err[0]) + ", " + str(err[1]) + ")");
  }
  cv.cleanup();
}

} // namespace

void
testCoupling(const SootModel& soot, Checker& check)
{
  checkZeroForcing(soot, check);
  checkForcingLimit(soot, check);
  checkEndState(soot, check);
  checkInstantaneous(soot, check);
  checkCvode(soot, check);
}

} // namespace soottest
