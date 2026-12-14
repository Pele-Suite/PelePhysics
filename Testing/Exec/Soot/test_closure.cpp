// The 6-moment closure's split of a broad second mode (soot.closure_split,
// SootData::splitWeight) into small aggregates and a log-normal remainder:
//   a narrow second mode is left alone
//   over second modes from all large aggregates to almost all small
//   particles, the integer moments stay exact, the split weight is in
//   [0, M00), the remainder is positive and no wider than closure_split
//   with the same second modes but almost no variance in S, the remainder's
//   variances in V and S stay non-negative
//   the interpolation and its slope are continuous where the split starts

#include <AMReX_Print.H>

#include <cmath>

#include "SootTest.H"

namespace soottest {

namespace {

#if NUM_SOOT_MOMENTS == 6

// soot.closure_split of the checks
constexpr amrex::Real SPLIT = 2.;

// Results of the device checks
enum ClosureResult {
  narrowDiff,  // max |momFV with split - without| on the bimodal state
  sweepExact,  // max rel error of fracMom at the integer orders
  sweepBounds, // 1 if every weight and remainder is in bounds, with
               // non-negative variances in V and S
  sweepWidth,  // max (remainder s3 - closureSplit)
  sweepS3Max,  // max s3 of the second mode over the sweep
  sweepWMax,   // max split weight / second-mode M00
  contJump,    // rel change of fracMom(-2, 0) over a step across the start
  contSlope,   // rel mismatch of its slopes on either side
  numClosureResults
};

// Moments (mol of C) of N0 nuclei, small particles of four nuclei and a
// fraction lambda of them as large aggregates: the second mode's width in
// ln V peaks between all small and all large
AMREX_GPU_HOST_DEVICE inline void
familyMoments(const SootData& sd, const amrex::Real lambda, amrex::Real m[])
{
  const SootConst sc;
  const amrex::Real N0 = 1.e-14;
  const amrex::Real Vs = 4. * sd.nuclVol;
  const amrex::Real Vl = 2.e6;
  const amrex::Real pop[2][3] = {
    {1.e-14, Vs, std::pow(Vs, amrex::Real(2. / 3.))},
    {lambda * amrex::Real(1.e-14), Vl,
     amrex::Real(4.) * std::pow(Vl, amrex::Real(2. / 3.))}};
  for (int i = 0; i < NUM_SOOT_MOMENTS; ++i) {
    m[i] = N0 * sd.momFact[i];
    for (const auto& p : pop) {
      m[i] += p[0] * std::pow(p[1], sc.MomOrderV[i]) *
              std::pow(p[2], sc.MomOrderS[i]);
    }
  }
  m[NUM_SOOT_MOMENTS] = N0;
}

// Half log-variance in ln V of the second mode (the moments less the nuclei)
AMREX_GPU_HOST_DEVICE inline amrex::Real
secondModeS3(const SootData& sd, const amrex::Real m[])
{
  const amrex::Real n0 = m[NUM_SOOT_MOMENTS];
  const amrex::Real M00 = m[0] - sd.momFact[0] * n0;
  const amrex::Real M10 = m[1] - sd.momFact[1] * n0;
  const amrex::Real M20 = m[3] - sd.momFact[3] * n0;
  return 0.5 * std::log(M20 * M00 / (M10 * M10));
}

#endif

} // namespace

void
testClosure(const SootModel& soot, Checker& check)
{
#if NUM_SOOT_MOMENTS == 6
  SootModel split;
  defineSoot(split, {.closure_split = SPLIT});
  const SootData* sd_d = soot.getSootData_d();
  const SootData* sp_d = split.getSootData_d();
  const Moments m_bi = bimodalMoments(*soot.getSootData());
  const SootConst sc;

  amrex::Gpu::ManagedVector<amrex::Real> res(numClosureResults, 0.);
  amrex::Real* r = res.data();
  amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int /*n*/) noexcept {
    constexpr int N = NUM_SOOT_MOMENTS;
    amrex::Real fv[NUM_SOOT_FV];
    amrex::Real fs[NUM_SOOT_FV];

    // A narrow second mode is left alone
    sd_d->computeFracMomVect(m_bi.data(), fv);
    sp_d->computeFracMomVect(m_bi.data(), fs);
    for (int i = 0; i < NUM_SOOT_FV; ++i) {
      r[narrowDiff] =
        amrex::max(r[narrowDiff], amrex::Math::abs(fs[i] - fv[i]));
    }

    // From all large aggregates to almost all small particles
    r[sweepBounds] = 1.;
    r[sweepWidth] = -1.e30;
    amrex::Real m[N + 1];
    // Each lambda twice: as is, and with the second mode's variance in S
    // almost zero (M02 at its realizable floor), which bounds the weight
    for (int k = 0; k < 2 * 81; ++k) {
      const int decade_tenths = k / 2;
      const bool narrowS = (k % 2) == 1;
      const amrex::Real lambda = std::pow(
        amrex::Real(10.), amrex::Real(-0.1) * amrex::Real(decade_tenths));
      familyMoments(*sp_d, lambda, m);
      if (narrowS) {
        const amrex::Real n0 = m[N];
        const amrex::Real M00 = m[0] - sp_d->momFact[0] * n0;
        const amrex::Real M01 = m[2] - sp_d->momFact[2] * n0;
        m[5] = M01 * M01 / M00 * (1. + 1.e-6) + sp_d->momFact[5] * n0;
      }
      r[sweepS3Max] = amrex::max(r[sweepS3Max], secondModeS3(*sp_d, m));
      sp_d->computeFracMomVect(m, fs);
      for (int i = 0; i < N; ++i) {
        r[sweepExact] = amrex::max(
          r[sweepExact],
          relErr(sp_d->fracMom(sc.MomOrderV[i], sc.MomOrderS[i], fs), m[i]));
      }
      const amrex::Real M00 = m[0] - sp_d->momFact[0] * m[N];
      const amrex::Real w = fs[N + 2];
      bool ok = fs[N + 1] == 1. && w >= 0. && w < M00;
      for (int i = 0; i < N; ++i) {
        ok = ok && std::isfinite(fs[i]) && fs[i] > 0.;
      }
      ok = ok && fs[3] >= 1. && fs[5] >= 1.;
      r[sweepBounds] = ok ? r[sweepBounds] : 0.;
      if (!narrowS) {
        r[sweepWidth] =
          amrex::max(r[sweepWidth], std::log(fs[3]) - sp_d->closureSplit);
      }
      r[sweepWMax] = amrex::max(r[sweepWMax], w / M00);
    }

    // Where s3 reaches closureSplit - closureSplitBand (bisection in ln
    // lambda, from all
    // large aggregates towards more small particles)
    const amrex::Real s0 = sp_d->closureSplit - SootData::closureSplitBand;
    amrex::Real lo = 0.;
    amrex::Real hi = std::log(amrex::Real(1.e-3));
    for (int it = 0; it < 100; ++it) {
      const amrex::Real mid = 0.5 * (lo + hi);
      familyMoments(*sp_d, std::exp(mid), m);
      if (secondModeS3(*sp_d, m) < s0) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const amrex::Real xc = 0.5 * (lo + hi);
    const amrex::Real h = 1.e-5;
    amrex::Real g[3];
    for (int j = 0; j < 3; ++j) {
      familyMoments(*sp_d, std::exp(xc + (j - 1) * h), m);
      sp_d->computeFracMomVect(m, fs);
      g[j] = sp_d->fracMom(-2., 0., fs);
    }
    const amrex::Real left = g[1] - g[0];
    const amrex::Real right = g[2] - g[1];
    r[contJump] = amrex::Math::abs(right) / g[1];
    r[contSlope] = amrex::Math::abs(right - left) /
                   amrex::max(amrex::Math::abs(left), amrex::Math::abs(right));
  });
  amrex::Gpu::streamSynchronize();

  amrex::Print() << "Closure split " << SPLIT << ": second-mode s3 up to "
                 << r[sweepS3Max] << ", split weight up to " << r[sweepWMax]
                 << " of M00, integer orders within " << r[sweepExact]
                 << "; across the start fracMom(-2, 0) changes by "
                 << r[contJump] << ", its slope by " << r[contSlope] << "\n";
  check(r[narrowDiff] == 0., "the split leaves a narrow second mode alone");
  check(
    r[sweepS3Max] > SPLIT + 0.5 && r[sweepWMax] > 0.5,
    "the sweep reaches broad second modes, which are split");
  check(r[sweepExact] <= 1.e-12, "the split keeps the integer moments exact");
  check(
    r[sweepBounds] == 1.,
    "the split weight is in [0, M00), the remainder positive with "
    "non-negative variances in V and S");
  check(
    r[sweepWidth] <= 1.e-12, "the remainder is no wider than closure_split (" +
                               str(r[sweepWidth]) + ")");
  check(
    r[contJump] <= 1.e-3 && r[contSlope] <= 1.e-3,
    "fracMom and its slope are continuous where the split starts (" +
      str(r[contJump]) + ", " + str(r[contSlope]) + ")");
  split.cleanup();
#else
  amrex::ignore_unused(soot, check);
#endif
}

} // namespace soottest
