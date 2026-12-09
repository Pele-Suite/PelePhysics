#include "DiagSummary.H"
#include "mechanism.H"

#include <AMReX_Math.H>

#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <type_traits>

void
DiagSummary::init(const std::string& a_prefix, std::string_view a_diagName)
{
  DiagBase::init(a_prefix, a_diagName);

  amrex::ParmParse pp(a_prefix);
  pp.queryarr("integrals", m_integrals);
  pp.queryarr("extrema", m_extrema);
  pp.queryarr("norms", m_norms);
  m_integrals = expandSpecies(m_integrals);
  m_extrema = expandSpecies(m_extrema);
  m_norms = expandSpecies(m_norms);
  if (m_integrals.empty() && m_extrema.empty() && m_norms.empty()) {
    amrex::Abort(
      "DiagSummary " + a_prefix + ": give integrals, extrema or norms");
  }
}

amrex::Vector<std::string>
DiagSummary::expandSpecies(const amrex::Vector<std::string>& a_names)
{
  amrex::Vector<std::string> species;
  CKSYMS_STR(species);
  amrex::Vector<std::string> out;
  for (const auto& name : a_names) {
    // "(*)", not a bare '*': species names such as CH2* contain one
    const std::string token = "(*)";
    if (name.find(token) == std::string::npos) {
      out.push_back(name);
      continue;
    }
    for (const auto& sp : species) {
      const std::string with = "(" + sp + ")";
      std::string expanded = name;
      for (auto pos = expanded.find(token); pos != std::string::npos;
           pos = expanded.find(token, pos + with.size())) {
        expanded.replace(pos, token.size(), with);
      }
      out.push_back(expanded);
    }
  }
  return out;
}

void
DiagSummary::addVars(amrex::Vector<std::string>& a_varList)
{
  DiagBase::addVars(a_varList);
  for (const auto* fields : {&m_integrals, &m_extrema, &m_norms}) {
    a_varList.insert(a_varList.end(), fields->begin(), fields->end());
  }
}

namespace {
// Whether v is finite, from its exponent bits: no floating-point comparison,
// which could raise the invalid exception on NaN (and trap with
// amrex.fpe_trap_invalid) where the compiler assumes no traps, as in GCC
// builds with -fno-trapping-math (AMReX's default for optimized builds).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
finite_bits(amrex::Real v) noexcept
{
  using U =
    std::conditional_t<sizeof(amrex::Real) == 8, std::uint64_t, std::uint32_t>;
  constexpr U exp_mask =
    (sizeof(amrex::Real) == 8) ? U(0x7ff0'0000'0000'0000ULL) : U(0x7f80'0000U);
  return (std::bit_cast<U>(v) & exp_mask) != exp_mask;
}

// Over the cells kept by the masks, for one field: the fluid volume, the
// sums of v V, |v| V and v^2 V, the number of cells where v is not finite
// (NaN or Inf), which the other values leave out (amrex::min and max drop a
// NaN), and the min and max of v. Each MPI rank's own cells, as five sums
// and two maxima (-min, max), so that every field's are reduced together.
constexpr int nSums = 5;
constexpr int nMaxes = 2;

void
localMoments(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<DiagBase::LevelCells>& a_cells,
  int a_comp,
  amrex::Real* a_sums,
  amrex::Real* a_maxes)
{
  using amrex::Real;
  constexpr Real big = std::numeric_limits<Real>::max();
  constexpr Real lowest = std::numeric_limits<Real>::lowest();
  for (int n = 0; n < nSums; ++n) {
    a_sums[n] = 0.0;
  }
  a_maxes[0] = lowest;
  a_maxes[1] = lowest;
  for (int lev = 0; lev < static_cast<int>(a_state.size()); ++lev) {
    auto const& sarrs = a_state[lev]->const_arrays();
    auto const& marrs = a_cells[lev].mask.const_arrays();
    auto const& varrs = a_cells[lev].volume.const_arrays();
    const auto r = amrex::ParReduce(
      amrex::TypeList<
        amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
        amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpMin,
        amrex::ReduceOpMax>{},
      amrex::TypeList<Real, Real, Real, Real, Real, Real, Real>{},
      *a_state[lev], amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept
        -> amrex::GpuTuple<Real, Real, Real, Real, Real, Real, Real> {
        if (marrs[box_no](i, j, k) == 0) {
          return {0.0, 0.0, 0.0, 0.0, 0.0, big, lowest};
        }
        const Real vol = varrs[box_no](i, j, k);
        const Real v = sarrs[box_no](i, j, k, a_comp);
        if (!finite_bits(v)) {
          return {vol, 0.0, 0.0, 0.0, 1.0, big, lowest};
        }
        return {vol, v * vol, std::abs(v) * vol, v * v * vol, 0.0, v, v};
      });
    a_sums[0] += amrex::get<0>(r);
    a_sums[1] += amrex::get<1>(r);
    a_sums[2] += amrex::get<2>(r);
    a_sums[3] += amrex::get<3>(r);
    a_sums[4] += amrex::get<4>(r);
    a_maxes[0] = amrex::max(a_maxes[0], -amrex::get<5>(r));
    a_maxes[1] = amrex::max(a_maxes[1], amrex::get<6>(r));
  }
}
} // namespace

DiagSummary::Summary
DiagSummary::compute(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar) const
{
  // Each field once, also when it is in several lists, and every field's
  // moments in one MPI reduction of sums and one of maxima
  std::map<std::string, int> slot;
  for (const auto* fields : {&m_integrals, &m_extrema, &m_norms}) {
    for (const auto& f : *fields) {
      slot.emplace(f, static_cast<int>(slot.size()));
    }
  }
  const auto cells = levelCells(a_state);
  amrex::Vector<amrex::Real> sums(nSums * slot.size());
  amrex::Vector<amrex::Real> maxes(nMaxes * slot.size());
  for (const auto& [f, n] : slot) {
    localMoments(
      a_state, cells, getFieldIndex(f, a_stateVar), &sums[nSums * n],
      &maxes[nMaxes * n]);
  }
  amrex::ParallelDescriptor::ReduceRealSum(
    sums.data(), static_cast<int>(sums.size()));
  amrex::ParallelDescriptor::ReduceRealMax(
    maxes.data(), static_cast<int>(maxes.size()));

  // A field that is not finite somewhere, or no cells at all (every one
  // filtered out), gives NaN extrema and norms, so that a check on them
  // fails rather than passing on what is left; the integral of a NaN is NaN
  // too, and over no cells 0.
  const amrex::Real nan = std::numeric_limits<amrex::Real>::quiet_NaN();
  auto sumsOf = [&](const std::string& f) { return &sums[nSums * slot.at(f)]; };
  auto maxesOf = [&](const std::string& f) {
    return &maxes[nMaxes * slot.at(f)];
  };
  auto undefined = [](const amrex::Real* a_s) {
    return a_s[4] > 0.0 || a_s[0] <= 0.0;
  };
  Summary s;
  for (const auto& f : m_integrals) {
    const amrex::Real* m = sumsOf(f);
    s.integrals.push_back(m[4] > 0.0 ? nan : m[1]);
  }
  for (const auto& f : m_extrema) {
    const amrex::Real* m = sumsOf(f);
    const amrex::Real* x = maxesOf(f);
    s.extrema.emplace_back(
      undefined(m) ? nan : -x[0], undefined(m) ? nan : x[1]);
  }
  for (const auto& f : m_norms) {
    const amrex::Real* m = sumsOf(f);
    const amrex::Real* x = maxesOf(f);
    if (undefined(m)) {
      s.norms.push_back({nan, nan, nan});
    } else {
      s.norms.push_back(
        {m[2] / m[0], std::sqrt(m[3] / m[0]), amrex::max(x[0], x[1])});
    }
  }
  return s;
}

void
DiagSummary::processDiag(
  int a_nstep,
  const amrex::Real& a_time,
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar)
{
  write(a_nstep, a_time, compute(a_state, a_stateVar));
}

void
DiagSummary::write(int a_nstep, amrex::Real a_time, const Summary& a_summary)
{
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ofstream file(m_diagfile + ".csv", std::ios::app);
  if (!file) {
    amrex::Abort("DiagSummary: cannot open " + m_diagfile + ".csv");
  }
  if (!m_headerWritten) {
    file << "iter,time";
    for (const auto& f : m_integrals) {
      file << ",int_" << f;
    }
    for (const auto& f : m_extrema) {
      file << ",min_" << f << ",max_" << f;
    }
    for (const auto& f : m_norms) {
      file << ",L1_" << f << ",L2_" << f << ",Linf_" << f;
    }
    file << "\n";
    m_headerWritten = true;
  }
  // Every digit: conservation checks compare totals to round-off.
  // Scientific precision counts the digits after the point.
  file << std::setprecision(std::numeric_limits<amrex::Real>::max_digits10 - 1)
       << std::scientific << a_nstep << "," << a_time;
  for (const auto& v : a_summary.integrals) {
    file << "," << v;
  }
  for (const auto& [lo, hi] : a_summary.extrema) {
    file << "," << lo << "," << hi;
  }
  for (const auto& n : a_summary.norms) {
    file << "," << n[0] << "," << n[1] << "," << n[2];
  }
  file << "\n";
}
