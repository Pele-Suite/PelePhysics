#include "DiagSummary.H"
#include "mechanism.H"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>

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
  amrex::Vector<std::string> out;
  for (const auto& name : a_names) {
    if (name.find('*') == std::string::npos) {
      out.push_back(name);
      continue;
    }
    if (species.empty()) {
      CKSYMS_STR(species);
    }
    for (const auto& sp : species) {
      std::string expanded = name;
      for (auto star = expanded.find('*'); star != std::string::npos;
           star = expanded.find('*', star + sp.size())) {
        expanded.replace(star, 1, sp);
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
// Over the cells kept by the masks, for component a_comp: the fluid volume,
// the sums of v V, |v| V and v^2 V, the max of |v|, the min and max of v,
// and the number of cells where v is not finite (NaN or Inf), which the
// other values leave out: amrex::min and max drop a NaN.
struct Moments
{
  amrex::Real volume{0.0};
  amrex::Real sum{0.0};
  amrex::Real sumAbs{0.0};
  amrex::Real sumSq{0.0};
  amrex::Real maxAbs{0.0};
  amrex::Real min{std::numeric_limits<amrex::Real>::max()};
  amrex::Real max{std::numeric_limits<amrex::Real>::lowest()};
  amrex::Long nonFinite{0};
};

Moments
maskedMoments(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<DiagBase::LevelCells>& a_cells,
  int a_comp)
{
  using amrex::Real;
  constexpr Real big = std::numeric_limits<Real>::max();
  constexpr Real lowest = std::numeric_limits<Real>::lowest();
  Moments m;
  for (int lev = 0; lev < static_cast<int>(a_state.size()); ++lev) {
    auto const& sarrs = a_state[lev]->const_arrays();
    auto const& marrs = a_cells[lev].mask.const_arrays();
    auto const& varrs = a_cells[lev].volume.const_arrays();
    const auto r = amrex::ParReduce(
      amrex::TypeList<
        amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
        amrex::ReduceOpSum, amrex::ReduceOpMax, amrex::ReduceOpMin,
        amrex::ReduceOpMax, amrex::ReduceOpSum>{},
      amrex::TypeList<Real, Real, Real, Real, Real, Real, Real, amrex::Long>{},
      *a_state[lev], amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept
        -> amrex::GpuTuple<
          Real, Real, Real, Real, Real, Real, Real, amrex::Long> {
        if (marrs[box_no](i, j, k) == 0) {
          return {0.0, 0.0, 0.0, 0.0, 0.0, big, lowest, 0};
        }
        const Real vol = varrs[box_no](i, j, k);
        const Real v = sarrs[box_no](i, j, k, a_comp);
        if (!std::isfinite(v)) {
          return {vol, 0.0, 0.0, 0.0, 0.0, big, lowest, 1};
        }
        return {vol, v * vol, std::abs(v) * vol, v * v * vol, std::abs(v), v,
                v,   0};
      });
    m.volume += amrex::get<0>(r);
    m.sum += amrex::get<1>(r);
    m.sumAbs += amrex::get<2>(r);
    m.sumSq += amrex::get<3>(r);
    m.maxAbs = amrex::max(m.maxAbs, amrex::get<4>(r));
    m.min = amrex::min(m.min, amrex::get<5>(r));
    m.max = amrex::max(m.max, amrex::get<6>(r));
    m.nonFinite += amrex::get<7>(r);
  }
  Real sums[4] = {m.volume, m.sum, m.sumAbs, m.sumSq};
  amrex::ParallelDescriptor::ReduceRealSum(sums, 4);
  Real maxes[3] = {m.maxAbs, -m.min, m.max};
  amrex::ParallelDescriptor::ReduceRealMax(maxes, 3);
  amrex::ParallelDescriptor::ReduceLongSum(m.nonFinite);
  m.volume = sums[0];
  m.sum = sums[1];
  m.sumAbs = sums[2];
  m.sumSq = sums[3];
  m.maxAbs = maxes[0];
  m.min = -maxes[1];
  m.max = maxes[2];
  return m;
}
} // namespace

DiagSummary::Summary
DiagSummary::compute(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar) const
{
  const auto cells = levelCells(a_state);
  // One pass per field, also when it is in several lists
  std::map<std::string, Moments> moments;
  auto get = [&](const std::string& a_field) -> const Moments& {
    auto it = moments.find(a_field);
    if (it == moments.end()) {
      it =
        moments
          .emplace(
            a_field,
            maskedMoments(a_state, cells, getFieldIndex(a_field, a_stateVar)))
          .first;
    }
    return it->second;
  };
  // A field that is not finite somewhere, or no cells at all (every one
  // filtered out), gives NaN extrema and norms, so that a check on them
  // fails rather than passing on what is left; the integral of a NaN is NaN
  // too, and over no cells 0.
  const amrex::Real nan = std::numeric_limits<amrex::Real>::quiet_NaN();
  Summary s;
  for (const auto& f : m_integrals) {
    const Moments& m = get(f);
    s.integrals.push_back(m.nonFinite > 0 ? nan : m.sum);
  }
  for (const auto& f : m_extrema) {
    const Moments& m = get(f);
    const bool undefined = m.nonFinite > 0 || m.volume <= 0.0;
    s.extrema.emplace_back(undefined ? nan : m.min, undefined ? nan : m.max);
  }
  for (const auto& f : m_norms) {
    const Moments& m = get(f);
    if (m.nonFinite > 0 || m.volume <= 0.0) {
      s.norms.push_back({nan, nan, nan});
    } else {
      s.norms.push_back(
        {m.sumAbs / m.volume, std::sqrt(m.sumSq / m.volume), m.maxAbs});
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
  // Every digit: conservation checks compare totals to round-off
  file << std::setprecision(std::numeric_limits<amrex::Real>::max_digits10)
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
