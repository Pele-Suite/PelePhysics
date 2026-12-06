#include "DiagSummary.H"
#include "mechanism.H"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>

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
    const auto star = name.find('*');
    if (star == std::string::npos) {
      out.push_back(name);
      continue;
    }
    if (species.empty()) {
      CKSYMS_STR(species);
    }
    for (const auto& sp : species) {
      out.push_back(name.substr(0, star) + sp + name.substr(star + 1));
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
// Over the cells kept by the masks: the total fluid volume, and for
// component a_comp the sums of v V, |v| V and v^2 V and the max of |v|.
struct Moments
{
  amrex::Real volume{0.0};
  amrex::Real sum{0.0};
  amrex::Real sumAbs{0.0};
  amrex::Real sumSq{0.0};
  amrex::Real maxAbs{0.0};
};

Moments
maskedMoments(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<DiagBase::LevelCells>& a_cells,
  int a_comp)
{
  amrex::Real sums[4] = {0.0, 0.0, 0.0, 0.0};
  amrex::Real maxAbs = 0.0;
  for (int lev = 0; lev < static_cast<int>(a_state.size()); ++lev) {
    auto const& sarrs = a_state[lev]->const_arrays();
    auto const& marrs = a_cells[lev].mask.const_arrays();
    auto const& varrs = a_cells[lev].volume.const_arrays();
    const auto r = amrex::ParReduce(
      amrex::TypeList<
        amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
        amrex::ReduceOpSum, amrex::ReduceOpMax>{},
      amrex::TypeList<
        amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      *a_state[lev], amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept
        -> amrex::GpuTuple<
          amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real> {
        if (marrs[box_no](i, j, k) == 0) {
          return {0.0, 0.0, 0.0, 0.0, 0.0};
        }
        const amrex::Real vol = varrs[box_no](i, j, k);
        const amrex::Real v = sarrs[box_no](i, j, k, a_comp);
        return {vol, v * vol, std::abs(v) * vol, v * v * vol, std::abs(v)};
      });
    sums[0] += amrex::get<0>(r);
    sums[1] += amrex::get<1>(r);
    sums[2] += amrex::get<2>(r);
    sums[3] += amrex::get<3>(r);
    maxAbs = amrex::max(maxAbs, amrex::get<4>(r));
  }
  amrex::ParallelDescriptor::ReduceRealSum(sums, 4);
  amrex::ParallelDescriptor::ReduceRealMax(maxAbs);
  Moments m;
  m.volume = sums[0];
  m.sum = sums[1];
  m.sumAbs = sums[2];
  m.sumSq = sums[3];
  m.maxAbs = maxAbs;
  return m;
}
} // namespace

DiagSummary::Summary
DiagSummary::compute(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar) const
{
  const auto cells = levelCells(a_state);
  Summary s;
  for (const auto& f : m_integrals) {
    s.integrals.push_back(
      maskedMoments(a_state, cells, getFieldIndex(f, a_stateVar)).sum);
  }
  for (const auto& f : m_extrema) {
    s.extrema.push_back(
      maskedMinMax(a_state, cells, getFieldIndex(f, a_stateVar)));
  }
  for (const auto& f : m_norms) {
    const Moments m =
      maskedMoments(a_state, cells, getFieldIndex(f, a_stateVar));
    // No cells (all filtered out): zero norms rather than NaN
    const amrex::Real inv = m.volume > 0.0 ? 1.0 / m.volume : 0.0;
    s.norms.push_back({m.sumAbs * inv, std::sqrt(m.sumSq * inv), m.maxAbs});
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
