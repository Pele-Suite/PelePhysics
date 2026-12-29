#include "DiagBase.H"
#include "AMReX_MultiFabUtil.H"
#ifdef AMREX_USE_EB
#include "AMReX_EB2.H"
#endif

#include <algorithm>
#include <cmath>
#include <limits>

void
DiagBase::init(const std::string& a_prefix, std::string_view a_diagName)
{
  amrex::ParmParse pp(a_prefix);

  // IO
  pp.query("int", m_interval);
  pp.query("per", m_per);
  m_diagfile = a_diagName;
  pp.query("file", m_diagfile);
  AMREX_ASSERT(m_interval > 0 || m_per > 0.0);

  // Filters
  amrex::Vector<std::string> filterNames;
  pp.queryarr("filters", filterNames);
  m_filters.resize(filterNames.size());
  for (int n = 0; n < filterNames.size(); ++n) {
    m_filters[n].init(a_prefix + "." + filterNames[n]);
  }
}

void
DiagBase::prepare(
  int a_nlevels,
  const amrex::Vector<amrex::Geometry>& a_geoms,
  const amrex::Vector<amrex::BoxArray>& /*a_grids*/,
  const amrex::Vector<amrex::DistributionMapping>& /*a_dmap*/,
  const amrex::Vector<std::string>& a_varNames)
{
  if (first_time) {
    // Move the filter data to the device
    amrex::Vector<DiagFilterData> hostFilterData;
    for (auto& filter : m_filters) {
      filter.setup(a_varNames);
      hostFilterData.push_back(filter.m_fdata);
    }
    m_filterData.resize(hostFilterData.size());
    amrex::Gpu::copy(
      amrex::Gpu::hostToDevice, hostFilterData.begin(), hostFilterData.end(),
      m_filterData.begin());
    first_time = false;
  }

  m_geoms.resize(a_nlevels);
  m_refRatio.resize(a_nlevels - 1);
  for (int lev = 0; lev < a_nlevels; lev++) {
    m_geoms[lev] = a_geoms[lev];
    if (lev > 0) {
      for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        m_refRatio[lev - 1][d] = static_cast<int>(
          std::lround(a_geoms[lev - 1].CellSize(d) / a_geoms[lev].CellSize(d)));
      }
    }
  }
}

namespace {
bool
hasEB()
{
#ifdef AMREX_USE_EB
  return amrex::EB2::TopIndexSpaceIfPresent() != nullptr;
#else
  return false;
#endif
}

// Fill a_vfrac (and its ghost cells) with the EB volume fraction (an EB must
// be present)
void
fillVolumeFraction(const amrex::Geometry& a_geom, amrex::MultiFab& a_vfrac)
{
#ifdef AMREX_USE_EB
  amrex::EB2::TopIndexSpace()->getLevel(a_geom).fillVolFrac(a_vfrac, a_geom);
#else
  amrex::ignore_unused(a_geom, a_vfrac);
#endif
}
} // namespace

std::string
DiagBase::outputName(int a_nstep, amrex::Real a_time) const
{
  std::string name;
  if (m_interval > 0) {
    name = amrex::Concatenate(m_diagfile, a_nstep, 6);
  }
  if (m_per > 0.0) {
    name = m_diagfile + std::to_string(a_time);
  }
  return name;
}

amrex::Gpu::DeviceVector<int>
DiagBase::fieldIndices(
  const amrex::Vector<std::string>& a_names,
  const amrex::Vector<std::string>& a_varList)
{
  amrex::Vector<int> indices;
  for (const auto& name : a_names) {
    indices.push_back(getFieldIndex(name, a_varList));
  }
  amrex::Gpu::DeviceVector<int> indices_d(indices.size());
  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, indices.begin(), indices.end(),
    indices_d.begin());
  return indices_d;
}

void
DiagBase::checkLevel(int a_lev) const
{
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    a_lev >= 0 && a_lev < static_cast<int>(m_geoms.size()),
    "Diagnostics: level not set up by DiagBase::prepare");
}

amrex::iMultiFab
DiagBase::coveredMask(
  int a_lev,
  const amrex::BoxArray& a_grids,
  const amrex::DistributionMapping& a_dmap,
  const amrex::BoxArray* a_fineGrids,
  int a_nGrow,
  const amrex::MultiFab* a_vfrac) const
{
  checkLevel(a_lev);
  const amrex::Geometry& geom = m_geoms[a_lev];
  amrex::iMultiFab mask;
  if (a_fineGrids != nullptr) {
    checkLevel(a_lev + 1);
    mask = amrex::makeFineMask(
      a_grids, a_dmap, amrex::IntVect(a_nGrow), *a_fineGrids, m_refRatio[a_lev],
      geom.periodicity(), 1, 0);
  } else {
    mask.define(a_grids, a_dmap, 1, a_nGrow);
    mask.setVal(1);
  }

  amrex::MultiFab vfracLocal;
  if (a_vfrac == nullptr) {
    if (!hasEB()) {
      return mask;
    }
    vfracLocal.define(a_grids, a_dmap, 1, a_nGrow);
    fillVolumeFraction(geom, vfracLocal);
    a_vfrac = &vfracLocal;
  }
  AMREX_ALWAYS_ASSERT(a_vfrac->nGrowVect().allGE(amrex::IntVect(a_nGrow)));
  auto const& marrs = mask.arrays();
  auto const& vfarrs = a_vfrac->const_arrays();
  amrex::ParallelFor(
    mask, amrex::IntVect(a_nGrow),
    [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
      if (vfarrs[box_no](i, j, k) <= 0.0) {
        marrs[box_no](i, j, k) = 0;
      }
    });
  amrex::Gpu::streamSynchronize();
  return mask;
}

void
DiagBase::applyFilters(
  amrex::iMultiFab& a_mask,
  const amrex::MultiFab& a_data,
  int a_firstFilterComp) const
{
  const int nFilters = static_cast<int>(m_filters.size());
  if (nFilters == 0) {
    return;
  }
  AMREX_ALWAYS_ASSERT(a_data.nGrowVect().allGE(a_mask.nGrowVect()));
  AMREX_ALWAYS_ASSERT(
    a_firstFilterComp < 0 || a_firstFilterComp + nFilters <= a_data.nComp());
  auto const& marrs = a_mask.arrays();
  auto const& darrs = a_data.const_arrays();
  const auto* fdata_p = m_filterData.data();
  amrex::ParallelFor(
    a_mask, a_mask.nGrowVect(),
    [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
      for (int f = 0; f < nFilters; ++f) {
        const int comp = a_firstFilterComp >= 0 ? a_firstFilterComp + f
                                                : fdata_p[f].m_filterVarIdx;
        const amrex::Real v = darrs[box_no](i, j, k, comp);
        if (v < fdata_p[f].m_low_val || v > fdata_p[f].m_high_val) {
          marrs[box_no](i, j, k) = 0;
        }
      }
    });
  amrex::Gpu::streamSynchronize();
}

amrex::Vector<DiagBase::LevelCells>
DiagBase::levelCells(const amrex::Vector<const amrex::MultiFab*>& a_state) const
{
  const int nlev = static_cast<int>(a_state.size());
  amrex::Vector<LevelCells> cells(nlev);
  for (int lev = 0; lev < nlev; ++lev) {
    checkLevel(lev);
    const amrex::MultiFab& state = *a_state[lev];
    const amrex::BoxArray& ba = state.boxArray();
    const amrex::DistributionMapping& dm = state.DistributionMap();
    amrex::MultiFab vfrac;
    if (hasEB()) {
      vfrac.define(ba, dm, 1, 0);
      fillVolumeFraction(m_geoms[lev], vfrac);
    }

    cells[lev].mask = coveredMask(
      lev, ba, dm, lev + 1 < nlev ? &a_state[lev + 1]->boxArray() : nullptr, 0,
      vfrac.ok() ? &vfrac : nullptr);
    applyFilters(cells[lev].mask, state);

    // Geometric volume (accounts for 2D-RZ) times the volume fraction
    cells[lev].volume.define(ba, dm, 1, 0);
    m_geoms[lev].GetVolume(cells[lev].volume);
    if (vfrac.ok()) {
      amrex::MultiFab::Multiply(cells[lev].volume, vfrac, 0, 0, 1, 0);
    }
  }
  return cells;
}

std::pair<amrex::Real, amrex::Real>
DiagBase::maskedMinMax(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<LevelCells>& a_cells,
  int a_comp,
  bool a_positive)
{
  amrex::Real vmin = std::numeric_limits<amrex::Real>::max();
  amrex::Real vmax = std::numeric_limits<amrex::Real>::lowest();
  for (int lev = 0; lev < static_cast<int>(a_state.size()); ++lev) {
    auto const& sarrs = a_state[lev]->const_arrays();
    auto const& marrs = a_cells[lev].mask.const_arrays();
    const auto mm = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMin, amrex::ReduceOpMax>{},
      amrex::TypeList<amrex::Real, amrex::Real>{}, *a_state[lev],
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept
        -> amrex::GpuTuple<amrex::Real, amrex::Real> {
        const amrex::Real v = sarrs[box_no](i, j, k, a_comp);
        if (marrs[box_no](i, j, k) == 0 || (a_positive && !(v > 0.0))) {
          return {
            std::numeric_limits<amrex::Real>::max(),
            std::numeric_limits<amrex::Real>::lowest()};
        }
        return {v, v};
      });
    vmin = amrex::min(vmin, amrex::get<0>(mm));
    vmax = amrex::max(vmax, amrex::get<1>(mm));
  }
  amrex::Real mm[2] = {-vmin, vmax};
  amrex::ParallelDescriptor::ReduceRealMax(mm, 2);
  return {-mm[0], mm[1]};
}

bool
DiagBase::doDiag(const amrex::Real& /*a_time*/, int a_nstep)
{
  // TODO: using a_time (per)
  return m_interval > 0 && a_nstep % m_interval == 0;
}

void
DiagBase::addVars(amrex::Vector<std::string>& a_varList)
{
  for (const auto& filter : m_filters) {
    a_varList.push_back(filter.m_filterVar);
  }
}

int
DiagBase::getFieldIndex(
  const std::string& a_field, const amrex::Vector<std::string>& a_varList)
{
  for (int n{0}; n < a_varList.size(); ++n) {
    if (a_varList[n] == a_field) {
      return n;
    }
  }
  amrex::Abort("Field : " + a_field + " wasn't found in available fields");
  return -1;
}

void
DiagBins::setRange(amrex::Real a_low, amrex::Real a_high)
{
  if (a_low > a_high) {
    a_low = a_high = logScale ? 1.0 : 0.0;
  }
  const auto update = [&]() {
    low = a_low;
    high = a_high;
    origin = toCoord(low);
    width = (toCoord(high) - origin) / nBins;
  };
  update();
  if (width <= 0.0) {
    const amrex::Real half =
      logScale ? 0.5 : amrex::max<amrex::Real>(0.5, 1e-3 * std::abs(low));
    a_low = fromCoord(origin - half);
    a_high = fromCoord(origin + half);
    update();
  }
}

namespace {
// Option a_key, given as one value for every variable or one per variable
amrex::Vector<int>
perVariable(
  const amrex::ParmParse& a_pp,
  const std::string& a_key,
  int a_ndim,
  bool a_required)
{
  amrex::Vector<int> values{0};
  if (a_required) {
    a_pp.getarr(a_key, values);
  } else {
    a_pp.queryarr(a_key, values);
  }
  if (values.size() == 1) {
    values.resize(a_ndim, values[0]);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    values.size() == a_ndim,
    "Diagnostics: " + a_key + " takes one value, or one per binned variable");
  return values;
}
} // namespace

void
DiagBinsND::init(
  const amrex::ParmParse& a_pp,
  const std::string& a_key,
  const std::string& a_listKey)
{
  std::string name;
  a_pp.query(a_key, name);
  a_pp.queryarr(a_listKey, names);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    name.empty() != names.empty(),
    "Diagnostics: give " + a_key + " or " + a_listKey);
  if (!name.empty()) {
    names = {name};
  }
  const int nVars = static_cast<int>(names.size());
  const auto nBins = perVariable(a_pp, "nBins", nVars, true);
  const auto logScale = perVariable(a_pp, "log_scale", nVars, false);
  amrex::Vector<amrex::Real> range;
  a_pp.queryarr("range", range);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    range.empty() || range.size() == 2 * nVars,
    "Diagnostics: range takes two values per binned variable");
  dims.assign(nVars, DiagBins{});
  // The flattened bin index is an int
  amrex::Long total = 1;
  for (int d = 0; d < nVars; ++d) {
    dims[d].nBins = nBins[d];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      dims[d].nBins > 0, "Diagnostics: nBins must be positive");
    total *= dims[d].nBins;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      total <= std::numeric_limits<int>::max(),
      "Diagnostics: too many bins (the product of nBins)");
    dims[d].logScale = logScale[d] != 0;
    if (!range.empty()) {
      const auto [low, high] = std::minmax(range[2 * d], range[2 * d + 1]);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !dims[d].logScale || low > 0.0,
        "Diagnostics: the range of a variable with log_scale must be positive");
      dims[d].setRange(low, high);
      dims[d].fromData = false;
    }
  }
}

int
DiagBinsND::size() const
{
  int n = 1;
  for (const auto& b : dims) {
    n *= b.nBins;
  }
  return n;
}

double
DiagBinsND::binVolume(int a_bin) const
{
  double v = 1.0;
  for (int d = 0; d < ndim(); ++d) {
    v *= dims[d].binWidth(dimIndex(a_bin, d));
  }
  return v;
}

int
DiagBinsND::dimIndex(int a_bin, int a_d) const
{
  for (int d = 0; d < a_d; ++d) {
    a_bin /= dims[d].nBins;
  }
  return a_bin % dims[a_d].nBins;
}

bool
DiagBinsND::endOfBlock(int a_bin) const
{
  return ndim() > 1 && dimIndex(a_bin, 0) == dims[0].nBins - 1;
}

DiagBinsView
DiagBinsND::prepare(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar,
  const amrex::Vector<DiagBase::LevelCells>& a_cells)
{
  for (int d = 0; d < ndim(); ++d) {
    auto& b = dims[d];
    b.comp = DiagBase::getFieldIndex(names[d], a_stateVar);
    if (b.fromData) {
      const auto [low, high] =
        DiagBase::maskedMinMax(a_state, a_cells, b.comp, b.logScale);
      b.setRange(low, high);
    }
  }
  m_dims_d.resize(dims.size());
  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, dims.begin(), dims.end(), m_dims_d.begin());
  return {.bins = m_dims_d.data(), .ndim = ndim()};
}
