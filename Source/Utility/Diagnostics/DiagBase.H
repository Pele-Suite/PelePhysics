#ifndef DIAGBASE_H
#define DIAGBASE_H

#include <AMReX_ParmParse.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <cmath>
#include <utility>
#include "DiagFilter.H"
#include "Factory.H"

struct DiagBinsND;

class DiagBase : public pele::physics::Factory<DiagBase>
{
public:
  static std::string base_identifier() { return "DiagBase"; }

  virtual void init(const std::string& a_prefix, std::string_view a_diagName);

  virtual void close() = 0;

  bool needUpdate() const { return need_update; }

  virtual bool doDiag(const amrex::Real& a_time, int a_nstep);

  virtual void prepare(
    int a_nlevels,
    const amrex::Vector<amrex::Geometry>& a_geoms,
    const amrex::Vector<amrex::BoxArray>& a_grids,
    const amrex::Vector<amrex::DistributionMapping>& a_dmap,
    const amrex::Vector<std::string>& a_varNames);

  virtual void processDiag(
    int a_nstep,
    const amrex::Real& a_time,
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_varNames) = 0;

  virtual void addVars(amrex::Vector<std::string>& a_varList);

  static int getFieldIndex(
    const std::string& a_field, const amrex::Vector<std::string>& a_varList);

  // Helpers for the derived diagnostics (public: CUDA extended lambdas
  // cannot be enclosed in protected member functions). They need the
  // geometries set by DiagBase::prepare.

  // Mask of the cells of level a_lev to process, with a_nGrow ghost cells:
  // 0 where the cell is covered by level a_lev + 1 (a_fineGrids, nullptr on
  // the finest level) or by the EB, 1 elsewhere. a_vfrac, if given, holds
  // the volume fraction with at least a_nGrow ghost cells.
  amrex::iMultiFab coveredMask(
    int a_lev,
    const amrex::BoxArray& a_grids,
    const amrex::DistributionMapping& a_dmap,
    const amrex::BoxArray* a_fineGrids,
    int a_nGrow,
    const amrex::MultiFab* a_vfrac = nullptr) const;

  // Zero a_mask where a filter rejects the cell, including in ghost cells.
  // Filter f is read from component a_firstFilterComp + f of a_data, or from
  // its state index when a_firstFilterComp < 0.
  void applyFilters(
    amrex::iMultiFab& a_mask,
    const amrex::MultiFab& a_data,
    int a_firstFilterComp = -1) const;

  // Per level, the cells to process (coveredMask and applyFilters) and their
  // fluid volume: the geometric volume (which accounts for 2D-RZ) times the
  // EB volume fraction.
  struct LevelCells
  {
    amrex::iMultiFab mask;
    amrex::MultiFab volume;
  };
  amrex::Vector<LevelCells>
  levelCells(const amrex::Vector<const amrex::MultiFab*>& a_state) const;

  // Min and max of component a_comp over the cells kept by the masks, with
  // a_positive over those where it is > 0 (min > max without any)
  static std::pair<amrex::Real, amrex::Real> maskedMinMax(
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<LevelCells>& a_cells,
    int a_comp,
    bool a_positive = false);

  // Set the ranges of a_bins taken from the data, a_vars being its variables
  static void setRangesFromData(
    DiagBinsND& a_bins,
    const amrex::Vector<std::string>& a_vars,
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar,
    const amrex::Vector<LevelCells>& a_cells);

protected:
  // Output name for the current call: the file prefix with the step number
  // (int) or the time (per)
  std::string outputName(int a_nstep, amrex::Real a_time) const;

  // Indices in a_varList of the fields a_names, on the device
  static amrex::Gpu::DeviceVector<int> fieldIndices(
    const amrex::Vector<std::string>& a_names,
    const amrex::Vector<std::string>& a_varList);

  void checkLevel(int a_lev) const;

  std::string m_diagfile;
  int m_verbose{0};
  amrex::Real m_per{-1.0};
  int m_interval{-1};
  bool need_update{true};
  bool first_time{true};
  amrex::Vector<DiagFilter> m_filters{};
  amrex::Gpu::DeviceVector<DiagFilterData> m_filterData;
  // Set by prepare
  amrex::Vector<amrex::Geometry> m_geoms;
  amrex::Vector<amrex::IntVect> m_refRatio;
};

// Bins of one variable of a PDF or of conditional statistics: nBins bins over
// the range given by the `range` option or, by default, by the min/max of the
// binned variable over the processed cells (fromData). They have equal widths
// in the variable or, with logScale, in its logarithm: values <= 0 are then in
// no bin.
struct DiagBins
{
  int nBins{-1};
  amrex::Real low{0.0};
  amrex::Real high{0.0};
  bool fromData{true};
  bool logScale{false};
  // Lower bound and bin width, in the logarithm with logScale
  amrex::Real origin{0.0};
  amrex::Real width{0.0};

  // Set the range (> 0 with logScale), nBins and logScale being set. One
  // without width (a uniform variable) is widened around its value, or no cell
  // would be in any bin. a_low > a_high, when no cell was kept, gives an
  // arbitrary range.
  void setRange(amrex::Real a_low, amrex::Real a_high);

  // Centre of bin a_n: with logScale, the geometric mean of its bounds
  amrex::Real center(int a_n) const noexcept
  {
    const amrex::Real x = origin + (a_n + 0.5) * width;
    return logScale ? std::exp(x) : x;
  }

  // Width of bin a_n in the variable itself
  double binWidth(int a_n) const noexcept
  {
    const double w = width;
    return logScale ? std::exp(origin + a_n * w) * std::expm1(w) : w;
  }

  // Bin of a_v (the upper bound belongs to the last bin), -1 when a_v is
  // outside the range
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
  index(amrex::Real a_v) const noexcept
  {
    // Written so that NaN, for which every comparison is false, also gives -1.
    // On a_v and not on its logarithm, whose rounding can differ on the device
    if (a_v >= low && a_v <= high) {
      const amrex::Real x = ((logScale ? std::log(a_v) : a_v) - origin) / width;
      return amrex::Clamp(static_cast<int>(x), 0, nBins - 1);
    }
    return -1;
  }
};

// The bins of a DiagBinsND on the device: the bin of a cell from the values
// of its binned variables
struct DiagBinsView
{
  const DiagBins* bins{nullptr};
  int ndim{0};

  // Bin of the values a_value(d), d < ndim (the first variable's bin
  // fastest), -1 when one of them is outside its range
  template <typename F>
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
  index(const F& a_value) const noexcept
  {
    int bin = 0;
    int stride = 1;
    for (int d = 0; d < ndim; ++d) {
      const int b = bins[d].index(a_value(d));
      if (b < 0) {
        return -1;
      }
      bin += b * stride;
      stride *= bins[d].nBins;
    }
    return bin;
  }
};

// Bins over any number of variables: the product of one DiagBins per
// variable, flattened with the first variable's bin fastest. Options:
//   nBins = n | n_1 ... n_ndim   bins of every variable, or of each
//   range = lo_1 hi_1 ... lo_ndim hi_ndim
//                                [OPT, DEF=min/max over the processed cells]
//   log_scale = 0|1 | ...        [OPT, DEF=0] bins of equal width in the
//                                logarithm, of every variable or of each; the
//                                default range is then that of the values > 0
struct DiagBinsND
{
  amrex::Vector<DiagBins> dims;

  // Read nBins and range for a_ndim variables
  void init(const amrex::ParmParse& a_pp, int a_ndim);

  int ndim() const { return static_cast<int>(dims.size()); }

  // Number of bins: the product of every variable's
  int size() const;

  // Volume of bin a_bin in the space of the variables: the product of its
  // widths, in double since small widths can take it out of a float's range
  double binVolume(int a_bin) const;

  // Bin a_bin's bin of variable a_d
  int dimIndex(int a_bin, int a_d) const;

  // Whether bin a_bin is the last of a block of variable 0's bins, followed
  // by a blank line in the files (for gnuplot's splot)
  bool endOfBlock(int a_bin) const;

  // Copy the bins (their ranges set) to the device; the view is valid until
  // the next upload
  DiagBinsView upload();

private:
  amrex::Gpu::DeviceVector<DiagBins> m_dims_d;
};

#endif
