#include <AMReX.H>
#include <AMReX_Print.H>
#include "Utilities.H"
#include "Table.H"
#include "BlackBoxFunction.H"
#include "DiagSummary.H"
#include "mechanism.H"

#include <cmath>
#include <cstdio>
#include <limits>
#include <fstream>
#include <sstream>

namespace m2c = pele::physics::utilities::mks2cgs;
namespace c2m = pele::physics::utilities::cgs2mks;

namespace {
bool
close(amrex::Real a, amrex::Real b, amrex::Real rtol = 1e-12)
{
  return std::abs(a - b) <= rtol * std::max(std::abs(a), std::abs(b));
}

// f = x + 2 and g = -3 at the cell centres
void
fillSummaryFields(amrex::MultiFab& a_mf, const amrex::Geometry& a_geom)
{
  const auto plo = a_geom.ProbLoArray();
  const auto dx = a_geom.CellSizeArray();
  auto const& arrs = a_mf.arrays();
  amrex::ParallelFor(
    a_mf, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
      arrs[box_no](i, j, k, 0) = plo[0] + (i + 0.5) * dx[0] + 2.0;
      arrs[box_no](i, j, k, 1) = -3.0;
    });
  amrex::Gpu::streamSynchronize();
}

// DiagSummary on two levels: [0,1]^d at 16^d cells, refined by 2 on
// [1/4,3/4]^d, so that the extrema are on the coarse level and the fine
// level hides the coarse cells under it.
void
testDiagSummary()
{
  const amrex::RealBox rb(
    {AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(1.0, 1.0, 1.0)});
  const amrex::Array<int, AMREX_SPACEDIM> notPeriodic{AMREX_D_DECL(0, 0, 0)};
  const amrex::Box dom0(amrex::IntVect(0), amrex::IntVect(15));
  const amrex::Vector<amrex::Geometry> geoms{
    amrex::Geometry(dom0, rb, amrex::CoordSys::cartesian, notPeriodic),
    amrex::Geometry(
      amrex::refine(dom0, 2), rb, amrex::CoordSys::cartesian, notPeriodic)};
  amrex::Vector<amrex::BoxArray> grids{
    amrex::BoxArray(dom0),
    amrex::BoxArray(amrex::Box(amrex::IntVect(8), amrex::IntVect(23)))};
  amrex::Vector<amrex::DistributionMapping> dmaps;
  amrex::Vector<amrex::MultiFab> state(2);
  for (int lev = 0; lev < 2; ++lev) {
    grids[lev].maxSize(8);
    dmaps.emplace_back(grids[lev]);
    state[lev].define(grids[lev], dmaps[lev], 2, 0);
    fillSummaryFields(state[lev], geoms[lev]);
  }
  const auto statePtrs = amrex::GetVecOfConstPtrs(state);
  const amrex::Vector<std::string> vars{"f", "g"};

  amrex::ParmParse pp("summary_test");
  pp.add("int", 1);
  pp.addarr("integrals", amrex::Vector<std::string>{"f", "g"});
  pp.addarr("extrema", amrex::Vector<std::string>{"f"});
  pp.addarr("norms", amrex::Vector<std::string>{"g", "f"});
  const std::string file = "summary_test";
  std::remove((file + ".csv").c_str());

  auto diag = DiagBase::create("DiagSummary");
  diag->init("summary_test", file);
  diag->prepare(2, geoms, grids, dmaps, vars);
  const auto* summary = dynamic_cast<const DiagSummary*>(diag.get());
  AMREX_ALWAYS_ASSERT(summary != nullptr);
  const auto s = summary->compute(statePtrs, vars);

  // The midpoint rule integrates x + 2 exactly; the extrema are at the
  // centres of the outermost coarse cells.
  const amrex::Real h0 = 1.0 / 16.0;
  const amrex::Real h1 = 1.0 / 32.0;
  AMREX_ALWAYS_ASSERT(close(s.integrals[0], 2.5));
  AMREX_ALWAYS_ASSERT(close(s.integrals[1], -3.0));
  AMREX_ALWAYS_ASSERT(close(s.extrema[0].first, 2.0 + 0.5 * h0));
  AMREX_ALWAYS_ASSERT(close(s.extrema[0].second, 3.0 - 0.5 * h0));
  AMREX_ALWAYS_ASSERT(close(s.norms[0][0], 3.0));
  AMREX_ALWAYS_ASSERT(close(s.norms[0][1], 3.0));
  AMREX_ALWAYS_ASSERT(close(s.norms[0][2], 3.0));
  AMREX_ALWAYS_ASSERT(close(s.norms[1][0], 2.5));
  // The midpoint rule's error on (x + 2)^2 in a cell of width h is
  // h^2 / 12 times its volume: 19/3 less that, over each level's cells
  const amrex::Real fineVolume = std::pow(0.5, AMREX_SPACEDIM);
  const amrex::Real l2sq =
    19.0 / 3.0 - ((1.0 - fineVolume) * h0 * h0 + fineVolume * h1 * h1) / 12.0;
  AMREX_ALWAYS_ASSERT(close(s.norms[1][1], std::sqrt(l2sq)));
  AMREX_ALWAYS_ASSERT(close(s.norms[1][2], 3.0 - 0.5 * h0));

  // The file: a header, then the row, at full precision
  diag->processDiag(3, 0.5, statePtrs, vars);
  if (amrex::ParallelDescriptor::IOProcessor()) {
    std::ifstream in(file + ".csv");
    std::string header;
    std::string row;
    std::getline(in, header);
    std::getline(in, row);
    AMREX_ALWAYS_ASSERT(
      header == "iter,time,int_f,int_g,min_f,max_f,L1_g,L2_g,Linf_g,"
                "L1_f,L2_f,Linf_f");
    std::stringstream ss(row);
    std::string cell;
    amrex::Vector<amrex::Real> values;
    while (std::getline(ss, cell, ',')) {
      values.push_back(std::stod(cell));
    }
    AMREX_ALWAYS_ASSERT(values.size() == 12);
    AMREX_ALWAYS_ASSERT(values[0] == 3.0 && values[1] == 0.5);
    AMREX_ALWAYS_ASSERT(values[2] == s.integrals[0]);
    std::remove((file + ".csv").c_str());
  }

  // No cells (a filter on g > 0 rejects them all): NaN extrema and norms,
  // integrals 0
  {
    amrex::ParmParse ppe("summary_empty");
    ppe.add("int", 1);
    ppe.addarr("integrals", amrex::Vector<std::string>{"f"});
    ppe.addarr("extrema", amrex::Vector<std::string>{"f"});
    ppe.addarr("norms", amrex::Vector<std::string>{"f"});
    ppe.addarr("filters", amrex::Vector<std::string>{"positive"});
    amrex::ParmParse ppf("summary_empty.positive");
    ppf.add("field_name", std::string("g"));
    ppf.add("value_greater", 0.0);
    auto empty = DiagBase::create("DiagSummary");
    empty->init("summary_empty", "summary_empty");
    empty->prepare(2, geoms, grids, dmaps, vars);
    const auto e =
      dynamic_cast<const DiagSummary*>(empty.get())->compute(statePtrs, vars);
    AMREX_ALWAYS_ASSERT(e.integrals[0] == 0.0);
    AMREX_ALWAYS_ASSERT(std::isnan(e.extrema[0].first));
    AMREX_ALWAYS_ASSERT(std::isnan(e.extrema[0].second));
    AMREX_ALWAYS_ASSERT(std::isnan(e.norms[0][1]));
  }

  // A NaN in one coarse cell (amrex::min and max would drop it): NaN
  // integral, extrema and norms
  for (amrex::MFIter mfi(state[0]); mfi.isValid(); ++mfi) {
    if (mfi.validbox().contains(amrex::IntVect(0))) {
      amrex::Real nanValue = std::numeric_limits<amrex::Real>::quiet_NaN();
      amrex::Gpu::htod_memcpy(
        state[0].array(mfi).ptr(amrex::IntVect(0), 0), &nanValue,
        sizeof(amrex::Real));
    }
  }
  const auto n = summary->compute(statePtrs, vars);
  AMREX_ALWAYS_ASSERT(std::isnan(n.integrals[0]));
  AMREX_ALWAYS_ASSERT(close(n.integrals[1], -3.0));
  AMREX_ALWAYS_ASSERT(std::isnan(n.extrema[0].first));
  AMREX_ALWAYS_ASSERT(std::isnan(n.extrema[0].second));
  AMREX_ALWAYS_ASSERT(std::isnan(n.norms[1][2]));
  AMREX_ALWAYS_ASSERT(close(n.norms[0][2], 3.0));

  // '*' stands for each species
  amrex::Vector<std::string> species;
  CKSYMS_STR(species);
  const auto names = DiagSummary::expandSpecies({"T", "Y(*)", "*_*"});
  AMREX_ALWAYS_ASSERT(names.size() == 1 + 2 * NUM_SPECIES);
  AMREX_ALWAYS_ASSERT(names[1] == "Y(" + species[0] + ")");
  AMREX_ALWAYS_ASSERT(names[1 + NUM_SPECIES] == species[0] + "_" + species[0]);
}
} // namespace

int
main(int argc, char* argv[])
{
  amrex::Initialize(argc, argv);

  // Test table interpolation
  pele::physics::TabulatedFunctionParams tabfunc_par;
  tabfunc_par.host_only_parm().parm_parse_prefix = "test";
  tabfunc_par.initialize();
  pele::physics::TabulatedFunction tabfunc(
    static_cast<const pele::physics::TabulatedFunctionData*>(
      &tabfunc_par.host_parm()));
  amrex::Real outval;
  const amrex::GpuArray<amrex::Real, 2> invals{1.0, 1.0};
  const std::string varname = "T";
  const int idxT =
    pele::physics::get_var_index(varname.c_str(), &tabfunc_par.host_parm());
  tabfunc.get_value(idxT, invals.data(), outval);
  AMREX_ALWAYS_ASSERT(amrex::almostEqual(outval, 3.60));
  tabfunc_par.deallocate();
  amrex::Print() << "TabulatedFunction Tests passed" << std::endl;

  // Test Unit Conversions
  AMREX_ALWAYS_ASSERT(m2c::Length(1.0) == 100.0);
  AMREX_ALWAYS_ASSERT(c2m::Length(1.0, 2) == 1.0e-4);
  AMREX_ALWAYS_ASSERT(m2c::Mass(c2m::Mass(1.0)) == 1.0);
  AMREX_ALWAYS_ASSERT(m2c::Mu(1.0) == m2c::Mass(1.0) / m2c::Length(1.0));
  amrex::Print() << "Unit Conversion Tests Passed" << std::endl;

  // Test locate function
  amrex::Array<amrex::Real, 5> sorted_data{0.0, 0.2, 0.5, 0.9, 1.0};
  int length = sorted_data.size();
  int idxlo = -1;
  amrex::Real x = -50.0;
  pele::physics::utilities::locate(sorted_data.data(), length, x, idxlo);
  AMREX_ALWAYS_ASSERT(idxlo == 0);
  x = 1.0;
  pele::physics::utilities::locate(sorted_data.data(), length, x, idxlo);
  AMREX_ALWAYS_ASSERT(idxlo == length - 1);
  x = 0.25;
  pele::physics::utilities::locate(sorted_data.data(), length, x, idxlo);
  AMREX_ALWAYS_ASSERT(idxlo == 1);
  amrex::Print() << "Locate Tests Passed" << std::endl;

  // Test rectangle circle intersection area
  // Quarter circle intersection
  amrex::Real x0 = 0.0;
  amrex::Real x1 = 1.0;
  amrex::Real y0 = 0.0;
  amrex::Real y1 = 1.0;
  amrex::Real cx = 1.0;
  amrex::Real cy = 1.0;
  amrex::Real r = 1.0;
  amrex::Real A1 = pele::physics::utilities::rectangle_circle_intersection_area(
    x0, x1, y0, y1, cx, cy, r);
  AMREX_ALWAYS_ASSERT(std::abs(A1 - 0.25 * M_PI) < 1e-14);
  // No intersection
  cx = 3.0;
  cy = 3.0;
  amrex::Real A2 = pele::physics::utilities::rectangle_circle_intersection_area(
    x0, x1, y0, y1, cx, cy, r);
  AMREX_ALWAYS_ASSERT(std::abs(A2) < 1e-14);
  // Square covered by circle
  r = 20.0;
  amrex::Real A3 = pele::physics::utilities::rectangle_circle_intersection_area(
    x0, x1, y0, y1, cx, cy, r);
  AMREX_ALWAYS_ASSERT(std::abs(A3 - 1.0) < 1e-14);
  amrex::Print() << "Intersection Area Tests Passed" << std::endl;

  testDiagSummary();
  amrex::Print() << "DiagSummary Tests Passed" << std::endl;

  amrex::Finalize();
  return 0;
}
