#include <AMReX.H>
#include <AMReX_Print.H>
#include "Utilities.H"
#include "Table.H"
#include "BlackBoxFunction.H"
#include "DiagSummary.H"
#include "DiagPDF.H"
#include "DiagConditional.H"
#include "mechanism.H"

#include <cmath>
#include <cstdio>
#include <limits>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <numeric>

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

  AMREX_ALWAYS_ASSERT(DiagBase::create("DiagSummary") != nullptr);
  DiagSummary summary;
  summary.init("summary_test", file);
  summary.prepare(2, geoms, grids, dmaps, vars);
  const auto s = summary.compute(statePtrs, vars);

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
  summary.processDiag(3, 0.5, statePtrs, vars);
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
    DiagSummary empty;
    empty.init("summary_empty", "summary_empty");
    empty.prepare(2, geoms, grids, dmaps, vars);
    const auto e = empty.compute(statePtrs, vars);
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
  const auto n = summary.compute(statePtrs, vars);
  AMREX_ALWAYS_ASSERT(std::isnan(n.integrals[0]));
  AMREX_ALWAYS_ASSERT(close(n.integrals[1], -3.0));
  AMREX_ALWAYS_ASSERT(std::isnan(n.extrema[0].first));
  AMREX_ALWAYS_ASSERT(std::isnan(n.extrema[0].second));
  AMREX_ALWAYS_ASSERT(std::isnan(n.norms[1][2]));
  AMREX_ALWAYS_ASSERT(close(n.norms[0][2], 3.0));

  // "(*)" stands for each species; a bare '*' (CH2*) is part of a name
  amrex::Vector<std::string> species;
  CKSYMS_STR(species);
  const auto names =
    DiagSummary::expandSpecies({"T", "Y(*)", "X(*)_(*)", "Y(CH2*)"});
  AMREX_ALWAYS_ASSERT(names.size() == 2 + 2 * NUM_SPECIES);
  AMREX_ALWAYS_ASSERT(names[1] == "Y(" + species[0] + ")");
  AMREX_ALWAYS_ASSERT(
    names[1 + NUM_SPECIES] == "X(" + species[0] + ")_(" + species[0] + ")");
  AMREX_ALWAYS_ASSERT(names.back() == "Y(CH2*)");
}

// DiagPDF and DiagConditional over several variables, on the DiagSummary
// hierarchy with x, y and h = x + y at the cell centres. Bins of width 1/4
// (or 1/2) hold whole cells of both levels, so the bin volumes are exact.
void
testDiagBinning()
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
    state[lev].define(grids[lev], dmaps[lev], 3, 0);
    const auto plo = geoms[lev].ProbLoArray();
    const auto dx = geoms[lev].CellSizeArray();
    auto const& arrs = state[lev].arrays();
    amrex::ParallelFor(
      state[lev],
      [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
        const amrex::Real x = plo[0] + (i + 0.5) * dx[0];
        const amrex::Real y = plo[1] + (j + 0.5) * dx[1];
        arrs[box_no](i, j, k, 0) = x;
        arrs[box_no](i, j, k, 1) = y;
        arrs[box_no](i, j, k, 2) = x + y;
      });
  }
  amrex::Gpu::streamSynchronize();
  const auto statePtrs = amrex::GetVecOfConstPtrs(state);
  const amrex::Vector<std::string> vars{"x", "y", "h"};

  // Joint PDF of (x, y): uniform, 1 in every bin
  {
    amrex::ParmParse pp("pdf_xy");
    pp.add("int", 1);
    pp.addarr("field_names", amrex::Vector<std::string>{"x", "y"});
    pp.add("nBins", 4);
    pp.addarr("range", amrex::Vector<amrex::Real>{0.0, 1.0, 0.0, 1.0});
    DiagPDF pdf;
    pdf.init("pdf_xy", "pdf_xy");
    pdf.prepare(2, geoms, grids, dmaps, vars);
    const auto w = pdf.binWeights(statePtrs, vars);
    AMREX_ALWAYS_ASSERT(w.size() == 16);
    for (const auto v : w) {
      AMREX_ALWAYS_ASSERT(close(v, 1.0 / 16.0));
    }
    // The file: a header, 4 blocks of 4 rows, PDF = 1
    pdf.processDiag(7, 0.0, statePtrs, vars);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::ifstream in("pdf_xy000007.dat");
      std::string line;
      std::getline(in, line);
      std::istringstream hs(line);
      std::string a, b, c;
      hs >> a >> b >> c;
      AMREX_ALWAYS_ASSERT(a == "x" && b == "y" && c == "x_y_PDF");
      int rows = 0;
      int blanks = 0;
      while (std::getline(in, line)) {
        if (line.empty()) {
          ++blanks;
          continue;
        }
        std::istringstream ls(line);
        amrex::Real cx, cy, p;
        ls >> cx >> cy >> p;
        AMREX_ALWAYS_ASSERT(close(p, 1.0, 1e-7));
        // The first variable fastest
        AMREX_ALWAYS_ASSERT(close(cx, 0.125 + 0.25 * (rows % 4)));
        AMREX_ALWAYS_ASSERT(close(cy, 0.125 + 0.25 * (rows / 4)));
        ++rows;
      }
      AMREX_ALWAYS_ASSERT(rows == 16 && blanks == 4);
      std::remove("pdf_xy000007.dat");
    }
  }

  // Joint PDF of (x, x): on the diagonal only, 4 there (nBins per variable)
  {
    amrex::ParmParse pp("pdf_xx");
    pp.add("int", 1);
    pp.addarr("field_names", amrex::Vector<std::string>{"x", "x"});
    pp.addarr("nBins", amrex::Vector<int>{4, 4});
    pp.addarr("range", amrex::Vector<amrex::Real>{0.0, 1.0, 0.0, 1.0});
    DiagPDF pdf;
    pdf.init("pdf_xx", "pdf_xx");
    pdf.prepare(2, geoms, grids, dmaps, vars);
    const auto w = pdf.binWeights(statePtrs, vars);
    for (int n = 0; n < 16; ++n) {
      const bool diagonal = n % 4 == n / 4;
      AMREX_ALWAYS_ASSERT(close(w[n] + 1.0, diagonal ? 1.25 : 1.0));
    }
  }

  // The flattening
  {
    amrex::ParmParse pp("bins_32");
    pp.addarr("nBins", amrex::Vector<int>{3, 2});
    DiagBinsND bins;
    bins.init(pp, 2);
    AMREX_ALWAYS_ASSERT(bins.size() == 6);
    AMREX_ALWAYS_ASSERT(bins.dimIndex(4, 0) == 1 && bins.dimIndex(4, 1) == 1);
    AMREX_ALWAYS_ASSERT(bins.endOfBlock(2) && !bins.endOfBlock(3));
  }

  // A uniform variable (u = 0) next to x: all in one of its bins, and x's
  // distribution kept
  {
    amrex::Vector<amrex::MultiFab> uniform(2);
    for (int lev = 0; lev < 2; ++lev) {
      uniform[lev].define(grids[lev], dmaps[lev], 2, 0);
      amrex::MultiFab::Copy(uniform[lev], state[lev], 0, 0, 1, 0);
      uniform[lev].setVal(0.0, 1, 1);
    }
    const auto uniformPtrs = amrex::GetVecOfConstPtrs(uniform);
    const amrex::Vector<std::string> uVars{"x", "u"};
    amrex::ParmParse pp("pdf_xu");
    pp.add("int", 1);
    pp.addarr("field_names", uVars);
    pp.addarr("nBins", amrex::Vector<int>{2, 3});
    DiagPDF pdf;
    pdf.init("pdf_xu", "pdf_xu");
    pdf.prepare(2, geoms, grids, dmaps, uVars);
    const auto w = pdf.binWeights(uniformPtrs, uVars);
    AMREX_ALWAYS_ASSERT(pdf.bins().binVolume(0) > 0.0);
    for (int n = 0; n < 6; ++n) {
      AMREX_ALWAYS_ASSERT(close(w[n], n / 2 == 1 ? 0.5 : 0.0));
    }

    amrex::ParmParse ppc("cond_xu");
    ppc.add("int", 1);
    ppc.add("conditional_type", std::string("Average"));
    ppc.addarr("condition_field_names", uVars);
    ppc.addarr("nBins", amrex::Vector<int>{2, 3});
    ppc.addarr("field_names", amrex::Vector<std::string>{"x"});
    DiagConditional cond;
    cond.init("cond_xu", "cond_xu");
    cond.prepare(2, geoms, grids, dmaps, uVars);
    const auto d = cond.compute(uniformPtrs, uVars);
    AMREX_ALWAYS_ASSERT(close(d.cond()[2], 0.25));
    AMREX_ALWAYS_ASSERT(close(d.cond()[3], 0.75));
    AMREX_ALWAYS_ASSERT(close(d.condVol()[2] + d.condVol()[3], 1.0));
  }

  // Logarithmic bins: e = 10^(-4 x), where x > 1/4, else 0, next to x. Cells of
  // e = 0 are in no bin; one decade of e per 1/4 of x.
  {
    amrex::Vector<amrex::MultiFab> decades(2);
    for (int lev = 0; lev < 2; ++lev) {
      decades[lev].define(grids[lev], dmaps[lev], 3, 0);
      auto const& arrs = decades[lev].arrays();
      auto const& xs = state[lev].const_arrays();
      amrex::ParallelFor(
        decades[lev],
        [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
          const amrex::Real x = xs[box_no](i, j, k, 0);
          arrs[box_no](i, j, k, 0) = x;
          arrs[box_no](i, j, k, 1) =
            x > 0.25 ? std::pow(amrex::Real(10.0), -4 * x) : 0.0;
          arrs[box_no](i, j, k, 2) = 0.0;
        });
    }
    amrex::Gpu::streamSynchronize();
    const auto decadesPtrs = amrex::GetVecOfConstPtrs(decades);
    const amrex::Vector<std::string> eVars{"x", "e", "zero"};

    amrex::ParmParse pp("pdf_xe");
    pp.add("int", 1);
    pp.addarr("field_names", amrex::Vector<std::string>{"x", "e"});
    pp.add("nBins", 4);
    pp.addarr("range", amrex::Vector<amrex::Real>{0.0, 1.0, 1e-4, 1.0});
    pp.addarr("log_scale", amrex::Vector<int>{0, 1});
    DiagPDF pdf;
    pdf.init("pdf_xe", "pdf_xe");
    pdf.prepare(2, geoms, grids, dmaps, eVars);
    const auto w = pdf.binWeights(decadesPtrs, eVars);
    for (int n = 0; n < 16; ++n) {
      const bool filled = n % 4 > 0 && n % 4 + n / 4 == 3;
      AMREX_ALWAYS_ASSERT(close(w[n], filled ? 0.25 : 0.0));
    }
    const auto& e = pdf.bins().dims[1];
    AMREX_ALWAYS_ASSERT(close(e.center(0), std::sqrt(1e-7), 1e-10));
    AMREX_ALWAYS_ASSERT(close(e.binWidth(3), 0.9, 1e-10));
    AMREX_ALWAYS_ASSERT(close(pdf.bins().binVolume(1), 0.25 * 9e-4, 1e-10));

    // The range from the data: every positive value is in a bin, the smallest
    // and the largest included
    amrex::ParmParse ppe("pdf_e");
    ppe.add("int", 1);
    ppe.add("field_name", std::string("e"));
    ppe.add("nBins", 7);
    ppe.add("log_scale", 1);
    DiagPDF pdfE;
    pdfE.init("pdf_e", "pdf_e");
    pdfE.prepare(2, geoms, grids, dmaps, eVars);
    const auto wE = pdfE.binWeights(decadesPtrs, eVars);
    AMREX_ALWAYS_ASSERT(
      close(std::accumulate(wE.begin(), wE.end(), amrex::Real(0.0)), 0.75));
    AMREX_ALWAYS_ASSERT(wE.front() > 0.0 && wE.back() > 0.0);

    // No positive value at all: empty bins, of a finite width
    amrex::ParmParse ppz("pdf_zero");
    ppz.add("int", 1);
    ppz.add("field_name", std::string("zero"));
    ppz.add("nBins", 2);
    ppz.add("log_scale", 1);
    DiagPDF pdfZ;
    pdfZ.init("pdf_zero", "pdf_zero");
    pdfZ.prepare(2, geoms, grids, dmaps, eVars);
    const auto wZ = pdfZ.binWeights(decadesPtrs, eVars);
    AMREX_ALWAYS_ASSERT(wZ[0] == 0.0 && wZ[1] == 0.0);
    AMREX_ALWAYS_ASSERT(pdfZ.bins().binVolume(0) > 0.0);
  }

  // One variable, with the options of before: the same file as before
  {
    amrex::ParmParse pp("pdf_x");
    pp.add("int", 1);
    pp.add("field_name", std::string("x"));
    pp.add("nBins", 4);
    pp.addarr("range", amrex::Vector<amrex::Real>{0.0, 1.0});
    DiagPDF pdf;
    pdf.init("pdf_x", "pdf_x");
    pdf.prepare(2, geoms, grids, dmaps, vars);
    pdf.processDiag(1, 0.0, statePtrs, vars);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::ifstream in("pdf_x000001.dat");
      std::string header;
      std::string row;
      std::getline(in, header);
      std::getline(in, row);
      std::ostringstream h;
      h << std::setw(16) << "x" << " " << std::setw(16) << "x_PDF";
      AMREX_ALWAYS_ASSERT(header == h.str());
      std::ostringstream r;
      r << std::setprecision(8) << std::scientific << std::setw(16) << 0.125
        << " " << std::setw(16) << 1.0;
      AMREX_ALWAYS_ASSERT(row == r.str());
      std::remove("pdf_x000001.dat");
    }
  }

  // h conditioned on (x, y), 2 x 2 bins: in the first, <h> = 1/2 over a
  // volume of 1/4, <x> = 1/4; its integral 1/8
  {
    amrex::ParmParse pp("cond_xy");
    pp.add("int", 1);
    pp.add("conditional_type", std::string("Average"));
    pp.addarr("condition_field_names", amrex::Vector<std::string>{"x", "y"});
    pp.add("nBins", 2);
    pp.addarr("range", amrex::Vector<amrex::Real>{0.0, 1.0, 0.0, 1.0});
    pp.addarr("field_names", amrex::Vector<std::string>{"h"});
    DiagConditional cond;
    cond.init("cond_xy", "cond_xy");
    cond.prepare(2, geoms, grids, dmaps, vars);
    const auto d = cond.compute(statePtrs, vars);
    AMREX_ALWAYS_ASSERT(d.nBins == 4 && d.nCond == 2);
    AMREX_ALWAYS_ASSERT(close(d.cond()[0], 0.5));
    AMREX_ALWAYS_ASSERT(close(d.cond()[3], 1.5));
    AMREX_ALWAYS_ASSERT(close(d.condVol()[1], 0.25));
    AMREX_ALWAYS_ASSERT(close(d.condAbs()[0], 0.25));     // <x>, bin 0
    AMREX_ALWAYS_ASSERT(close(d.condAbs()[4 + 2], 0.75)); // <y>, bin (0, 1)

    amrex::ParmParse ppi("cond_int");
    ppi.add("int", 1);
    ppi.add("conditional_type", std::string("Integral"));
    ppi.addarr("condition_field_names", amrex::Vector<std::string>{"x", "y"});
    ppi.add("nBins", 2);
    ppi.addarr("range", amrex::Vector<amrex::Real>{0.0, 1.0, 0.0, 1.0});
    ppi.addarr("field_names", amrex::Vector<std::string>{"h"});
    DiagConditional integral;
    integral.init("cond_int", "cond_int");
    integral.prepare(2, geoms, grids, dmaps, vars);
    const auto t = integral.compute(statePtrs, vars);
    AMREX_ALWAYS_ASSERT(close(t.cond()[0], 0.125));
    AMREX_ALWAYS_ASSERT(close(t.condAbs()[0], 0.0625));
  }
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
  AMREX_ALWAYS_ASSERT(amrex::almostEqual(outval, amrex::Real(3.60)));
  tabfunc_par.deallocate();
  amrex::Print() << "TabulatedFunction Tests passed\n";

  // Test Unit Conversions
  AMREX_ALWAYS_ASSERT(m2c::Length(1.0) == 100.0);
  AMREX_ALWAYS_ASSERT(c2m::Length(1.0, 2) == amrex::Real(1.0e-4));
  AMREX_ALWAYS_ASSERT(m2c::Mass(c2m::Mass(1.0)) == 1.0);
  AMREX_ALWAYS_ASSERT(m2c::Mu(1.0) == m2c::Mass(1.0) / m2c::Length(1.0));
  amrex::Print() << "Unit Conversion Tests Passed\n";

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
  amrex::Print() << "Locate Tests Passed\n";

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
  amrex::Print() << "Intersection Area Tests Passed\n";

  testDiagSummary();
  amrex::Print() << "DiagSummary Tests Passed\n";

  testDiagBinning();
  amrex::Print() << "DiagPDF/DiagConditional Tests Passed\n";

  amrex::Finalize();
  return 0;
}
