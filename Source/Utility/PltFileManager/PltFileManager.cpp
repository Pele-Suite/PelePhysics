#include <PltFileManager.H>
#include <AMReX_VisMF.H>
#include <PltFileManagerBCFill.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <utility>

using namespace amrex;

namespace pele::physics::pltfilemanager {

namespace {
const std::string level_prefix{"Level_"};
}

void
GotoNextLine(std::istream& is)
{
  constexpr std::streamsize bl_ignore_max{100000};
  is.ignore(bl_ignore_max, '\n');
}

PltFileManager::PltFileManager(std::string a_pltFile)
  : m_pltFile{std::move(a_pltFile)}
{
  // Get the plt metadata and resize part of the data vectors
  const std::string pltFileHeader(m_pltFile + "/Header");
  readGenericPlotfileHeader(pltFileHeader);

  // Resize the actual data container
  m_grids.resize(m_nlevels);
  m_dmaps.resize(m_nlevels);
  m_data.resize(m_nlevels);

  // Read the pltfile metadata only
  readPlotFileMetaData();
}

void
PltFileManager::readGenericPlotfileHeader(const std::string& a_pltFileHeader)
{
  Vector<char> fileCharPtr;
  ParallelDescriptor::ReadAndBcastFile(a_pltFileHeader, fileCharPtr);
  std::string fileCharPtrString(fileCharPtr.dataPtr());
  std::istringstream is(fileCharPtrString, std::istringstream::in);

  std::string line, word;

  // Title line
  std::getline(is, line);

  // Number of variables
  m_nvars = 0;
  is >> m_nvars;
  GotoNextLine(is);

  // Extract variables names
  m_vars.resize(m_nvars);
  for (int n = 0; n < m_nvars; n++) {
    is >> m_vars[n];
    GotoNextLine(is);
  }

  // Get and check space dimension
  int PLT_SPACEDIM = AMREX_SPACEDIM;
  is >> PLT_SPACEDIM;
  GotoNextLine(is);
  AMREX_ALWAYS_ASSERT(PLT_SPACEDIM == AMREX_SPACEDIM);

  // Simulation time
  is >> m_time;
  GotoNextLine(is);

  // Number of levels
  is >> m_nlevels;
  GotoNextLine(is);
  m_nlevels += 1; // Finest is stored, need to add 1

  // Setup geometry data
  m_geoms.resize(m_nlevels);
  m_refRatio.resize(m_nlevels - 1);

  // Level 0 geometry
  Real prob_lo[AMREX_SPACEDIM];
  Real prob_hi[AMREX_SPACEDIM];
  // Reads the a_n values of the next Header line into a_vals, aborting
  // when the line has another number of values or a non-numeric one
  auto readValues = [&](auto* a_vals, int a_n, const std::string& a_what) {
    std::getline(is, line);
    std::istringstream lis(line);
    int i = 0;
    while (i < a_n && lis >> a_vals[i]) {
      ++i;
    }
    if (i != a_n || lis >> word) {
      amrex::Abort(
        "PltFileManager: malformed " + a_what + " line in " + m_pltFile +
        "/Header: expected " + std::to_string(a_n) + " values");
    }
  };
  // Low and high coordinates of the domain bounding box
  readValues(prob_lo, AMREX_SPACEDIM, "prob_lo");
  readValues(prob_hi, AMREX_SPACEDIM, "prob_hi");

  // Set up PltFile domain real box
  RealBox rb(prob_lo, prob_hi);

  readValues(m_refRatio.data(), m_nlevels - 1, "ref_ratio");

  // Get levels Domains
  Vector<Box> Domains(m_nlevels);
  for (int lev = 0; lev < m_nlevels; ++lev) {
    is >> Domains[lev];
  }
  GotoNextLine(is);
  is >> m_nsteps;
  for (int lev = 0; lev < m_nlevels; ++lev) {
    GotoNextLine(is); // Skip dx line
  }

  // Coordinate system
  int coord_sys = 0;
  is >> coord_sys;
  GotoNextLine(is);

  // Populate the geometry vector, assume no periodicity
  Array<int, AMREX_SPACEDIM> perio({AMREX_D_DECL(0, 0, 0)});
  m_geoms[0] = Geometry(Domains[0], rb, coord_sys, perio);
  for (int lev = 1; lev < m_nlevels; ++lev) {
    m_geoms[lev] = refine(m_geoms[lev - 1], m_refRatio[lev - 1]);
  }
}

void
PltFileManager::readPlotFileMetaData()
{
  // Set BoxArray, DistMap on each level
  for (int lev = 0; lev < m_nlevels; ++lev) {
    readLevelBoxArray(lev, m_grids[lev]);
    m_dmaps[lev] = DistributionMapping(m_grids[lev]);
  }
}

void
PltFileManager::readPlotFileData()
{
  // Load the actual data
  // TODO: only load a subset of the pltfile variables
  for (int lev = 0; lev < m_nlevels; ++lev) {
    m_data[lev].define(m_grids[lev], m_dmaps[lev], m_nvars, 0);
    VisMF::Read(
      m_data[lev],
      MultiFabFileFullPrefix(lev, m_pltFile, level_prefix, "Cell"));
  }

  m_dataLoaded = true;
}

void
PltFileManager::readLevelBoxArray(int a_lev, BoxArray& a_grid)
{
  const std::string lvlHeader(
    m_pltFile + "/" + level_prefix + std::to_string(a_lev) + "/Cell_H");

  Vector<char> fileCharPtr;
  ParallelDescriptor::ReadAndBcastFile(lvlHeader, fileCharPtr);
  std::string fileCharPtrString(fileCharPtr.dataPtr());
  std::istringstream is(fileCharPtrString, std::istringstream::in);

  std::string line;

  std::getline(is, line); // Skip
  GotoNextLine(is);       // Skip
  GotoNextLine(is);       // Skip
  GotoNextLine(is);       // Skip
  a_grid.readFrom(is);
}

void
PltFileManager::fillPatchFromPlt(
  int a_lev,
  const Geometry& a_level_geom,
  int pltComp,
  int dataComp,
  int nComp,
  MultiFab& a_mf,
  int interp_type)
{
  // If we haven't yet, read the plot data on all levels
  if (!m_dataLoaded) {
    readPlotFileData();
  }

  if (a_lev == 0) {
    // Ensure that the provided level 0 geometry is contained in the one
    // we've read from the pltfile
    AMREX_ALWAYS_ASSERT(
      m_geoms[0].ProbDomain().contains(a_level_geom.ProbDomain(), 0.0000001));
  }

  Vector<BCRec> dummyBCRec(nComp);
  for (int idim = 0; idim < AMREX_SPACEDIM; idim++) {
    if (a_level_geom.isPeriodic(idim)) {
      for (int n = 0; n < nComp; n++) {
        dummyBCRec[n].setLo(idim, BCType::int_dir);
        dummyBCRec[n].setHi(idim, BCType::int_dir);
      }
    } else {
      for (int n = 0; n < nComp; n++) {
        dummyBCRec[n].setLo(idim, BCType::foextrap);
        dummyBCRec[n].setHi(idim, BCType::foextrap);
      }
    }
  }

  // The PltFile levels used: those no finer than ours, each an integer
  // refinement of the one below. Finer PltFile levels are not averaged down.
  const IntVect ourSize = a_level_geom.Domain().size();
  const IntVect lev0Size = m_geoms[0].Domain().size();
  if (!ourSize.allGE(lev0Size)) {
    // We don't handle averaging_down (TODO ?)
    Abort(
      "When initializing dataFromPlt, our level can't be coarser than "
      "the PltFile level 0");
  }
  int finest = 0;
  for (int pltlev = 1; pltlev < m_nlevels; ++pltlev) {
    if (m_geoms[pltlev].Domain().size().allLE(ourSize)) {
      finest = pltlev;
    }
  }
  const IntVect finestSize = m_geoms[finest].Domain().size();
  const IntVect rr = ourSize / finestSize;
  if (rr * finestSize != ourSize) {
    Abort(
      "When initializing dataFromPlt, our level must be an integer "
      "refinement of a PltFile level");
  }

  // The hierarchy: the PltFile levels 0 to finest, then ours if it is finer.
  // Where a PltFile level does not cover a region, or the cells that the
  // interpolation reads around it, FillPatchNLevels takes the data from
  // the coarser levels: interpolating from a level's own data alone would
  // read cells that nothing fills around its grids.
  const int level = (rr == IntVect::TheUnitVector()) ? finest : finest + 1;
  Vector<Geometry> geoms(level + 1);
  Vector<IntVect> ratios(level);
  Vector<Vector<MultiFab*>> smf(finest + 1);
  Vector<Vector<Real>> stime(finest + 1, Vector<Real>{0.0});
  // A plot file does not record periodicity: take ours, so that the fills
  // wrap the periodic directions the boundary conditions leave to them
  Array<int, AMREX_SPACEDIM> perio{AMREX_D_DECL(
    a_level_geom.isPeriodic(0), a_level_geom.isPeriodic(1),
    a_level_geom.isPeriodic(2))};
  for (int pltlev = 0; pltlev <= finest; ++pltlev) {
    geoms[pltlev] = Geometry(
      m_geoms[pltlev].Domain(), m_geoms[pltlev].ProbDomain(),
      m_geoms[pltlev].Coord(), perio);
    smf[pltlev] = {&m_data[pltlev]};
    if (pltlev > 0) {
      ratios[pltlev - 1] = IntVect(m_refRatio[pltlev - 1]);
    }
  }
  if (level > finest) {
    geoms[level] = a_level_geom;
    ratios[level - 1] = rr;
  }
  Vector<PhysBCFunct<GpuBndryFuncFab<FillExtDirDummy>>> bndry_funcs;
  bndry_funcs.reserve(level + 1);
  for (int lev = 0; lev <= level; ++lev) {
    bndry_funcs.emplace_back(geoms[lev], dummyBCRec, FillExtDirDummy{});
  }

  auto fill = [&](auto* mapper) {
    FillPatchNLevels(
      a_mf, level, IntVect(0), 0.0, smf, stime, pltComp, dataComp, nComp, geoms,
      bndry_funcs, 0, ratios, mapper, dummyBCRec, 0);
  };
  if (interp_type == 1) {
    fill(&cell_cons_interp);
  } else {
    fill(&pc_interp);
  }
}

} // namespace pele::physics::pltfilemanager
