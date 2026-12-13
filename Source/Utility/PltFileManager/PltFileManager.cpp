#include <PltFileManager.H>
#include <AMReX_VisMF.H>
#include <PltFileManagerBCFill.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <memory>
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
  // Load every variable of every level, kept until the manager is destroyed
  // (fillPatchFromPlt otherwise reads only what each fill uses)
  for (int lev = 0; lev < m_nlevels; ++lev) {
    m_data[lev].define(m_grids[lev], m_dmaps[lev], m_nvars, 0);
    VisMF::Read(
      m_data[lev],
      MultiFabFileFullPrefix(lev, m_pltFile, level_prefix, "Cell"));
  }

  m_dataLoaded = true;
}

void
PltFileManager::readPlotFileComponents(
  int a_lev, int a_comp, int a_ncomp, MultiFab& a_mf)
{
  a_mf.define(m_grids[a_lev], m_dmaps[a_lev], a_ncomp, 0);
  VisMF vismf(MultiFabFileFullPrefix(a_lev, m_pltFile, level_prefix, "Cell"));
  for (MFIter mfi(a_mf); mfi.isValid(); ++mfi) {
    const Box& bx = mfi.validbox();
    // Component by component: reading a whole box reads every variable of
    // the plot file, which is slower even when several are wanted (as in
    // amrex::PlotFileData::get)
    for (int n = 0; n < a_ncomp; ++n) {
      std::unique_ptr<FArrayBox> fab(vismf.readFAB(mfi.index(), a_comp + n));
      a_mf[mfi].copy<RunOn::Device>(*fab, bx, 0, bx, n, 1);
      auto eli = fab->elixir(); // fab's data lives until the copy is done
    }
  }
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

  const IntVect ourSize = a_level_geom.Domain().size();
  const IntVect lev0Size = m_geoms[0].Domain().size();
  if (!ourSize.allGE(lev0Size)) {
    // We don't handle averaging_down (TODO ?)
    Abort(
      "When initializing dataFromPlt, our level can't be coarser than "
      "the PltFile level 0");
  }
  // Pele refines by 2 only: the PltFile's levels must be refined by 2, and
  // ours a power-of-2 refinement of its level 0. Then ours is an integer
  // refinement of every PltFile level no finer than it.
  for (int pltlev = 0; pltlev < m_nlevels - 1; ++pltlev) {
    if (m_refRatio[pltlev] != 2) {
      Abort(
        "When initializing dataFromPlt, the PltFile's refinement ratios "
        "must be 2");
    }
  }
  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    const int r0 = ourSize[idim] / lev0Size[idim];
    if (r0 * lev0Size[idim] != ourSize[idim] || (r0 & (r0 - 1)) != 0) {
      Abort(
        "When initializing dataFromPlt, our level must be a power-of-2 "
        "refinement of the PltFile level 0");
    }
  }
  // The PltFile levels used: those no finer than ours, each an integer
  // refinement of the one below. Finer PltFile levels are not averaged down.
  int finest = 0;
  for (int pltlev = 1; pltlev < m_nlevels; ++pltlev) {
    if (m_geoms[pltlev].Domain().size().allLE(ourSize)) {
      finest = pltlev;
    }
  }
  const IntVect rr = ourSize / m_geoms[finest].Domain().size();

  // The hierarchy: the PltFile levels 0 to finest, then ours if it is finer.
  // Where a PltFile level does not cover a region, or the cells that the
  // interpolation reads around it, FillPatchNLevels takes the data from
  // the coarser levels: interpolating from a level's own data alone would
  // read cells that nothing fills around its grids.
  const int level = (rr == IntVect::TheUnitVector()) ? finest : finest + 1;
  Vector<Geometry> geoms(level + 1);
  // The PltFile's ratios are all 2 (checked above)
  Vector<IntVect> ratios(level, IntVect(2));
  Vector<Vector<MultiFab*>> smf(finest + 1);
  Vector<Vector<Real>> stime(finest + 1, Vector<Real>{0.0});
  // The PltFile data: all of it if readPlotFileData loaded it, otherwise
  // only the components asked for, of the levels used, read for this call
  // and freed after it (a plot file often holds many more variables, and
  // levels, than are asked for)
  Vector<MultiFab> compData;
  Vector<MultiFab>* src = &m_data;
  int srcComp = pltComp;
  if (!m_dataLoaded) {
    compData.resize(finest + 1);
    for (int pltlev = 0; pltlev <= finest; ++pltlev) {
      readPlotFileComponents(pltlev, pltComp, nComp, compData[pltlev]);
    }
    src = &compData;
    srcComp = 0;
  }
  // A plot file does not record periodicity: take ours, so that the fills
  // wrap the periodic directions the boundary conditions leave to them
  for (int pltlev = 0; pltlev <= finest; ++pltlev) {
    geoms[pltlev] = m_geoms[pltlev];
    geoms[pltlev].setPeriodicity(a_level_geom.isPeriodic());
    smf[pltlev] = {&(*src)[pltlev]};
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

  Interpolater* mapper = &pc_interp;
  if (interp_type == 1) {
    mapper = &cell_cons_interp;
  }
  FillPatchNLevels(
    a_mf, level, IntVect(0), 0.0, smf, stime, srcComp, dataComp, nComp, geoms,
    bndry_funcs, 0, ratios, mapper, dummyBCRec, 0);
}

} // namespace pele::physics::pltfilemanager
