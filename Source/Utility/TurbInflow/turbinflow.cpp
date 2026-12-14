#include <turbinflow.H>
#include <AMReX_GpuContainers.H>

#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <limits>
#include <vector>

namespace pele::physics::turbinflow {

namespace {
// Optional HDR trailers.  Everything a legacy reader consumes ends with the
// plane times, so anything appended after them is invisible to older code.
// Each trailer starts with a keyword token.
//
// Mesh mapping.  A file without it is, by declaration, uniform in physical
// position.  Format (one line per transverse direction, in the file's own
// transverse order):
//
//   MESHMAP_V2
//   <kind> <p> <p2> <p3> <q> <xi_lo> <xi_hi>
//   <kind> <p> <p2> <p3> <q> <xi_lo> <xi_hi>
//
// kind/p/p2/p3/q are the MeshMapEvaluator payload for that axis (0 identity,
// 1 constant, 2 exp stretch, 3 tanh stretch, 4 interior stretch);
// xi_lo/xi_hi are the precursor's computational-domain bounds along that
// axis, which the inverse map needs.  The earlier MESHMAP_V1 form,
// <kind> <p> <q> <xi_lo> <xi_hi>, is read with p2 = p3 = 0.  A trailer marks
// the file as uniform in the precursor's Xi coordinate rather than in
// physical position; add_turb() inverts the map before indexing the file.
//
// Scalar fields, stored in DAT like the velocity components (one FAB per
// plane, same box), with their offsets continuing the velocity ones:
//
//   SCALARS_V1 <nscal>
//   <name_1> ... <name_nscal>
//   <offset>   (nscal * kmax of them, scalar-major: all the planes of the
//               first scalar, then of the second, ...)
//
// Names are free-form tokens (no white space); their meaning is up to the
// solver, e.g. PeleLMeX plotfile names such as temp or Y(N2).
//
// Content this reader does not recognise (a trailer from a newer generator,
// or stray tokens) is skipped up to the next keyword it knows, so a known
// trailer is found whatever precedes it.  One warning is printed per
// unrecognised run.

// Read the body of the MESHMAP trailer introduced by keyword token
void
read_meshmap_trailer(
  std::istream& is,
  const std::string& token,
  const std::string& turb_header,
  const std::string& name,
  TurbParm& a_tp)
{
  TurbFileGeom& g = a_tp.geom;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !g.has_map,
    "TurbInflow::init(): duplicate MESHMAP trailer in " + turb_header);
  const bool v2 = (token == "MESHMAP_V2");
  std::string where = "TurbInflow::init(): ";
  where += token;
  where += " trailer in ";
  where += turb_header;
  int kind[2] = {0, 0};
  for (int idim = 0; idim < 2; ++idim) {
    amrex::Real p = 0.0;
    amrex::Real p2 = 0.0;
    amrex::Real p3 = 0.0;
    int q = -1;
    if (v2) {
      is >> kind[idim] >> p >> p2 >> p3 >> q;
    } else {
      is >> kind[idim] >> p >> q;
    }
    is >> g.map_xi_lo[idim] >> g.map_xi_hi[idim];
    g.map.m_p[idim] = p;
    g.map.m_p2[idim] = p2;
    g.map.m_p3[idim] = p3;
    g.map.m_q[idim] = q;
  }
  // !fail() rather than good(): a trailer that ends the file without a
  // final newline sets eofbit on its last value, and is still valid.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!is.fail(), where + " is malformed");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    kind[0] == kind[1],
    where + " names two different map kinds; a precursor has one map");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    kind[0] >= static_cast<int>(MeshMapEvaluator::Kind::Identity) &&
      kind[0] <= static_cast<int>(MeshMapEvaluator::Kind::InteriorStretch),
    where + " has an unknown map kind");
  for (int idim = 0; idim < 2; ++idim) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      g.map_xi_hi[idim] > g.map_xi_lo[idim], where + " has xi_hi <= xi_lo");
  }
  g.map.m_kind = static_cast<MeshMapEvaluator::Kind>(kind[0]);
  g.has_map = true;
  // The trailer's Xi bounds are exact while the header's probsize may have
  // been written with limited precision; derive the file's Xi spacing from
  // the trailer so that the inverse map and the index lookup agree to
  // round-off, after checking the two are consistent.
  for (int idim = 0; idim < 2; ++idim) {
    const amrex::Real L = g.map_xi_hi[idim] - g.map_xi_lo[idim];
    const amrex::Real dx_tr = L / static_cast<amrex::Real>(g.npboxcells[idim]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::abs(dx_tr - g.dx[idim]) <= 1.0e-5 * g.dx[idim],
      where + " gives a Xi extent inconsistent with the header's probsize");
    g.dx[idim] = dx_tr;
    g.dxinv[idim] = 1.0 / dx_tr;
    g.pboxsize[idim] = L;
  }
  if (a_tp.verbose > 0) {
    amrex::Print() << "   " << name << " carries a " << token
                   << " trailer: file is uniform in the precursor's Xi "
                      "coordinate (map kind "
                   << kind[0] << ")\n";
  }
}

// Read the body of the SCALARS_V1 trailer
void
read_scalars_trailer(
  std::istream& is,
  const std::string& turb_header,
  const std::string& name,
  TurbParm& a_tp)
{
  std::string where = "TurbInflow::init(): SCALARS_V1 trailer in ";
  where += turb_header;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    a_tp.scal_names.empty(), where + " is duplicated");
  const std::string truncated =
    where + " is truncated (expected nscal names and nscal*kmax offsets)";
  int nscal = 0;
  is >> nscal;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !is.fail() && nscal > 0, where + " is malformed");
  a_tp.scal_names.resize(nscal);
  for (int s = 0; s < nscal; ++s) {
    std::string& sname = a_tp.scal_names[s];
    is >> sname;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!is.fail(), truncated);
    // A keyword here means a short name list running into the next trailer
    if (is_trailer_keyword(sname)) {
      std::string msg = where;
      msg += " has a scalar named ";
      msg += sname;
      msg += ", a trailer keyword (fewer names than nscal?)";
      amrex::Abort(msg);
    }
    if (
      std::find(a_tp.scal_names.begin(), a_tp.scal_names.begin() + s, sname) !=
      a_tp.scal_names.begin() + s) {
      std::string msg = where;
      msg += " names scalar ";
      msg += sname;
      msg += " twice";
      amrex::Abort(msg);
    }
  }
  // The scalars' offsets follow the velocity ones in a_tp.offset
  const auto nvel = static_cast<long>(a_tp.offset.size());
  a_tp.offset.resize(nvel + static_cast<long>(nscal) * a_tp.kmax);
  for (long i = nvel; i < static_cast<long>(a_tp.offset.size()); ++i) {
    is >> a_tp.offset[i];
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!is.fail(), truncated);
  if (a_tp.verbose > 0) {
    amrex::Print() << "   " << name << " carries " << nscal
                   << " scalar field(s):";
    for (const auto& sname : a_tp.scal_names) {
      amrex::Print() << " " << sname;
    }
    amrex::Print() << "\n";
  }
}

// Read the HDR of a_tp's file: its geometry, the plane offsets and times,
// and the optional trailers
void
read_header(TurbParm& a_tp, const std::string& name)
{
  const std::string turb_header = a_tp.m_turb_file + "/HDR";
  std::ifstream is(turb_header.c_str());
  if (!is.is_open()) {
    amrex::Abort("Unable to open input file " + turb_header);
  }
  TurbFileGeom& g = a_tp.geom;

  // The following is relative to the injection face: 0 and 1 are the
  // transverse directions, 2 is normal
  amrex::Array<int, 3> npts = {{0}};
  amrex::Array<amrex::Real, 3> probsize = {{0}};
  amrex::Array<int, 3> periodicity = {{1, 1, 1}};
  is >> npts[0] >> npts[1] >> npts[2];
  is >> probsize[0] >> probsize[1] >> probsize[2];
  // Normal periodicity tells whether the file holds time planes
  is >> periodicity[0] >> periodicity[1] >> periodicity[2];

  a_tp.istimeplanes = periodicity[2] == 0;
  if (periodicity[0] == 0 || periodicity[1] == 0) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      g.lininterp, "Linear interpolation required for turbinflow with "
                   "nonperiodic directions");
  }

  // One ghost point on each side, tangential to the inflow face
  for (int idim = 0; idim < 2; ++idim) {
    g.periodicity[idim] = periodicity[idim];
    g.dx[idim] = probsize[idim] / static_cast<amrex::Real>(npts[idim] - 1);
    g.dxinv[idim] = 1.0 / g.dx[idim];
    g.pboxsize[idim] = probsize[idim] - 2.0 * g.dx[idim];
    g.npboxcells[idim] = npts[idim] - 3;
  }
  a_tp.dz = probsize[2] / static_cast<amrex::Real>(npts[2]);
  a_tp.dzinv = 1.0 / a_tp.dz;
  a_tp.kmax = npts[2];

  // Swirl type: we can't load more planes than are available
  if (a_tp.istimeplanes) {
    a_tp.nplane = amrex::min<int>(a_tp.nplane, npts[2]);
  }

  // Offset for each plane of each velocity component in Binary TurbFile
  a_tp.offset.resize(static_cast<long>(a_tp.kmax) * AMREX_SPACEDIM);
  for (auto& off : a_tp.offset) {
    is >> off;
  }

  if (a_tp.istimeplanes) {
    a_tp.planeTimes.resize(a_tp.kmax);
    for (auto& t : a_tp.planeTimes) {
      is >> t; // Time for each plane
    }
  }

  std::string token;
  bool skipping = false;
  while (is >> token) {
    if (token == "SCALARS_V1") {
      skipping = false;
      read_scalars_trailer(is, turb_header, name, a_tp);
      continue;
    }
    if (!is_trailer_keyword(token)) {
      if (!skipping) {
        amrex::Print() << "TurbInflow: WARNING skipping unrecognised "
                          "trailing content in "
                       << turb_header << " starting at '" << token << "'\n";
      }
      skipping = true;
      continue;
    }
    skipping = false;
    read_meshmap_trailer(is, token, turb_header, name, a_tp);
  }
}

// Place a_tp's file on the injection face (pboxlo) from turb_center, given
// (has_turb_center) or not
void
place_file(
  TurbParm& a_tp,
  const std::string& name,
  amrex::Vector<amrex::Real> turb_center,
  const bool has_turb_center)
{
  TurbFileGeom& g = a_tp.geom;
  // For a physically-uniform file turb_center is in case units and the file
  // is placed around it.  For a mesh-mapped file the sampling coordinate is
  // the precursor's Xi (add_turb() inverts the map), so the natural
  // placement is the precursor's own: pboxlo = xi_lo, i.e. turb_center =
  // (xi_lo+xi_hi)/2 in the file's Xi units, and that is the default; a
  // supplied turb_center is taken in those same Xi units (unscaled) and
  // shifts the pattern within the plane.
  if (g.has_map) {
    for (int idim = 0; idim < 2; ++idim) {
      if (!has_turb_center) {
        turb_center[idim] = 0.5 * (g.map_xi_lo[idim] + g.map_xi_hi[idim]);
      } else {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          turb_center[idim] >= g.map_xi_lo[idim] &&
            turb_center[idim] <= g.map_xi_hi[idim],
          "TurbInflow::init(): turb_center for a mesh-mapped turbulence "
          "file is in the file's Xi units and must lie within "
          "[xi_lo, xi_hi] of its MESHMAP trailer");
      }
    }
    if (a_tp.verbose > 0) {
      amrex::Print() << "   turb_center of " << name
                     << " in file Xi units: " << turb_center[0] << " "
                     << turb_center[1] << (has_turb_center ? "" : " (default)")
                     << ", physical (case units): "
                     << g.x_phys(0, turb_center[0]) / g.scale_loc << " "
                     << g.x_phys(1, turb_center[1]) / g.scale_loc << "\n";
    }
  } else {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      has_turb_center,
      "turbinflow." + name +
        ".turb_center is required for a turbulence file that is uniform "
        "in physical position (no MESHMAP trailer)");
    for (amrex::Real& tc : turb_center) {
      tc *= g.scale_loc;
    }
  }
  for (int idim = 0; idim < 2; ++idim) {
    g.pboxlo[idim] = turb_center[idim] - 0.5 * g.pboxsize[idim];
  }
}

// For a time-plane file with time_periodic, bring plane time z into
// [t_0, t_{kmax-2}): the last plane is only there to interpolate towards.
// Any other z is returned unchanged.
amrex::Real
wrap_plane_time(const TurbParm& a_tp, const amrex::Real z)
{
  if (!a_tp.istimeplanes || !a_tp.time_periodic || a_tp.kmax < 2) {
    return z;
  }
  const amrex::Real t_start = a_tp.planeTimes[0];
  const amrex::Real period = a_tp.planeTimes[a_tp.kmax - 2] - t_start;
  if (period <= 0.0) {
    return z;
  }
  const amrex::Real from_start = z - t_start;
  return t_start + from_start - std::floor(from_start / period) * period;
}

// File coordinates along transverse direction d of g's file of the
// positions x (case units): TurbFileGeom::case_to_file(), as for
// TurbFileSampler::locate()
amrex::Vector<amrex::Real>
file_coordinates(
  const TurbFileGeom& g, const int d, const amrex::Vector<amrex::Real>& x)
{
  amrex::Vector<amrex::Real> xf(x.size());
  for (int i = 0; i < static_cast<int>(x.size()); ++i) {
    xf[i] = g.case_to_file(d, x[i]);
  }
  return xf;
}

bool
on_face(
  const TurbParm& tpn, const int dir, const amrex::Orientation::Side& side)
{
  return tpn.dir == dir && tpn.side == side;
}

// Whether tpn's plane chunk holds scalar fields: init() drops those it was
// not asked to load
bool
scalars_loaded(const TurbParm& tpn)
{
  return !tpn.scal_names.empty();
}
} // namespace

void
TurbInflow::init(amrex::Geometry const& /*geom*/, const bool load_scalars)
{
  amrex::ParmParse ppr;

  // Start from fresh files: a TurbParm kept from an earlier init() would
  // carry its header (scalars included) and its planes over, and with no
  // turbinflows now there is nothing to sample
  tp.clear();
  turbinflow_initialized = false;

  const int n_tp = ppr.countval("turbinflows");
  if (n_tp > 0) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      AMREX_SPACEDIM == 3, "TurbInflow::init(): TurbInflows are only supported "
                           "for 3 dimensional simulations for now");
    tp.resize(n_tp);
  }

  amrex::Vector<std::string> names(n_tp);
  for (int n = 0; n < n_tp; n++) {
    std::string& name = names[n];
    ppr.get("turbinflows", name, n);
    amrex::ParmParse pp("turbinflow." + name);
    if (pp.countval("turb_file") == 0) {
      continue;
    }
    TurbParm& t = tp[n];

    // Query data
    pp.query("turb_file", t.m_turb_file);
    pp.query("dir", t.dir);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      t.dir >= 0 && t.dir < AMREX_SPACEDIM,
      "Injection direction is needed: 0, 1 or 2");
    std::string side;
    pp.query("side", side);
    if (side == "low") {
      t.side = amrex::Orientation::low;
    } else if (side == "high") {
      t.side = amrex::Orientation::high;
    } else {
      amrex::Abort("turbinflow.side can only be low or high");
    }
    pp.query("time_offset", t.time_shift);
    pp.query("turb_scale_loc", t.geom.scale_loc);
    pp.query("turb_scale_vel", t.turb_scale_vel);
    pp.query("verbose", t.verbose);
    pp.query("extrap_nonperiodic", t.geom.extrap_nonperiodic);
    pp.query("tile_periodic", t.geom.tile_periodic);
    pp.query("time_periodic", t.time_periodic);
    // linear required for non-periodic directions
    TurbInterpType interp_type = TurbInterpType::quadratic;
    pp.query("interp_type", interp_type);
    t.geom.lininterp = interp_type == TurbInterpType::linear;
    if (t.verbose > 0) {
      amrex::Print() << "Initializing turbInflow " << name << " with file "
                     << t.m_turb_file
                     << " (location coordinates in will be scaled by "
                     << t.geom.scale_loc << " and velocity out to be scaled by "
                     << t.turb_scale_vel << ") \n";
    }
    if (t.geom.scale_loc == 0.0) {
      amrex::Abort(
        "TurbInflow::init(): turb_scale_loc must be non-zero for " + name);
    }

    // Get the turbcenter on the injection face.  Required for a file that
    // is uniform in physical position; optional for a mesh-mapped file
    // (see the MESHMAP trailer), whose default centre follows from the
    // trailer.
    amrex::Vector<amrex::Real> turb_center(AMREX_SPACEDIM - 1, 0);
    const bool has_turb_center = pp.queryarr("turb_center", turb_center) != 0;
    if (has_turb_center) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        turb_center.size() == AMREX_SPACEDIM - 1,
        "turb_center must have AMREX_SPACEDIM-1 elements");
    }

    pp.query("turb_nplane", t.nplane);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      t.nplane > 3, "need at least 4 turb planes for 3 point "
                    "interpolation stencil + 1 extra");
    pp.query("turb_conv_vel", t.turb_conv_vel);

    read_header(t, name);
    // The chunk holds the velocity components, then the scalars if asked
    // for
    if (!load_scalars && !t.scal_names.empty()) {
      // Not asked for: forget them, so that only the velocity is read
      if (t.verbose > 0) {
        amrex::Print() << "   " << name << ": its scalar fields are not "
                       << "loaded (the solver did not ask for them)\n";
      }
      t.scal_names.clear();
      t.offset.resize(static_cast<long>(AMREX_SPACEDIM) * t.kmax);
    }
    t.ncomp = AMREX_SPACEDIM + static_cast<int>(t.scal_names.size());

    place_file(t, name, turb_center, has_turb_center);

    if (t.verbose > 0) {
      // Report the file's transverse spacing in case units so that it can
      // be compared against the target grid's spacing on the injection
      // face -- see PeleLMeX's turbInflow resolution check.  A mesh-mapped
      // file is uniform in Xi only, so give its physical range.
      amrex::Real dmin[2] = {0.0, 0.0};
      amrex::Real dmax[2] = {0.0, 0.0};
      transverse_dx_range(t, dmin, dmax);
      amrex::Print() << "   transverse spacing of " << name
                     << " in case units: ";
      for (int idim = 0; idim < 2; ++idim) {
        if (t.geom.has_map) {
          amrex::Print() << "[" << dmin[idim] << ", " << dmax[idim] << "]";
        } else {
          amrex::Print() << dmin[idim];
        }
        amrex::Print() << (idim == 0 ? " x " : "\n");
      }
    }
  }
  // The scalars of a face come from one file: scalar_sampler() returns a
  // single view, and summing scalars like velocity fluctuations would be
  // meaningless.  Only checked when they are loaded: files that carry
  // scalars may still be summed for their velocity.
  for (int a = 0; a < n_tp; ++a) {
    for (int b = a + 1; b < n_tp; ++b) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !scalars_loaded(tp[a]) || !scalars_loaded(tp[b]) ||
          !on_face(tp[b], tp[a].dir, tp[a].side),
        "TurbInflow::init(): turbinflows " + names[a] + " and " + names[b] +
          " both carry scalar fields on the same face");
    }
  }

  if (n_tp > 0) {
    turbinflow_initialized = true;
  }
}

namespace {
// Chunks alive or freed since amrex::Finalize last ran.  The window of a
// chunk changes with the boxes a rank fills, so chunks come and go: one
// Finalize hook frees them all, rather than one hook per chunk.
std::vector<std::weak_ptr<amrex::FArrayBox>> live_chunks;
bool finalize_hook_set = false;

// Bounding box of two boxes, either of which may be empty
amrex::Box
box_union(const amrex::Box& a, const amrex::Box& b)
{
  if (!a.ok()) {
    return b;
  }
  if (!b.ok()) {
    return a;
  }
  return amrex::minBox(a, b);
}
} // namespace

std::shared_ptr<amrex::FArrayBox>
TurbInflow::make_plane_chunk(const amrex::Box& bx, const int ncomp)
{
  // The_Arena, not The_Async_Arena: a chunk is only freed after a
  // Gpu::synchronize() (read_turb_planes(), file_sampler()), so it can go
  // back to the pool at once, before the chunk replacing it is allocated
  auto fab = std::make_shared<amrex::FArrayBox>(bx, ncomp, amrex::The_Arena());
  // Weak references: the hook neither keeps a chunk alive nor touches one
  // its owner has freed or replaced.  It runs before the arenas are torn
  // down.
  live_chunks.erase(
    std::remove_if(
      live_chunks.begin(), live_chunks.end(),
      [](const auto& w) { return w.expired(); }),
    live_chunks.end());
  live_chunks.emplace_back(fab);
  if (!finalize_hook_set) {
    finalize_hook_set = true;
    amrex::ExecOnFinalize([]() {
      for (auto& w : live_chunks) {
        if (auto f = w.lock()) {
          f->clear();
        }
      }
      live_chunks.clear();
      finalize_hook_set = false;
    });
  }
  return fab;
}

TurbFileSampler
TurbInflow::file_sampler(
  TurbParm& a_tp,
  amrex::Real z,
  const amrex::Box& need,
  std::shared_ptr<const amrex::FArrayBox>& keep)
{
  TurbFileSampler s;
  static_cast<TurbFileGeom&>(s) = a_tp.geom;
  // Wrapped once, here, so that the chunk loaded and the stencil computed
  // below use the same z
  z = wrap_plane_time(a_tp, z);

  // add_turb runs inside boundary fills, which OpenMP threads call
  // concurrently (one per tile).  Every thread of a fill samples at the same
  // z: the first one moves the chunk there while the others wait.  Their
  // windows may differ, so a thread may grow the chunk while another samples
  // it: a grown chunk is a new one, and the other thread's keep holds the old
  // one alive.  (Threads only share a fill on CPU: AMReX does not tile
  // across OpenMP threads in GPU builds, where kernels outlive the call.)
#ifdef AMREX_USE_OMP
#pragma omp critical(turbinflow_read_planes)
#endif
  {
    a_tp.used = box_union(a_tp.used, need);
    const amrex::Box want = a_tp.used;
    if ((z < a_tp.szlo) || (z >= a_tp.szhi)) {
      if (a_tp.verbose > 1) {
        amrex::Print() << "Reading new data because "
                       << (a_tp.istimeplanes ? "t" : "z") << " = " << z
                       << " is outside the range [" << a_tp.szlo << ", "
                       << a_tp.szhi << ")\n";
      }
      // Move in z, keeping the window of what was sampled over the last
      // chunk (which may shrink it) and starting a new record
      set_planes(a_tp, z);
      if (want.ok()) {
        read_turb_planes(a_tp, want);
      } else {
        // Nothing to sample here any more: free the chunk, which no longer
        // holds these planes anyway, once the kernels reading it are done
        amrex::Gpu::synchronize();
        a_tp.sdata.reset();
      }
      a_tp.used = need;
    } else if (want.ok()) {
      // Same planes, wider window: the planes, and so the stencil weights,
      // do not change
      amrex::Box have;
      if (a_tp.sdata) {
        have = a_tp.sdata->box();
        have.setRange(AMREX_SPACEDIM - 1, 0);
      }
      if (!have.contains(want)) {
        read_turb_planes(a_tp, box_union(have, want));
      }
    }

    // Through-plane stencil: planes k0..k0+2 of the chunk
    if (a_tp.istimeplanes) {
      AMREX_ALWAYS_ASSERT(
        z >= a_tp.planeTimes[a_tp.izlo] && z <= a_tp.planeTimes[a_tp.izhi]);
      int k0 = 1;
      for (; k0 < a_tp.nplane - 2 && a_tp.planeTimes[a_tp.izlo + k0] <= z;
           ++k0) {
      } // Stop when first plane later than time=z, then go back one
      k0 -= 1;
      const auto& t0 = a_tp.planeTimes[a_tp.izlo + k0];
      const auto& t1 = a_tp.planeTimes[a_tp.izlo + k0 + 1];
      const auto& t2 = a_tp.planeTimes[a_tp.izlo + k0 + 2];
      AMREX_ALWAYS_ASSERT(z >= t0 && z <= t2);
      s.k0 = k0;
      s.cz[0] = (z - t1) * (z - t2) / ((t0 - t1) * (t0 - t2));
      s.cz[1] = (z - t0) * (z - t2) / ((t1 - t0) * (t1 - t2));
      s.cz[2] = (z - t0) * (z - t1) / ((t2 - t0) * (t2 - t1));
    } else {
      // How many dz away from the chunk's first plane
      const amrex::Real zz = (z - a_tp.szlo) * a_tp.dzinv;
      s.k0 = static_cast<int>(std::floor(zz));
      stencil_weights(
        zz - static_cast<amrex::Real>(s.k0), a_tp.geom.lininterp, s.cz);
    }

    keep = a_tp.sdata;
    if (keep) {
      s.sd = keep->const_array();
    }
    s.nscal = a_tp.ncomp - AMREX_SPACEDIM;
  }
  return s;
}

amrex::Box
TurbInflow::sampled_window(
  const TurbFileGeom& g,
  const amrex::Vector<amrex::Real>& xf,
  const amrex::Vector<amrex::Real>& yf)
{
  // A position is in the file when both its coordinates are, so the window
  // is the product of the per-direction ranges.  The stencils are found as
  // on the device (TurbFileSampler::locate_file()), but there a coordinate
  // may round the other way (FMA contraction), which this allows for: the
  // index by one either way, a position on the edge of the file in or out,
  // and, in a tiled file, an index at one end of the period wrapped to the
  // other.
  amrex::IntVect lo(0);
  amrex::IntVect hi(0);
  for (int d = 0; d < 2; ++d) {
    const auto& xd = (d == 0) ? xf : yf;
    const int n = g.npboxcells[d];
    const amrex::Real tol = 1.0e-8 * g.dx[d];
    int imin = INT_MAX;
    int imax = INT_MIN;
    for (const amrex::Real x : xd) {
      const amrex::Real from_lo = x - g.pboxlo[d];
      int i0 = 0;
      if (g.covers(d, from_lo)) {
        amrex::Real f = 0.0;
        g.stencil_index(d, from_lo, i0, f);
      } else if (std::abs(from_lo) < tol) {
        i0 = 0;
      } else if (std::abs(from_lo - g.pboxsize[d]) < tol) {
        i0 = n;
      } else {
        continue;
      }
      imin = amrex::min(imin, i0);
      imax = amrex::max(imax, i0);
    }
    if (imin > imax) {
      return {};
    }
    // The stencil is i0..i0+2; the file has points 0..npboxcells+2
    lo[d] = amrex::max(imin - 1, 0);
    hi[d] = amrex::min(imax + 3, n + 2);
    if (g.tile_periodic) {
      if (imin == 0) {
        hi[d] = n + 2;
      }
      if (imax >= n - 1) {
        lo[d] = 0;
      }
    }
  }
  return {lo, hi};
}

amrex::Real
TurbInflow::sampling_position(const TurbParm& a_tp, const amrex::Real time)
{
  if (a_tp.istimeplanes) {
    return time + a_tp.time_shift;
  }
  if (a_tp.convected_distance >= 0.0) {
    // Through-plane position supplied as a physical convected distance
    // (e.g. the time-integrated inlet velocity); turb_conv_vel is bypassed.
    return a_tp.convected_distance * a_tp.geom.scale_loc;
  }
  return (time + a_tp.time_shift) * a_tp.turb_conv_vel * a_tp.geom.scale_loc;
}

namespace {
// The file of the (dir, side) face that carries loaded scalars, or nullptr
// (see scalar_file()); const or not as tp is
template <typename V>
auto
scalar_tp(V& tp, const int dir, const amrex::Orientation::Side& side)
  -> decltype(tp.data())
{
  for (auto& tpn : tp) {
    if (on_face(tpn, dir, side) && scalars_loaded(tpn)) {
      return &tpn;
    }
  }
  return nullptr;
}
} // namespace

int
TurbInflow::n_files(const int dir, const amrex::Orientation::Side& side) const
{
  return static_cast<int>(
    std::count_if(tp.begin(), tp.end(), [dir, side](const TurbParm& tpn) {
      return on_face(tpn, dir, side);
    }));
}

const TurbParm*
TurbInflow::find_turbparm(
  const int dir, const amrex::Orientation::Side& side, const int ifile) const
{
  int i = 0;
  for (const auto& tpn : tp) {
    if (on_face(tpn, dir, side) && i++ == ifile) {
      return &tpn;
    }
  }
  return nullptr;
}

bool
TurbInflow::has_scalars() const
{
  return std::any_of(tp.begin(), tp.end(), scalars_loaded);
}

int
TurbInflow::scalar_file(
  const int dir, const amrex::Orientation::Side& side) const
{
  int i = 0;
  for (const auto& tpn : tp) {
    if (on_face(tpn, dir, side)) {
      if (scalars_loaded(tpn)) {
        return i;
      }
      ++i;
    }
  }
  return -1;
}

amrex::Vector<std::string>
TurbInflow::scalar_names(
  const int dir, const amrex::Orientation::Side& side) const
{
  const TurbParm* tpn = scalar_tp(tp, dir, side);
  return (tpn != nullptr) ? tpn->scal_names : amrex::Vector<std::string>{};
}

TurbFileSampler
TurbInflow::scalar_sampler(
  const int dir,
  const amrex::Orientation::Side& side,
  const amrex::Real time,
  const amrex::Vector<amrex::Real>& x_phys,
  const amrex::Vector<amrex::Real>& y_phys,
  std::shared_ptr<const amrex::FArrayBox>& keep)
{
  AMREX_ALWAYS_ASSERT(turbinflow_initialized);
  TurbParm* tpn = scalar_tp(tp, dir, side); // sampling moves its planes
  if (tpn == nullptr) {
    return TurbFileSampler{};
  }
  const amrex::Box need = sampled_window(
    tpn->geom, file_coordinates(tpn->geom, 0, x_phys),
    file_coordinates(tpn->geom, 1, y_phys));
  if (!need.ok()) {
    return TurbFileSampler{}; // the positions are outside the file, as in
                              // add_turb()
  }
  return file_sampler(*tpn, sampling_position(*tpn, time), need, keep);
}

bool
TurbInflow::file_has_map(
  const int dir, const amrex::Orientation::Side& side) const
{
  // Any of the files acting on the face
  return std::any_of(tp.begin(), tp.end(), [dir, side](const TurbParm& tpn) {
    return on_face(tpn, dir, side) && tpn.geom.has_map;
  });
}

void
TurbInflow::transverse_dx_range(
  const TurbParm& a_tp, amrex::Real dx_min[2], amrex::Real dx_max[2])
{
  // The file's lengths are in file units; queried coordinates are multiplied
  // by scale_loc before the lookup, so the equivalent spacing in case units
  // is dx / scale_loc.  A mesh-mapped file is uniform in Xi: difference the
  // physical face positions of each interior cell instead.
  const TurbFileGeom& g = a_tp.geom;
  for (int idim = 0; idim < 2; ++idim) {
    if (!g.has_map) {
      dx_min[idim] = g.dx[idim] / g.scale_loc;
      dx_max[idim] = dx_min[idim];
      continue;
    }
    amrex::Real dmin = std::numeric_limits<amrex::Real>::max();
    amrex::Real dmax = 0.0;
    for (int i = 0; i < g.npboxcells[idim]; ++i) {
      const amrex::Real d = g.map.dx_phys_cc(
        idim, i, g.map_xi_lo[idim], g.map_xi_hi[idim], g.dx[idim]);
      dmin = amrex::min(dmin, d);
      dmax = amrex::max(dmax, d);
    }
    dx_min[idim] = dmin / g.scale_loc;
    dx_max[idim] = dmax / g.scale_loc;
  }
}

bool
TurbInflow::file_transverse_dx(
  const int dir,
  const amrex::Orientation::Side& side,
  amrex::Real& dx_tdir1,
  amrex::Real& dx_tdir2,
  const int ifile) const
{
  const TurbParm* tpn = find_turbparm(dir, side, ifile);
  if (tpn == nullptr) {
    return false;
  }
  // In file units: the uniform spacing, or for a mesh-mapped file the mean
  // physical spacing, i.e. the file's physical transverse extent over its
  // interior cell count.  See transverse_dx_range() for the case units.
  const TurbFileGeom& g = tpn->geom;
  amrex::Real d[2];
  for (int idim = 0; idim < 2; ++idim) {
    d[idim] = g.has_map ? (g.x_phys(idim, g.map_xi_hi[idim]) -
                           g.x_phys(idim, g.map_xi_lo[idim])) /
                            static_cast<amrex::Real>(g.npboxcells[idim])
                        : g.dx[idim];
  }
  dx_tdir1 = d[0] / g.scale_loc;
  dx_tdir2 = d[1] / g.scale_loc;
  return true;
}

bool
TurbInflow::file_transverse_dx_range(
  const int dir,
  const amrex::Orientation::Side& side,
  amrex::Real dx_min[2],
  amrex::Real dx_max[2],
  const int ifile) const
{
  const TurbParm* tpn = find_turbparm(dir, side, ifile);
  if (tpn == nullptr) {
    return false;
  }
  transverse_dx_range(*tpn, dx_min, dx_max);
  return true;
}

int
TurbInflow::file_map(
  const int dir,
  const amrex::Orientation::Side& side,
  pele::physics::MeshMapEvaluator& map,
  amrex::Real xi_lo[2],
  amrex::Real xi_hi[2],
  const int ifile) const
{
  const TurbParm* tpn = find_turbparm(dir, side, ifile);
  if (tpn == nullptr) {
    return -1;
  }
  const TurbFileGeom& g = tpn->geom;
  if (!g.has_map) {
    return 0;
  }
  map = g.map;
  for (int idim = 0; idim < 2; ++idim) {
    xi_lo[idim] = g.map_xi_lo[idim];
    xi_hi[idim] = g.map_xi_hi[idim];
  }
  return 1;
}

namespace {
// Add scale times file components [0, ncomp) of s, at the given positions,
// to the components [0, ncomp) of dst over its box.  dst is a plane in the
// file's orientation (its first two directions are the file's transverse
// ones); x and y hold the file coordinates (file_coordinates()) of its cells
// along them.  Cells outside the file are left untouched.  (Free functions
// rather than private members: nvcc does not allow extended device lambdas in
// private member functions.)
void
sample_plane(
  const TurbFileSampler& s,
  const amrex::Vector<amrex::Real>& x,
  const amrex::Vector<amrex::Real>& y,
  amrex::FArrayBox& dst,
  const int ncomp,
  const amrex::Real scale)
{
  // Freed by a stream callback once the kernel below is done with them, so
  // no synchronization is needed before they go out of scope.  The kernel
  // reads the plane chunk asynchronously: read_turb_planes() synchronizes
  // before it overwrites the chunk.
  amrex::Gpu::AsyncArray<amrex::Real> x_dev(x.data(), x.size());
  amrex::Gpu::AsyncArray<amrex::Real> y_dev(y.data(), y.size());
  const amrex::Real* xd = x_dev.data();
  const amrex::Real* yd = y_dev.data();

  // The coordinates span the plane (add_turb), so empty coordinate vectors
  // mean an empty plane box with nothing to fill, and null device copies
  if (xd == nullptr || yd == nullptr) {
    return;
  }

  const auto& bx = dst.box();
  const auto& da = dst.array();
  amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    TurbFileSampler::Stencil st;
    if (s.locate_file(xd[i - bx.smallEnd(0)], yd[j - bx.smallEnd(1)], st)) {
      for (int n = 0; n < ncomp; ++n) {
        da(i, j, k, n) += scale * s.component(st, n);
      }
    }
  });
}

// Copy the velocity plane v (file orientation) into data, from component
// dcomp, in the solver's orientation
void
set_turb(
  int normDir,
  int transDir1,
  int transDir2,
  amrex::FArrayBox& v,
  amrex::FArrayBox& data,
  const int dcomp)
{
  // copy velocity fluctuations from plane into data
  const auto& box = v.box(); // z-normal plane
  const auto& v_in = v.array();
  const auto& v_out = data.array(dcomp);

  amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    // From z-normal box index to data box index
    amrex::GpuArray<int, 3> idx{};
    idx[transDir1] = i;
    idx[transDir2] = j;
    idx[normDir] = k;
    v_out(idx[0], idx[1], idx[2], transDir1) =
      v_in(i, j, k, 0); // transverse velocity 1
    v_out(idx[0], idx[1], idx[2], transDir2) =
      v_in(i, j, k, 1); // transverse velocity 2
    v_out(idx[0], idx[1], idx[2], normDir) =
      v_in(i, j, k, 2); // normal velocity
  });
}
} // namespace

void
TurbInflow::add_turb(
  amrex::Box const& bx,
  amrex::FArrayBox& data,
  const int dcomp,
  amrex::Geometry const& geom,
  const amrex::Real time,
  const int dir,
  const amrex::Orientation::Side& side)
{
  AMREX_ALWAYS_ASSERT(turbinflow_initialized);
  if constexpr (AMREX_SPACEDIM != 3) {
    // init() already refused: there is no second transverse direction
    return;
  }

  // Uniform grid: build the cell-centre positions and defer to the
  // coordinate-based overload, which holds the single implementation.
  int tdir1 = 0;
  int tdir2 = 0;
  transverseDirs(dir, tdir1, tdir2);

  amrex::Vector<amrex::Real> x(bx.length(tdir1));
  amrex::Vector<amrex::Real> y(bx.length(tdir2));
  for (int i = 0; i < static_cast<int>(x.size()); ++i) {
    x[i] = geom.CellCenter(bx.smallEnd(tdir1) + i, tdir1);
  }
  for (int j = 0; j < static_cast<int>(y.size()); ++j) {
    y[j] = geom.CellCenter(bx.smallEnd(tdir2) + j, tdir2);
  }

  add_turb(bx, data, dcomp, geom.Domain(), x, y, time, dir, side);
}

void
TurbInflow::add_turb(
  amrex::Box const& bx,
  amrex::FArrayBox& data,
  const int dcomp,
  amrex::Box const& domain,
  const amrex::Vector<amrex::Real>& x_phys,
  const amrex::Vector<amrex::Real>& y_phys,
  const amrex::Real time,
  const int dir,
  const amrex::Orientation::Side& side)
{
  AMREX_ALWAYS_ASSERT(turbinflow_initialized);

  // The ghost plane being filled
  const int planeLoc =
    (side == amrex::Orientation::low ? domain.smallEnd(dir) - 1
                                     : domain.bigEnd(dir) + 1);

  int tdir1 = 0;
  int tdir2 = 0;
  transverseDirs(dir, tdir1, tdir2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    static_cast<int>(x_phys.size()) == bx.length(tdir1) &&
      static_cast<int>(y_phys.size()) == bx.length(tdir2),
    "TurbInflow::add_turb(): supplied coordinate vectors must span the "
    "transverse extents of bx");

  // The plane in the file's orientation: transverse directions first
  // and the normal one last
  amrex::Box turbBox(
    amrex::IntVect(AMREX_D_DECL(bx.smallEnd(tdir1), bx.smallEnd(tdir2), 0)),
    amrex::IntVect(AMREX_D_DECL(bx.bigEnd(tdir1), bx.bigEnd(tdir2), 0)));
  turbBox.setRange(AMREX_SPACEDIM - 1, planeLoc);
  amrex::FArrayBox v(turbBox, AMREX_SPACEDIM, amrex::The_Async_Arena());
  v.setVal<amrex::RunOn::Device>(0);

  // Add turbulence from all the tp acting on this face
  for (auto& tpn : tp) {
    if (!on_face(tpn, dir, side)) {
      continue;
    }
    const amrex::Real velScale = (side == amrex::Orientation::high)
                                   ? -tpn.turb_scale_vel
                                   : tpn.turb_scale_vel;
    const auto xf = file_coordinates(tpn.geom, 0, x_phys);
    const auto yf = file_coordinates(tpn.geom, 1, y_phys);
    const amrex::Box need = sampled_window(tpn.geom, xf, yf);
    if (!need.ok()) {
      continue; // bx is outside this file
    }
    std::shared_ptr<const amrex::FArrayBox> keep;
    sample_plane(
      file_sampler(tpn, sampling_position(tpn, time), need, keep), xf, yf, v,
      AMREX_SPACEDIM, velScale);
  }

  // Moving it into data
  set_turb(dir, tdir1, tdir2, v, data, dcomp);
}

void
TurbInflow::set_planes(TurbParm& a_tp, const amrex::Real z)
{
  if (a_tp.istimeplanes) {
    if (z < a_tp.planeTimes[0] || z >= a_tp.planeTimes[a_tp.kmax - 2]) {
      amrex::Error(
        "TurbInflow::set_planes(): Requested time (" + std::to_string(z) +
        ") is outside bounds of turbulence data [" +
        std::to_string(a_tp.planeTimes[0]) + ", " +
        std::to_string(a_tp.planeTimes[a_tp.kmax - 2]) +
        ")"); // Need one turbplane forward for interpolation
    }
    for (a_tp.izlo = 0; (a_tp.izlo <= (a_tp.kmax - a_tp.nplane + 1)) &&
                        (a_tp.planeTimes[a_tp.izlo] <= z);
         ++a_tp.izlo) {
    } // Stop when first plane later than time=z
    a_tp.izlo -= 2; // read one extra earlier tplane to prevent rereading
    a_tp.izlo = amrex::max<int>(a_tp.izlo, 0);
    a_tp.izhi = a_tp.izlo + a_tp.nplane - 1;
    a_tp.szlo = a_tp.planeTimes[a_tp.izlo];
    a_tp.szhi = a_tp.planeTimes[a_tp.izhi - 1]; // need one plane forward in
                                                // time for interpolating
  } else {
    a_tp.izlo = static_cast<int>(std::floor(z * a_tp.dzinv - 0.5)) -
                1; // read one extra earlier tplane to prevent rereading
    a_tp.izhi = a_tp.izlo + a_tp.nplane - 1;
    a_tp.szlo = (static_cast<amrex::Real>(a_tp.izlo) + 0.5) * a_tp.dz;
    a_tp.szhi = (static_cast<amrex::Real>(a_tp.izhi) - 0.5) *
                a_tp.dz; // need one plane forward in time for interpolating
  }
  if (a_tp.verbose > 1) {
    amrex::Print() << "TurbInflow: planes " << a_tp.izlo << " to " << a_tp.izhi
                   << "\n"
                   << " --> now have interp data for range [" << a_tp.szlo
                   << ", " << a_tp.szhi << ") with current "
                   << (a_tp.istimeplanes ? "t" : "z") << " = " << z << "\n";
  }
}

void
TurbInflow::read_turb_planes(TurbParm& a_tp, const amrex::Box& win)
{
  // Kernels launched by earlier add_turb() calls may still be reading the
  // chunk, possibly on other streams (callers loop over boxes inside an
  // MFIter, which switches streams); let them finish before overwriting it.
  amrex::Gpu::synchronize();

  // Allocated by the first read, so ranks that never fill this inflow face
  // never hold one, and again whenever the window changes
  amrex::Box cbx = win;
  cbx.setRange(AMREX_SPACEDIM - 1, 0, a_tp.nplane);
  if (!a_tp.sdata || a_tp.sdata->box() != cbx) {
    // Its data is not reused: free the old chunk first, unless a sampler
    // still in use on another thread holds it
    a_tp.sdata.reset();
    a_tp.sdata = make_plane_chunk(cbx, a_tp.ncomp);
  }
  amrex::FArrayBox& chunk = *a_tp.sdata;

  // DAT holds kmax planes of component 0, then kmax planes of component 1,
  // and so on; a_tp.offset gives where each starts.  Each plane is read
  // whole into one reused pinned buffer, and its window goes straight into
  // the chunk, where it is one contiguous (plane, component) slice.
  const std::string turb_data = a_tp.m_turb_file + "/DAT";
  std::ifstream ifs(turb_data.c_str(), std::ios::binary);
  if (!ifs.is_open()) {
    amrex::Abort("Unable to open input file " + turb_data);
  }
  const amrex::IntVect npts(
    AMREX_D_DECL(a_tp.geom.npboxcells[0] + 3, a_tp.geom.npboxcells[1] + 3, 1));
  const auto slice_pts = static_cast<std::size_t>(win.numPts());
  amrex::FArrayBox tmp(amrex::The_Pinned_Arena());
#ifdef AMREX_USE_GPU
  amrex::Gpu::PinnedVector<amrex::Real> slice(slice_pts);
#endif
  for (int n = 0; n < a_tp.ncomp; ++n) {
    for (int iplane = 0; iplane < a_tp.nplane; ++iplane) {
      int k = a_tp.izlo + iplane;
      if (!a_tp.istimeplanes) {
        k = (a_tp.kmax + k) % a_tp.kmax; // "wrap" planes if data is periodic
      }
      const long offset_idx = k + (static_cast<long>(n) * a_tp.kmax);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        offset_idx < a_tp.offset.size(), "Bad turb fab offset idx");
      ifs.seekg(a_tp.offset[offset_idx], std::ios::beg);
      if (!ifs.good()) {
        amrex::Abort(
          "TurbInflow::read_turb_planes(): seekg() failed in " + turb_data);
      }
      tmp.readFrom(ifs);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        tmp.box().length(0) == npts[0] && tmp.box().length(1) == npts[1] &&
          tmp.box().length(2) == 1 && tmp.nComp() == 1,
        "TurbInflow: a plane in " + turb_data + " does not match its HDR");
      if (a_tp.verbose > 2) {
        amrex::Print() << "   for d = " << n << " and k = " << k
                       << ": minval = " << tmp.min<amrex::RunOn::Host>(0)
                       << ", maxval = " << tmp.max<amrex::RunOn::Host>(0)
                       << "\n";
      }
      // File point (i, j) of the plane is tmp's point smallEnd + (i, j)
      const amrex::Box src_win = amrex::shift(win, tmp.box().smallEnd());
      amrex::Real* dst = chunk.dataPtr(n) + (iplane * slice_pts);
#ifdef AMREX_USE_GPU
      tmp.copyToMem<amrex::RunOn::Host>(src_win, 0, 1, slice.data());
      // Blocking: tmp and slice are reused for the next plane
      amrex::Gpu::htod_memcpy(
        dst, slice.data(), slice_pts * sizeof(amrex::Real));
#else
      tmp.copyToMem<amrex::RunOn::Host>(src_win, 0, 1, dst);
#endif
    }
  }
}

} // namespace pele::physics::turbinflow
