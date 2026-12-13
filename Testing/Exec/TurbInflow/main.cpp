// TurbInflow: a turbulence file made by the TurbInflowGenerator from a
// plotfile, read back through add_turb() and scalar_sampler().
//
// With test.generate = 1 (one rank: the generator is serial) it writes a
// periodic plotfile of known fields and turns it into a turbulence file with
// the generator's own periodic_plt mode, scalars included.  Either way it
// then samples the file (test.turb_dir, as written by a generate run) on the
// inflow face of a case with the plotfile's mesh, in boxes spread over the
// ranks:
// - at file points and plane times the samples are the plotfile's values,
//   for the velocity (add_turb()) and the scalars (scalar_sampler()), across
//   plane reloads, a wrap of the periodic file in time, and boxes moving to
//   another rank (which grows the part of the file a rank holds);
// - between file points across a sharp front, the scalar stays within its
//   stencil's values where the velocity's quadratic interpolation of the
//   same front overshoots;
// - without load_scalars the scalar accessors report none, and init()
//   again with no turbinflows leaves no file;
// - two files on a face sum their velocities, and init() refuses two files
//   carrying scalars on a face and a file naming a scalar twice.

#include <AMReX.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include <turbinflow.H>

#include "TestCheck.H"
#include "main.H" // the TurbInflowGenerator's

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using pele::physics::turbinflow::TurbFileSampler;
using pele::physics::turbinflow::TurbInflow;

// Cells per direction of the plotfile and of the case, on [0, 1]^3
constexpr int N = 16;
constexpr int NVEL = 3;
constexpr int NSCAL = 2;
const amrex::Orientation::Side LOW = amrex::Orientation::low;

// Plotfile fields: the velocity (u, v, w) then the scalars (temp, front).
// w is the front too, to compare the velocity's interpolation of it with
// the scalar's.  The others are linear, so that every file point differs.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
field(
  const int c, const amrex::Real x, const amrex::Real y, const amrex::Real z)
{
  switch (c) {
  case 0:
    return 1.0 + 2.0 * x + 3.0 * y + 5.0 * z;
  case 1:
    return -2.0 + x - 4.0 * y + 2.0 * z;
  case 3:
    return 300.0 + 1000.0 * x + 500.0 * y + 100.0 * z;
  default: // 2 and 4: the front
    return (x < 0.5) ? 0.0 : 1.0;
  }
}

amrex::Real
cc(const int i)
{
  return (i + 0.5) / N;
}

// Time at which the file's planes are sampled at plane k (scale_loc and
// turb_conv_vel 1), and the plotfile z the planes hold there: periodic_plt
// writes the plotfile's z cells last to first.
amrex::Real
plane_time(const int k)
{
  return cc(k);
}
amrex::Real
plane_z(const int k)
{
  return cc(N - 1 - (k % N));
}

// The plotfile, and the turbulence file the generator makes of it
void
generate(const std::string& turb_dir)
{
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    amrex::ParallelDescriptor::NProcs() == 1,
    "test.generate: the TurbInflowGenerator runs on one rank");
  const amrex::Box dom(amrex::IntVect(0), amrex::IntVect(N - 1));
  const amrex::RealBox rb({0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
  const amrex::Geometry geom(
    dom, rb, amrex::CoordSys::cartesian, amrex::Array<int, 3>{1, 1, 1});
  amrex::BoxArray ba(dom);
  ba.maxSize(8);
  const amrex::DistributionMapping dm(ba);
  amrex::MultiFab mf(ba, dm, NVEL + NSCAL, 0);
  const auto dx = geom.CellSizeArray();
  auto const& arrs = mf.arrays();
  amrex::ParallelFor(
    mf, amrex::IntVect(0), mf.nComp(),
    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k, int n) noexcept {
      arrs[b](i, j, k, n) =
        field(n, (i + 0.5) * dx[0], (j + 0.5) * dx[1], (k + 0.5) * dx[2]);
    });
  amrex::Gpu::streamSynchronize();
  amrex::ParmParse pp;
  std::string ifile;
  pp.get("ifile", ifile);
  amrex::WriteSingleLevelPlotfile(
    ifile, mf, {"x_velocity", "y_velocity", "z_velocity", "temp", "front"},
    geom, 0.0, 0);

  if (!amrex::UtilCreateDirectory(turb_dir, 0755)) {
    amrex::CreateDirectoryFailed(turb_dir);
  }
  std::ofstream ifsh(turb_dir + "/HDR", std::ios::out | std::ios::trunc);
  std::ofstream ifsd(turb_dir + "/DAT", std::ios::out | std::ios::trunc);
  turbinflow_from_periodic_plt(ifsd, ifsh);
}

// The case: [0, 1]^3 at N^3 cells, its inflow face at z low, and that face's
// ghost cells as boxes spread over the ranks
struct Face
{
  amrex::Geometry geom;
  amrex::BoxArray ba;

  Face()
    : geom(
        amrex::Box(amrex::IntVect(0), amrex::IntVect(N - 1)),
        amrex::RealBox({0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}),
        amrex::CoordSys::cartesian,
        amrex::Array<int, 3>{1, 1, 0}),
      ba(amrex::Box(amrex::IntVect(0, 0, -1), amrex::IntVect(N - 1, N - 1, -1)))
  {
    ba.maxSize(N / 4);
  }
};

// Max |a - b| over the components [0, ncomp) of the box
amrex::Real
max_diff(const amrex::FArrayBox& a, const amrex::FArrayBox& b, const int ncomp)
{
  amrex::FArrayBox d(a.box(), ncomp, amrex::The_Async_Arena());
  d.copy<amrex::RunOn::Device>(a, 0, 0, ncomp);
  d.minus<amrex::RunOn::Device>(b, 0, 0, ncomp);
  amrex::Real m = 0.0;
  for (int n = 0; n < ncomp; ++n) {
    m = amrex::max(m, d.maxabs<amrex::RunOn::Device>(n));
  }
  return m;
}

// scale times the plotfile's fields [c0, c0 + ncomp) at the cell centres of
// e's box, at plotfile height z
void
expected(
  amrex::FArrayBox& e,
  const int c0,
  const int ncomp,
  const amrex::Real z,
  const amrex::Real scale = 1.0)
{
  auto const& a = e.array();
  amrex::ParallelFor(
    e.box(), ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
      a(i, j, k, n) = scale * field(c0 + n, (i + 0.5) / N, (j + 0.5) / N, z);
    });
}

// Velocity from add_turb() at plane k, on every box of the face over the
// distribution dm, against the plotfile (times scale)
amrex::Real
velocity_error(
  TurbInflow& ti,
  const Face& f,
  const amrex::DistributionMapping& dm,
  const int k,
  const amrex::Real scale = 1.0)
{
  amrex::MultiFab mf(f.ba, dm, NVEL, 0);
  mf.setVal(0.0);
  amrex::Real err = 0.0;
  for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
    const amrex::Box& bx = mfi.validbox();
    ti.add_turb(bx, mf[mfi], 0, f.geom, plane_time(k), 2, LOW);
    amrex::FArrayBox e(bx, NVEL, amrex::The_Async_Arena());
    expected(e, 0, NVEL, plane_z(k), scale);
    err = amrex::max(err, max_diff(mf[mfi], e, NVEL));
  }
  amrex::ParallelDescriptor::ReduceRealMax(err);
  return err;
}

// Scalars from scalar_sampler() over bx at plane time t, x shifted by
// x_shift; -1e30 where locate() fails
void
sample_scalars(
  TurbInflow& ti,
  const amrex::Box& bx,
  const amrex::Real t,
  const amrex::Real x_shift,
  amrex::FArrayBox& out)
{
  amrex::Vector<amrex::Real> x(bx.length(0));
  amrex::Vector<amrex::Real> y(bx.length(1));
  for (int i = 0; i < x.size(); ++i) {
    x[i] = cc(bx.smallEnd(0) + i) + x_shift;
  }
  for (int j = 0; j < y.size(); ++j) {
    y[j] = cc(bx.smallEnd(1) + j);
  }
  std::shared_ptr<const amrex::FArrayBox> keep;
  const TurbFileSampler s = ti.scalar_sampler(2, LOW, t, x, y, keep);
  amrex::Gpu::DeviceVector<amrex::Real> xd(x.size());
  amrex::Gpu::DeviceVector<amrex::Real> yd(y.size());
  amrex::Gpu::copyAsync(
    amrex::Gpu::hostToDevice, x.begin(), x.end(), xd.begin());
  amrex::Gpu::copyAsync(
    amrex::Gpu::hostToDevice, y.begin(), y.end(), yd.begin());
  const amrex::Real* xp = xd.data();
  const amrex::Real* yp = yd.data();
  const auto lo = amrex::lbound(bx);
  auto const& a = out.array();
  amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    TurbFileSampler::Stencil st;
    const bool ok = s.locate(xp[i - lo.x], yp[j - lo.y], st);
    for (int n = 0; n < NSCAL; ++n) {
      a(i, j, k, n) = ok ? s.scalar(st, n) : -1.0e30;
    }
  });
  amrex::Gpu::streamSynchronize();
}

amrex::Real
scalar_error(
  TurbInflow& ti,
  const Face& f,
  const amrex::DistributionMapping& dm,
  const int k)
{
  amrex::MultiFab mf(f.ba, dm, NSCAL, 0);
  amrex::Real err = 0.0;
  for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
    const amrex::Box& bx = mfi.validbox();
    sample_scalars(ti, bx, plane_time(k), 0.0, mf[mfi]);
    amrex::FArrayBox e(bx, NSCAL, amrex::The_Async_Arena());
    expected(e, NVEL, NSCAL, plane_z(k));
    err = amrex::max(err, max_diff(mf[mfi], e, NSCAL));
  }
  amrex::ParallelDescriptor::ReduceRealMax(err);
  return err;
}

// Whether f throws (with amrex.throw_exception, an amrex::Abort or a failed
// assertion does)
template <typename F>
bool
throws(const F& f)
{
  try {
    f();
  } catch (const std::exception& e) {
    amrex::Print() << "    (threw: " << e.what() << ")\n";
    return true;
  }
  return false;
}

// Rank r's boxes go to rank r + 1
amrex::DistributionMapping
rotated(const amrex::DistributionMapping& dm)
{
  amrex::Vector<int> pmap = dm.ProcessorMap();
  const int np = amrex::ParallelDescriptor::NProcs();
  for (auto& p : pmap) {
    p = (p + 1) % np;
  }
  return amrex::DistributionMapping(pmap);
}

} // namespace

int
main(int argc, char* argv[])
{
  amrex::Initialize(argc, argv);
  int nerr = 0;
  {
    amrex::ParmParse pp("test");
    int gen = 0;
    pp.query("generate", gen);
    std::string turb_dir = "TurbGen";
    pp.query("turb_dir", turb_dir);
    if (gen != 0) {
      generate(turb_dir);
    }
    amrex::ParmParse ppt("turbinflow.gen");
    ppt.add("turb_file", turb_dir);

    pele::testing::Checker check;
    const Face f;
    const amrex::DistributionMapping dm(f.ba);
    const amrex::Real tol = 1.0e-12 * 2000.0; // temp is O(1000)

    {
      amrex::Print() << "One file with scalars, loaded:\n";
      TurbInflow ti;
      ti.init(f.geom, /*load_scalars=*/true);
      const auto names = ti.scalar_names(2, LOW);
      check(
        ti.has_scalars() && ti.scalar_file(2, LOW) == 0 &&
          names.size() == NSCAL && names[0] == "temp" && names[1] == "front",
        "the file's scalars are temp and front");

      // Planes in order, with reloads (turb_nplane 6), then a wrap of the
      // periodic file in time, then back
      for (const int k : {0, 3, 5, 9, 14, N + 2, 1}) {
        const std::string at = " at plane time " + std::to_string(k);
        check(
          velocity_error(ti, f, dm, k) <= tol,
          "add_turb() gives the plotfile's velocity" + at);
        check(
          scalar_error(ti, f, dm, k) <= tol,
          "scalar_sampler() gives the plotfile's scalars" + at);
      }

      // Every box moves to another rank: each rank's part of the file grows
      // to the boxes it now fills
      const auto dm2 = rotated(dm);
      check(
        velocity_error(ti, f, dm2, 1) <= tol &&
          scalar_error(ti, f, dm2, 1) <= tol,
        "the same after the boxes move to another rank");

      // Between file points across the front at x = 0.5: the velocity's
      // quadratic interpolation overshoots, the scalar does not
      const amrex::Box bx(
        amrex::IntVect(N / 2 - 3, 0, -1), amrex::IntVect(N / 2 + 2, 3, -1));
      const amrex::Real shift = 0.3 / N;
      amrex::FArrayBox sc(bx, NSCAL, amrex::The_Async_Arena());
      sample_scalars(ti, bx, plane_time(1), shift, sc);
      amrex::Vector<amrex::Real> x(bx.length(0));
      amrex::Vector<amrex::Real> y(bx.length(1));
      for (int i = 0; i < x.size(); ++i) {
        x[i] = cc(bx.smallEnd(0) + i) + shift;
      }
      for (int j = 0; j < y.size(); ++j) {
        y[j] = cc(bx.smallEnd(1) + j);
      }
      amrex::FArrayBox vel(bx, NVEL, amrex::The_Async_Arena());
      vel.setVal<amrex::RunOn::Device>(0.0);
      ti.add_turb(bx, vel, 0, f.geom.Domain(), x, y, plane_time(1), 2, LOW);
      const amrex::Real smin = sc.min<amrex::RunOn::Device>(1);
      const amrex::Real smax = sc.max<amrex::RunOn::Device>(1);
      const amrex::Real wmin = vel.min<amrex::RunOn::Device>(2);
      const amrex::Real wmax = vel.max<amrex::RunOn::Device>(2);
      amrex::Print() << "    front: scalar in [" << smin << ", " << smax
                     << "], velocity in [" << wmin << ", " << wmax << "]\n";
      check(
        wmin < -1.0e-3 || wmax > 1.0 + 1.0e-3,
        "the velocity's interpolation overshoots at the front (so that the "
        "next check can fail)");
      check(
        smin >= 0.0 && smax <= 1.0 && smin < smax,
        "the scalar stays within its stencil's values at the front");
      // Where the velocity does not overshoot the two agree
      amrex::FArrayBox d(bx, 1, amrex::The_Async_Arena());
      auto const& da = d.array();
      auto const& sa = sc.const_array();
      auto const& wa = vel.const_array();
      amrex::ParallelFor(
        bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          const amrex::Real w = wa(i, j, k, 2);
          da(i, j, k) =
            (w >= 0.0 && w <= 1.0) ? amrex::Math::abs(sa(i, j, k, 1) - w) : 0.0;
        });
      check(
        d.maxabs<amrex::RunOn::Device>(0) <= 1.0e-12,
        "the scalar is the velocity's interpolation where that is in bounds");
    }

    {
      amrex::Print() << "The file's scalars, not loaded:\n";
      TurbInflow ti;
      ti.init(f.geom);
      check(
        velocity_error(ti, f, dm, 3) <= tol,
        "add_turb() gives the same velocity");
      std::shared_ptr<const amrex::FArrayBox> keep;
      const amrex::Vector<amrex::Real> x{cc(0)};
      check(
        !ti.has_scalars() && ti.scalar_file(2, LOW) == -1 &&
          ti.scalar_names(2, LOW).empty() &&
          ti.scalar_sampler(2, LOW, plane_time(3), x, x, keep).nscal == 0,
        "the scalar accessors report none");

      // init() again, with no turbinflows, leaves no file
      amrex::ParmParse ppr;
      ppr.remove("turbinflows");
      ti.init(f.geom);
      check(
        !ti.is_initialized() && ti.n_files(2, LOW) == 0,
        "init() with no turbinflows leaves no file");
      ppr.addarr("turbinflows", amrex::Vector<std::string>{"gen"});
    }

    {
      amrex::Print() << "Two files on the face:\n";
      amrex::ParmParse ppr;
      ppr.addarr("turbinflows", amrex::Vector<std::string>{"gen", "gen2"});
      amrex::ParmParse pp2("turbinflow.gen2");
      pp2.add("turb_file", turb_dir);
      for (const char* key :
           {"dir", "turb_scale_loc", "turb_scale_vel", "turb_conv_vel",
            "turb_nplane"}) {
        std::string v;
        ppt.get(key, v);
        pp2.add(key, v);
      }
      pp2.add("side", std::string("low"));
      pp2.addarr("turb_center", amrex::Vector<amrex::Real>{0.5, 0.5});
      {
        TurbInflow ti;
        ti.init(f.geom);
        check(ti.n_files(2, LOW) == 2, "n_files() counts both");
        check(
          velocity_error(ti, f, dm, 4, 2.0) <= 2.0 * tol,
          "add_turb() sums their velocities");
      }
      check(
        throws([&] {
          TurbInflow ti;
          ti.init(f.geom, /*load_scalars=*/true);
        }),
        "init() refuses two files carrying scalars on a face when loading "
        "them");
      ppr.addarr("turbinflows", amrex::Vector<std::string>{"gen"});
    }

    {
      amrex::Print() << "A file naming a scalar twice:\n";
      const std::string dup = "TurbDup";
      if (amrex::ParallelDescriptor::IOProcessor()) {
        std::filesystem::remove_all(dup);
        std::filesystem::create_directory(dup);
        std::filesystem::copy_file(turb_dir + "/DAT", dup + "/DAT");
        std::ifstream in(turb_dir + "/HDR");
        std::stringstream ss;
        ss << in.rdbuf();
        std::string hdr = ss.str();
        const auto p = hdr.find("temp front");
        AMREX_ALWAYS_ASSERT(p != std::string::npos);
        hdr.replace(p, 10, "temp temp ");
        std::ofstream(dup + "/HDR") << hdr;
      }
      amrex::ParallelDescriptor::Barrier();
      ppt.add("turb_file", dup);
      check(
        throws([&] {
          TurbInflow ti;
          ti.init(f.geom);
        }),
        "init() refuses it");
      ppt.add("turb_file", turb_dir);
    }

    nerr = check.summary("TurbInflow");
  }
  amrex::Finalize();
  return nerr;
}
