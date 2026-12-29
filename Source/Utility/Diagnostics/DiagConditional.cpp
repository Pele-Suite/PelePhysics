#include "DiagConditional.H"

#include <functional>
#include <limits>

void
DiagConditional::init(const std::string& a_prefix, std::string_view a_diagName)
{
  DiagBase::init(a_prefix, a_diagName);

  amrex::ParmParse pp(a_prefix);

  std::string condType;
  pp.get("conditional_type", condType);
  if (condType == "Average") {
    m_condType = Average;
  } else if (condType == "Integral") {
    m_condType = Integral;
  } else if (condType == "Sum") {
    m_condType = Sum;
  } else {
    amrex::Abort("Unknown conditional_type: " + condType);
  }
  m_bins.init(pp, "condition_field_name", "condition_field_names");
  pp.getarr("field_names", m_fieldNames);
  AMREX_ASSERT(!m_fieldNames.empty());
  // The offsets in the buffer are ints
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    dataSizes().size() <= std::numeric_limits<int>::max(),
    "DiagConditional " + a_prefix + ": too many bins for this many fields");
}

void
DiagConditional::addVars(amrex::Vector<std::string>& a_varList)
{
  DiagBase::addVars(a_varList);
  a_varList.insert(a_varList.end(), m_bins.names.begin(), m_bins.names.end());
  for (const auto& v : m_fieldNames) {
    a_varList.push_back(v);
  }
}

DiagConditional::Data
DiagConditional::dataSizes() const
{
  Data data;
  data.nBins = m_bins.size();
  data.nFields = static_cast<int>(m_fieldNames.size());
  data.nCond = m_bins.ndim();
  data.average = m_condType == Average;
  return data;
}

DiagConditional::Data
DiagConditional::compute(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar)
{
  // Cells to process (not covered by a finer level or the EB, passing the
  // filters) and their fluid volume
  const auto cells = levelCells(a_state);
  const auto view = m_bins.prepare(a_state, a_stateVar, cells);
  const auto fieldIdx_d = fieldIndices(m_fieldNames, a_stateVar);

  Data data = dataSizes();
  const int nBins = data.nBins;
  const int nFields = data.nFields;
  const int nCond = data.nCond;
  const int condAbsOff = data.condAbsOff();
  const int condSqOff = data.condSqOff();
  const int condVolOff = data.condVolOff();
  const bool average = data.average;
  const bool weighted = m_condType != Sum;
  amrex::Gpu::DeviceVector<amrex::Real> data_d(data.size(), 0.0);
  auto* data_p = data_d.dataPtr();
  const auto* idx_p = fieldIdx_d.dataPtr();

  for (int lev = 0; lev < a_state.size(); ++lev) {
    auto const& sarrs = a_state[lev]->const_arrays();
    auto const& marrs = cells[lev].mask.const_arrays();
    auto const& varrs = cells[lev].volume.const_arrays();
    amrex::ParallelFor(
      *a_state[lev], amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
        if (marrs[box_no](i, j, k) == 0) {
          return;
        }
        auto const& s = sarrs[box_no];
        const int cbin = view.index(s, i, j, k);
        if (cbin < 0) {
          return;
        }
        const amrex::Real w =
          weighted ? varrs[box_no](i, j, k) : amrex::Real(1.0);
        for (int f{0}; f < nFields; ++f) {
          const amrex::Real v = s(i, j, k, idx_p[f]);
          amrex::HostDevice::Atomic::Add(&(data_p[f * nBins + cbin]), w * v);
          if (average) {
            amrex::HostDevice::Atomic::Add(
              &(data_p[condSqOff + f * nBins + cbin]), w * v * v);
          }
        }
        if (average) {
          amrex::HostDevice::Atomic::Add(&(data_p[condVolOff + cbin]), w);
        }
        for (int d{0}; d < nCond; ++d) {
          amrex::HostDevice::Atomic::Add(
            &(data_p[condAbsOff + d * nBins + cbin]),
            w * s(i, j, k, view.bins[d].comp));
        }
      });
  }

  data.buffer.resize(data_d.size());
  amrex::Gpu::copy(
    amrex::Gpu::deviceToHost, data_d.begin(), data_d.end(),
    data.buffer.begin());
  amrex::ParallelDescriptor::ReduceRealSum(
    data.buffer.data(), static_cast<int>(data.buffer.size()));

  if (average) {
    // All the sums but the last, the weights
    amrex::Real* buf = data.buffer.data();
    for (int n{0}; n < condVolOff; ++n) {
      const amrex::Real vol = buf[condVolOff + n % nBins];
      if (vol != 0.0) {
        buf[n] /= vol;
      }
    }
  }
  return data;
}

void
DiagConditional::processDiag(
  int a_nstep,
  const amrex::Real& a_time,
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar)
{
  writeToFile(
    outputName(a_nstep, a_time) + ".dat", compute(a_state, a_stateVar));
}

void
DiagConditional::writeToFile(
  const std::string& a_file, const Data& a_data) const
{
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }

  struct Column
  {
    std::string name;
    int width;
    std::function<amrex::Real(int)> value; // Of a bin
  };
  amrex::Vector<Column> columns;
  // a_pad: the space kept after a long name
  const auto add = [&](const std::string& a_name, auto a_value, int a_pad = 1) {
    columns.push_back(
      {.name = a_name,
       .width = amrex::max(16, static_cast<int>(a_name.length()) + a_pad),
       .value = a_value});
  };
  const auto addValues =
    [&](const std::string& a_name, const amrex::Real* a_values) {
      add(a_name, [=](int n) { return a_values[n]; });
    };

  const int nBins = a_data.nBins;
  const bool joint = a_data.nCond > 1;
  if (joint || a_data.average) {
    for (int d{0}; d < a_data.nCond; ++d) {
      add(
        joint ? "BinCenter_" + m_bins.names[d] : "BinCenter", [this, d](int n) {
          return m_bins.dims[d].center(m_bins.dimIndex(n, d));
        });
    }
  }
  for (int d{0}; d < a_data.nCond; ++d) {
    addValues(m_bins.names[d], a_data.condAbs() + d * nBins);
  }
  if (a_data.average) {
    addValues("Volume", a_data.condVol());
  }
  for (int f{0}; f < a_data.nFields; ++f) {
    const amrex::Real* avg = a_data.cond() + f * nBins;
    if (a_data.average) {
      const amrex::Real* sq = a_data.condSq() + f * nBins;
      addValues(m_fieldNames[f] + "_Avg", avg);
      add(
        m_fieldNames[f] + "_StdDev",
        [=](int n) -> amrex::Real {
          return std::sqrt(std::abs(sq[n] - avg[n] * avg[n]));
        },
        0);
    } else {
      addValues(
        m_fieldNames[f] + (m_condType == Integral ? "_Int" : "_Sum"), avg);
    }
  }

  std::ofstream condFile(
    a_file, a_data.average ? std::ios::out : std::ios::out | std::ios::app);
  condFile << std::left << std::setprecision(8) << std::scientific;
  for (const auto& c : columns) {
    condFile << std::setw(c.width) << c.name << " ";
  }
  condFile << "\n";
  for (int n{0}; n < nBins; ++n) {
    for (const auto& c : columns) {
      condFile << std::setw(c.width) << c.value(n) << " ";
    }
    condFile << (m_bins.endOfBlock(n) ? "\n\n" : "\n");
  }
}
