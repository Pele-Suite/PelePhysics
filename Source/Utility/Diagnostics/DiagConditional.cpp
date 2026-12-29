#include "DiagConditional.H"

#include <limits>
#include <tuple>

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
  std::string cFieldName;
  pp.query("condition_field_name", cFieldName);
  pp.queryarr("condition_field_names", m_cFieldNames);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    cFieldName.empty() != m_cFieldNames.empty(),
    "DiagConditional " + a_prefix +
      ": give condition_field_name or condition_field_names");
  if (!cFieldName.empty()) {
    m_cFieldNames = {cFieldName};
  }
  m_bins.init(pp, static_cast<int>(m_cFieldNames.size()));
  pp.getarr("field_names", m_fieldNames);
  AMREX_ASSERT(!m_fieldNames.empty());
  // The offsets in the buffer of compute() are ints
  const auto nPerBin = static_cast<amrex::Long>(
    2 * m_fieldNames.size() + m_cFieldNames.size() + 1);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    nPerBin * m_bins.size() <= std::numeric_limits<int>::max(),
    "DiagConditional " + a_prefix + ": too many bins for this many fields");
}

void
DiagConditional::addVars(amrex::Vector<std::string>& a_varList)
{
  DiagBase::addVars(a_varList);
  a_varList.insert(a_varList.end(), m_cFieldNames.begin(), m_cFieldNames.end());
  for (const auto& v : m_fieldNames) {
    a_varList.push_back(v);
  }
}

DiagConditional::Data
DiagConditional::compute(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar)
{
  // Cells to process (not covered by a finer level or the EB, passing the
  // filters) and their fluid volume
  const auto cells = levelCells(a_state);
  for (int d = 0; d < m_bins.ndim(); ++d) {
    if (m_bins.dims[d].fromData) {
      std::tie(m_bins.dims[d].low, m_bins.dims[d].high) = maskedMinMax(
        a_state, cells, getFieldIndex(m_cFieldNames[d], a_stateVar));
    }
  }
  const auto view = m_bins.upload();
  const auto fieldIdx_d = fieldIndices(m_fieldNames, a_stateVar);
  const auto cFieldIdx_d = fieldIndices(m_cFieldNames, a_stateVar);

  Data data;
  data.nBins = m_bins.size();
  data.nFields = static_cast<int>(m_fieldNames.size());
  data.nCond = static_cast<int>(m_cFieldNames.size());
  const int nBins = data.nBins;
  const int nFields = data.nFields;
  const int nCond = data.nCond;
  const int condOff = 0;
  const int condSqOff = nFields * nBins;
  const int condAbsOff = 2 * nFields * nBins;
  const int condVolOff = condAbsOff + nCond * nBins;
  amrex::Gpu::DeviceVector<amrex::Real> data_d(condVolOff + nBins, 0.0);
  auto* data_p = data_d.dataPtr();
  const auto* idx_p = fieldIdx_d.dataPtr();
  const auto* cidx_p = cFieldIdx_d.dataPtr();
  const bool weighted = m_condType != Sum;
  const bool average = m_condType == Average;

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
        const int cbin =
          view.index([&](int d) { return s(i, j, k, cidx_p[d]); });
        if (cbin < 0) {
          return;
        }
        const amrex::Real w =
          weighted ? varrs[box_no](i, j, k) : amrex::Real(1.0);
        for (int f{0}; f < nFields; ++f) {
          const amrex::Real v = s(i, j, k, idx_p[f]);
          amrex::HostDevice::Atomic::Add(
            &(data_p[condOff + f * nBins + cbin]), w * v);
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
            w * s(i, j, k, cidx_p[d]));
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
    amrex::Real* buf = data.buffer.data();
    const amrex::Real* condVol = buf + condVolOff;
    for (int n{0}; n < nBins; ++n) {
      if (condVol[n] != 0.0) {
        for (int f{0}; f < nFields; ++f) {
          buf[condOff + f * nBins + n] /= condVol[n];
          buf[condSqOff + f * nBins + n] /= condVol[n];
        }
        for (int d{0}; d < nCond; ++d) {
          buf[condAbsOff + d * nBins + n] /= condVol[n];
        }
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
  const Data data = compute(a_state, a_stateVar);
  const std::string file = outputName(a_nstep, a_time) + ".dat";
  if (m_condType == Average) {
    writeAverageDataToFile(file, data);
  } else {
    writeTotalDataToFile(file, data, m_condType == Integral ? "_Int" : "_Sum");
  }
}

void
DiagConditional::writeCenters(std::ostream& a_os, int a_width) const
{
  for (const auto& c : m_cFieldNames) {
    const std::string name = "BinCenter_" + c;
    a_os << std::setw(
              amrex::max<int>(a_width, static_cast<int>(name.length()) + 1))
         << name << " ";
  }
}

void
DiagConditional::writeCenters(std::ostream& a_os, int a_width, int a_bin) const
{
  for (int d = 0; d < m_bins.ndim(); ++d) {
    const std::string name = "BinCenter_" + m_cFieldNames[d];
    a_os << std::setw(
              amrex::max<int>(a_width, static_cast<int>(name.length()) + 1))
         << m_bins.dims[d].center(m_bins.dimIndex(a_bin, d)) << " ";
  }
}

void
DiagConditional::writeAverageDataToFile(
  const std::string& a_file, const Data& a_data)
{
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ofstream condFile(a_file, std::ios::out);
  const int prec = 8;
  const int width = 16;
  const int nFields = a_data.nFields;
  const int nCond = a_data.nCond;
  const int nBins = a_data.nBins;
  // The columns after the bin centres: the conditioning variables' means,
  // the volume, then each field's mean and standard deviation
  amrex::Vector<int> widths(nCond + 1 + 2 * nFields, width);

  condFile << std::left;
  if (nCond == 1) {
    condFile << std::setw(width) << "BinCenter" << " ";
  } else {
    writeCenters(condFile, width);
  }
  for (int d{0}; d < nCond; ++d) {
    widths[d] =
      amrex::max<int>(width, static_cast<int>(m_cFieldNames[d].length()) + 1);
    condFile << std::setw(widths[d]) << m_cFieldNames[d] << " ";
  }
  condFile << std::setw(widths[nCond]) << "Volume" << " ";
  for (int f{0}; f < nFields; ++f) {
    const int c = nCond + 1 + 2 * f;
    widths[c] =
      amrex::max<int>(width, static_cast<int>(m_fieldNames[f].length()) + 5);
    condFile << std::setw(widths[c]) << m_fieldNames[f] + "_Avg" << " ";
    widths[c + 1] =
      amrex::max<int>(width, static_cast<int>(m_fieldNames[f].length()) + 7);
    condFile << std::setw(widths[c + 1]) << m_fieldNames[f] + "_StdDev" << " ";
  }
  condFile << "\n";

  condFile << std::setprecision(prec) << std::scientific;
  for (int n{0}; n < nBins; ++n) {
    if (nCond == 1) {
      condFile << std::setw(width) << m_bins.dims[0].center(n) << " ";
    } else {
      writeCenters(condFile, width, n);
    }
    for (int d{0}; d < nCond; ++d) {
      condFile << std::setw(widths[d]) << a_data.condAbs()[d * nBins + n]
               << " ";
    }
    condFile << std::setw(widths[nCond]) << a_data.condVol()[n] << " ";
    for (int f{0}; f < nFields; ++f) {
      const int c = nCond + 1 + 2 * f;
      const amrex::Real avg = a_data.cond()[f * nBins + n];
      condFile << std::setw(widths[c]) << avg << " " << std::setw(widths[c + 1])
               << std::sqrt(
                    std::abs(a_data.condSq()[f * nBins + n] - avg * avg))
               << " ";
    }
    condFile << "\n";
    if (m_bins.endOfBlock(n)) {
      condFile << "\n";
    }
  }
}

void
DiagConditional::writeTotalDataToFile(
  const std::string& a_file, const Data& a_data, const std::string& a_suffix)
{
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ofstream condFile(a_file, std::ios::out | std::ios::app);
  const int prec = 8;
  const int width = 16;
  const int nFields = a_data.nFields;
  const int nCond = a_data.nCond;
  const int nBins = a_data.nBins;
  // The conditioning variables' totals, then the fields'
  amrex::Vector<int> widths(nCond + nFields, width);

  condFile << std::left;
  if (nCond > 1) {
    writeCenters(condFile, width);
  }
  for (int d{0}; d < nCond; ++d) {
    widths[d] =
      amrex::max<int>(width, static_cast<int>(m_cFieldNames[d].length()) + 1);
    condFile << std::setw(widths[d]) << m_cFieldNames[d] << " ";
  }
  for (int f{0}; f < nFields; ++f) {
    widths[nCond + f] =
      amrex::max<int>(width, static_cast<int>(m_fieldNames[f].length()) + 5);
    condFile << std::setw(widths[nCond + f]) << m_fieldNames[f] + a_suffix
             << " ";
  }
  condFile << "\n";

  condFile << std::setprecision(prec) << std::scientific;
  for (int n{0}; n < nBins; ++n) {
    if (nCond > 1) {
      writeCenters(condFile, width, n);
    }
    for (int d{0}; d < nCond; ++d) {
      condFile << std::setw(widths[d]) << a_data.condAbs()[d * nBins + n]
               << " ";
    }
    for (int f{0}; f < nFields; ++f) {
      condFile << std::setw(widths[nCond + f]) << a_data.cond()[f * nBins + n]
               << " ";
    }
    condFile << "\n";
    if (m_bins.endOfBlock(n)) {
      condFile << "\n";
    }
  }
}
