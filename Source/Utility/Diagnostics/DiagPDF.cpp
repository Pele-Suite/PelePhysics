#include "DiagPDF.H"

#include <numeric>

void
DiagPDF::init(const std::string& a_prefix, std::string_view a_diagName)
{
  DiagBase::init(a_prefix, a_diagName);

  amrex::ParmParse pp(a_prefix);
  m_bins.init(pp, "field_name", "field_names");
  pp.query("normalized", m_normalized);
  pp.query("volume_weighted", m_volWeighted);
}

void
DiagPDF::addVars(amrex::Vector<std::string>& a_varList)
{
  DiagBase::addVars(a_varList);
  a_varList.insert(a_varList.end(), m_bins.names.begin(), m_bins.names.end());
}

amrex::Vector<amrex::Real>
DiagPDF::binWeights(
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar)
{
  // Cells to process (not covered by a finer level or the EB, passing the
  // filters) and their fluid volume
  const auto cells = levelCells(a_state);
  const auto view = m_bins.prepare(a_state, a_stateVar, cells);

  // Populate the data from each level on each proc
  amrex::Gpu::DeviceVector<amrex::Real> pdf_d(m_bins.size(), 0.0);
  auto* pdf_d_p = pdf_d.dataPtr();
  for (int lev = 0; lev < a_state.size(); ++lev) {
    auto const& sarrs = a_state[lev]->const_arrays();
    auto const& marrs = cells[lev].mask.const_arrays();
    auto const& varrs = cells[lev].volume.const_arrays();
    amrex::ParallelFor(
      *a_state[lev], amrex::IntVect(0),
      [=, volWeighted = m_volWeighted] AMREX_GPU_DEVICE(
        int box_no, int i, int j, int k) noexcept {
        if (marrs[box_no](i, j, k) != 0) {
          const int bin = view.index(sarrs[box_no], i, j, k);
          if (bin >= 0) {
            amrex::HostDevice::Atomic::Add(
              &(pdf_d_p[bin]),
              volWeighted != 0 ? varrs[box_no](i, j, k) : amrex::Real(1.0));
          }
        }
      });
  }

  amrex::Vector<amrex::Real> pdf(pdf_d.size());
  amrex::Gpu::copy(
    amrex::Gpu::deviceToHost, pdf_d.begin(), pdf_d.end(), pdf.begin());
  amrex::ParallelDescriptor::ReduceRealSum(
    pdf.data(), static_cast<int>(pdf.size()));
  return pdf;
}

void
DiagPDF::processDiag(
  int a_nstep,
  const amrex::Real& a_time,
  const amrex::Vector<const amrex::MultiFab*>& a_state,
  const amrex::Vector<std::string>& a_stateVar)
{
  const auto pdf = binWeights(a_state, a_stateVar);
  auto sum =
    std::accumulate(pdf.begin(), pdf.end(), decltype(pdf)::value_type(0));
  writePDFToFile(a_nstep, a_time, pdf, sum);
}

void
DiagPDF::writePDFToFile(
  int a_nstep,
  const amrex::Real& a_time,
  const amrex::Vector<amrex::Real>& a_pdf,
  const amrex::Real& a_sum)
{
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ofstream pdfFile(outputName(a_nstep, a_time) + ".dat", std::ios::out);
  const int prec = 8;
  const int width = 16;
  const int ndim = m_bins.ndim();
  // The PDF's column: <f>_PDF, or <f1>_<f2>_..._PDF
  std::string pdfName;
  for (const auto& f : m_bins.names) {
    pdfName += f + "_";
  }
  pdfName += "PDF";
  amrex::Vector<int> widths(ndim + 1);
  for (int d = 0; d < ndim; ++d) {
    widths[d] =
      amrex::max<int>(width, static_cast<int>(m_bins.names[d].length()) + 1);
    pdfFile << std::setw(widths[d]) << m_bins.names[d] << " ";
  }
  widths[ndim] = amrex::max<int>(width, static_cast<int>(pdfName.length()) + 1);
  pdfFile << std::setw(widths[ndim]) << pdfName << "\n";

  // Without any cell in the bins, the PDF is 0
  const double total = m_normalized != 0 && a_sum != 0.0 ? a_sum : 1.0;
  pdfFile << std::setprecision(prec) << std::scientific;
  for (int n{0}; n < a_pdf.size(); ++n) {
    for (int d = 0; d < ndim; ++d) {
      pdfFile << std::setw(widths[d])
              << m_bins.dims[d].center(m_bins.dimIndex(n, d)) << " ";
    }
    pdfFile << std::setw(widths[ndim]) << a_pdf[n] / total / m_bins.binVolume(n)
            << "\n";
    if (m_bins.endOfBlock(n)) {
      pdfFile << "\n";
    }
  }
}
