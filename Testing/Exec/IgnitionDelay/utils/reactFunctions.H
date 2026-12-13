inline void
doReact_Array4(
  int& lev,
  amrex::Real& dt,
  int& ndt,
  int& omp_thread,
  amrex::MFIter& mfi,
  amrex::Vector<amrex::MultiFab>& mf,
  amrex::Vector<amrex::MultiFab>& rY_source_ext,
  amrex::Vector<amrex::MultiFab>& mfE,
  amrex::Vector<amrex::MultiFab>& rY_source_energy_ext,
  amrex::Vector<amrex::MultiFab>& fctCount,
  amrex::Vector<amrex::iMultiFab>& dummyMask,
  std::unique_ptr<pele::physics::reactions::ReactorBase>& reactor,
  const std::string& outputFolderHR)
{

  BL_PROFILE_VAR_NS("React", ReactInLoop);
  const amrex::Box& box = mfi.tilebox();
  const auto nc = static_cast<int>(box.numPts());
  auto const& rhoY = mf[lev].array(mfi);
  auto const& T = mf[lev].array(mfi, NUM_SPECIES);
  auto const& rhoE = mfE[lev].array(mfi);
  auto const& frcExt = rY_source_ext[lev].array(mfi);
  auto const& frcEExt = rY_source_energy_ext[lev].array(mfi);
  auto const& fc = fctCount[lev].array(mfi);
  auto const& mask = dummyMask[lev].array(mfi);
  amrex::Real time = 0.0;
  amrex::Real dt_lev = dt / std::pow(2, lev);
  amrex::Real dt_incr = dt_lev / ndt;
  if (omp_thread == 0) {
    amrex::Print() << "  [" << lev << "]"
                   << " integrating " << nc << " cells \n";
  }
  /* Solve */
  BL_PROFILE_VAR_START(ReactInLoop);
  std::ofstream myfile;
  myfile.open(outputFolderHR + "/PPreaction.txt");
  myfile << 0 << " " << T.dataPtr()[0] << "\n";
  double timeElapsed = 0;
  for (int ii = 0; ii < ndt; ++ii) {
    reactor->react(
      box, rhoY, frcExt, T, rhoE, frcEExt, fc, mask, dt_incr, time
#ifdef AMREX_USE_GPU
      ,
      amrex::Gpu::gpuStream()
#endif
    );

    dt_incr = dt_lev / ndt;
    timeElapsed += dt_incr;
    amrex::Gpu::Device::streamSynchronize();
    myfile << timeElapsed << " " << T.dataPtr()[0] << "\n";
  }
  BL_PROFILE_VAR_STOP(ReactInLoop);
}

inline void
doReact_1dArray(
  int& lev,
  amrex::Real& dt,
  int& ndt,
  int& omp_thread,
  int& ode_ncells,
  amrex::MFIter& mfi,
  amrex::Vector<amrex::MultiFab>& mf,
  amrex::Vector<amrex::MultiFab>& rY_source_ext,
  amrex::Vector<amrex::MultiFab>& mfE,
  amrex::Vector<amrex::MultiFab>& rY_source_energy_ext,
  amrex::Vector<amrex::MultiFab>& fctCount,
  amrex::Vector<amrex::iMultiFab>& dummyMask,
  std::unique_ptr<pele::physics::reactions::ReactorBase>& reactor,
  const std::string& outputFolderHR)
{

  BL_PROFILE_VAR_NS("Allocs", Allocs);
  BL_PROFILE_VAR_NS("Flatten", mainflatten);
  BL_PROFILE_VAR_NS("React", ReactInLoop);
  int extra_cells = 0;
  const amrex::Box& box = mfi.tilebox();
  const auto nc = static_cast<int>(box.numPts());
  auto const& rhoY = mf[lev].array(mfi);
  auto const& T = mf[lev].array(mfi, NUM_SPECIES);
  auto const& rhoE = mfE[lev].array(mfi);
  auto const& frcExt = rY_source_ext[lev].array(mfi);
  auto const& frcEExt = rY_source_energy_ext[lev].array(mfi);
  auto const& fc = fctCount[lev].array(mfi);
  auto const& mask = dummyMask[lev].array(mfi);

#ifdef AMREX_USE_GPU
  ode_ncells = nc;
#endif
  // Pad to a whole number of ode_ncells batches
  extra_cells = (ode_ncells - nc % ode_ncells) % ode_ncells;
  if (omp_thread == 0) {
    amrex::Print() << " Integrating " << nc << " cells with a " << ode_ncells
                   << " ode cell buffer ";
    amrex::Print() << "(" << extra_cells << " extra cells) \n";
  }

  BL_PROFILE_VAR_START(Allocs);
  int nCells = nc + extra_cells;

#ifdef AMREX_USE_GPU
  auto tmp_vect_d = (amrex::Real*)amrex::The_Device_Arena()->alloc(
    nCells * (NUM_SPECIES + 1) * sizeof(amrex::Real));
  auto tmp_src_vect_d = (amrex::Real*)amrex::The_Device_Arena()->alloc(
    nCells * NUM_SPECIES * sizeof(amrex::Real));
  auto tmp_vect_energy_d = (amrex::Real*)amrex::The_Device_Arena()->alloc(
    nCells * sizeof(amrex::Real));
  auto tmp_src_vect_energy_d = (amrex::Real*)amrex::The_Device_Arena()->alloc(
    nCells * sizeof(amrex::Real));
  auto tmp_fc_d =
    (long int*)amrex::The_Device_Arena()->alloc(nCells * sizeof(amrex::Real));
  auto tmp_mask_d = (amrex::Real*)amrex::The_Device_Arena()->alloc(
    nCells * sizeof(amrex::Real));
#endif

  auto* tmp_vect = new amrex::Real[nCells * (NUM_SPECIES + 1)];
  auto* tmp_src_vect = new amrex::Real[nCells * NUM_SPECIES];
  auto* tmp_vect_energy = new amrex::Real[nCells];
  auto* tmp_src_vect_energy = new amrex::Real[nCells];
  auto* tmp_fc = new long int[nCells];
  auto* tmp_mask = new int[nCells];

  BL_PROFILE_VAR_STOP(Allocs);

  BL_PROFILE_VAR_START(mainflatten);
#ifndef AMREX_USE_GPU
  reactor->flatten(
    box, nCells, rhoY, frcExt, T, rhoE, frcEExt, tmp_vect, tmp_src_vect,
    tmp_vect_energy, tmp_src_vect_energy);

  // The padding cells: copies of the box's first cell
  const auto lo = amrex::lbound(box);
  for (int icell = nc; icell < nc + extra_cells; icell++) {
    for (int sp = 0; sp < NUM_SPECIES; sp++) {
      tmp_vect[icell * (NUM_SPECIES + 1) + sp] = rhoY(lo.x, lo.y, lo.z, sp);
      tmp_src_vect[icell * NUM_SPECIES + sp] = frcExt(lo.x, lo.y, lo.z, sp);
    }
    tmp_vect[icell * (NUM_SPECIES + 1) + NUM_SPECIES] = T(lo.x, lo.y, lo.z);
    tmp_vect_energy[icell] = rhoE(lo.x, lo.y, lo.z);
    tmp_src_vect_energy[icell] = frcEExt(lo.x, lo.y, lo.z);
    tmp_mask[icell] = mask(lo.x, lo.y, lo.z);
  }
#else
  reactor->flatten(
    box, nCells, rhoY, frcExt, T, rhoE, frcEExt, tmp_vect_d, tmp_src_vect_d,
    tmp_vect_energy_d, tmp_src_vect_energy_d);

  amrex::Gpu::copy(
    amrex::Gpu::deviceToHost, tmp_vect_d,
    tmp_vect_d + nCells * (NUM_SPECIES + 1), tmp_vect);
  amrex::Gpu::copy(
    amrex::Gpu::deviceToHost, tmp_src_vect_d,
    tmp_src_vect_d + nCells * NUM_SPECIES, tmp_src_vect);
  amrex::Gpu::copy(
    amrex::Gpu::deviceToHost, tmp_vect_energy_d, tmp_vect_energy_d + nCells,
    tmp_vect_energy);
  amrex::Gpu::copy(
    amrex::Gpu::deviceToHost, tmp_src_vect_energy_d,
    tmp_src_vect_energy_d + nCells, tmp_src_vect_energy);
#endif
  BL_PROFILE_VAR_STOP(mainflatten);

  /* Solve */
  BL_PROFILE_VAR_START(ReactInLoop);
  for (int i = 0; i < nCells; i += ode_ncells) {
    tmp_fc[i] = 0;
    amrex::Real time = 0.0;
    amrex::Real dt_lev = dt / std::pow(2, lev);
    amrex::Real dt_incr = dt_lev / ndt;
    std::ofstream myfile;
    myfile.open(outputFolderHR + "/PPreaction.txt");
    myfile << 0 << " " << T.dataPtr()[0] << "\n";
    double timeElapsed = 0;
    for (int ii = 0; ii < ndt; ++ii) {
      tmp_fc[i] += reactor->react(
        &tmp_vect[i * (NUM_SPECIES + 1)], &tmp_src_vect[i * NUM_SPECIES],
        &tmp_vect_energy[i], &tmp_src_vect_energy[i], dt_incr, time, ode_ncells
#ifdef AMREX_USE_GPU
        ,
        amrex::Gpu::gpuStream()
#endif
      );
      dt_incr = dt_lev / ndt;
      timeElapsed += dt_incr;
      for (int ic = i + 1; ic < i + ode_ncells; ++ic) {
        tmp_fc[ic] = tmp_fc[i];
      }
      amrex::Gpu::Device::streamSynchronize();
      // Compute temperature: This is necessary for ignition delay calculation
#ifndef AMREX_USE_GPU
      reactor->unflatten(
        box, nCells, rhoY, T, rhoE, frcEExt, fc, tmp_vect, tmp_vect_energy,
        tmp_fc, dt);
#else

      amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, tmp_vect,
        tmp_vect + nCells * (NUM_SPECIES + 1), tmp_vect_d);
      amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, tmp_src_vect,
        tmp_src_vect + nCells * NUM_SPECIES, tmp_src_vect_d);
      amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, tmp_vect_energy, tmp_vect_energy + nCells,
        tmp_vect_energy_d);
      amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, tmp_src_vect_energy,
        tmp_src_vect_energy + nCells, tmp_src_vect_energy_d);
      amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, tmp_fc, tmp_fc + nCells, tmp_fc_d);

      reactor->unflatten(
        box, nCells, rhoY, T, rhoE, frcEExt, fc, tmp_vect_d, tmp_vect_energy_d,
        tmp_fc_d, dt);
#endif
      myfile << timeElapsed << " " << T.dataPtr()[0] << "\n";
    }
  }
  BL_PROFILE_VAR_STOP(ReactInLoop);

  BL_PROFILE_VAR_START(mainflatten);
#ifndef AMREX_USE_GPU
  reactor->unflatten(
    box, nCells, rhoY, T, rhoE, frcEExt, fc, tmp_vect, tmp_vect_energy, tmp_fc,
    dt);
#else

  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, tmp_vect, tmp_vect + nCells * (NUM_SPECIES + 1),
    tmp_vect_d);
  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, tmp_src_vect, tmp_src_vect + nCells * NUM_SPECIES,
    tmp_src_vect_d);
  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, tmp_vect_energy, tmp_vect_energy + nCells,
    tmp_vect_energy_d);
  amrex::Gpu::copy(
    amrex::Gpu::hostToDevice, tmp_src_vect_energy, tmp_src_vect_energy + nCells,
    tmp_src_vect_energy_d);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, tmp_fc, tmp_fc + nCells, tmp_fc_d);

  reactor->unflatten(
    box, nCells, rhoY, T, rhoE, frcEExt, fc, tmp_vect_d, tmp_vect_energy_d,
    tmp_fc_d, dt);
#endif
  BL_PROFILE_VAR_STOP(mainflatten);

  delete[] tmp_vect;
  delete[] tmp_src_vect;
  delete[] tmp_vect_energy;
  delete[] tmp_src_vect_energy;
  delete[] tmp_fc;
  delete[] tmp_mask;
#ifdef AMREX_USE_GPU
  // unflatten reads these on this box's stream: wait for it before freeing,
  // or the next box, on another stream, can be given the same memory
  amrex::Gpu::streamSynchronize();
  amrex::The_Device_Arena()->free(tmp_vect_d);
  amrex::The_Device_Arena()->free(tmp_src_vect_d);
  amrex::The_Device_Arena()->free(tmp_vect_energy_d);
  amrex::The_Device_Arena()->free(tmp_src_vect_energy_d);
  amrex::The_Device_Arena()->free(tmp_fc_d);
  amrex::The_Device_Arena()->free(tmp_mask_d);
#endif
}
