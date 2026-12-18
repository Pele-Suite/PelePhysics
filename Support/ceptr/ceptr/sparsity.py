"""Sparsity patterns."""

import ceptr.writer as cw


def sparsity(fstream, species_info):
    """Write the SPARSITY_* functions, from the generated Jacobian patterns.

    aJacobian_csr_pattern and aJacobian_precond_csr_pattern (mechanism.H)
    give the patterns, which hold for both consP and include the diagonal.
    The symbolic QSS Jacobian has no generated pattern: its nonzeros at one
    state, and the diagonal, are taken instead.
    """
    n_species = species_info.n_species
    n = n_species + 1
    qss = species_info.n_qssa_species > 0

    cw.writer(fstream)
    cw.writer(fstream, "namespace {")
    cw.writer(
        fstream,
        cw.comment(
            "a compressed sparse row (CSR) pattern (base 0) of one cell's Jacobian"
        ),
    )
    cw.writer(fstream, "struct JacobianPattern {")
    cw.writer(fstream, "amrex::Vector<int> row_ptr, col_idx;")
    cw.writer(fstream, "};")
    cw.writer(fstream)

    if qss:
        cw.writer(
            fstream,
            cw.comment(
                "the nonzeros of the chemistry Jacobian at 1500 K and uniform"
                " concentrations, and the diagonal"
            ),
        )
        cw.writer(
            fstream, "AMREX_NO_INLINE JacobianPattern probed_pattern(const int consP)"
        )
        cw.writer(fstream, "{")
        cw.writer(fstream, f"amrex::GpuArray<amrex::Real,{n * n}> Jac = {{0.0}};")
        cw.writer(fstream, f"amrex::GpuArray<amrex::Real,{n_species}> conc = {{0.0}};")
        cw.writer(fstream, f"for (int k=0; k<{n_species}; k++) {{")
        cw.writer(fstream, f"conc[k] = 1.0/ {n_species:f} ;")
        cw.writer(fstream, "}")
        cw.writer(fstream, "aJacobian(Jac.data(), conc.data(), 1500.0, consP);")
        cw.writer(fstream, "JacobianPattern p;")
        cw.writer(fstream, "p.row_ptr.push_back(0);")
        cw.writer(fstream, f"for (int m=0; m<{n}; m++) {{")
        cw.writer(fstream, f"for (int k=0; k<{n}; k++) {{")
        cw.writer(fstream, f"if (k == m || Jac[{n}*k + m] != 0.0) {{")
        cw.writer(fstream, "p.col_idx.push_back(k);")
        cw.writer(fstream, "}")
        cw.writer(fstream, "}")
        cw.writer(fstream, "p.row_ptr.push_back(static_cast<int>(p.col_idx.size()));")
        cw.writer(fstream, "}")
        cw.writer(fstream, "return p;")
        cw.writer(fstream, "}")
        cw.writer(fstream)

    cw.writer(
        fstream,
        cw.comment("the pattern of aJacobian, or with precond aJacobian_precond"),
    )
    consp = "const int consP" if qss else "const int /*consP*/"
    cw.writer(fstream, f"JacobianPattern jacobian_pattern(const bool precond, {consp})")
    cw.writer(fstream, "{")

    def generated(function, count):
        cw.writer(fstream, f"p.row_ptr.resize({n + 1});")
        cw.writer(fstream, f"p.col_idx.resize({count});")
        cw.writer(fstream, f"{function}(p.row_ptr.data(), p.col_idx.data());")

    cw.writer(fstream, "JacobianPattern p;")
    cw.writer(fstream, "if (precond) {")
    generated("aJacobian_precond_csr_pattern", "NUM_PRECOND_JAC_ENTRIES")
    cw.writer(fstream, "} else {")
    if qss:
        cw.writer(fstream, "p = probed_pattern(consP);")
    else:
        generated("aJacobian_csr_pattern", "NUM_JAC_ENTRIES")
    cw.writer(fstream, "}")
    cw.writer(fstream, "return p;")
    cw.writer(fstream, "}")
    cw.writer(fstream)

    cw.writer(
        fstream,
        cw.comment("the CSR pattern of NCELLS cells, block diagonal, from base"),
    )
    cw.writer(
        fstream,
        "void write_csr(const JacobianPattern& p, int * colVals, int * rowPtrs,"
        " const int NCELLS, const int base)",
    )
    cw.writer(fstream, "{")
    cw.writer(fstream, "const int nnz = static_cast<int>(p.col_idx.size());")
    cw.writer(fstream, "rowPtrs[0] = base;")
    cw.writer(fstream, "for (int nc=0; nc<NCELLS; nc++) {")
    cw.writer(fstream, f"for (int m=0; m<{n}; m++) {{")
    cw.writer(fstream, f"rowPtrs[nc*{n} + m + 1] = base + nc*nnz + p.row_ptr[m + 1];")
    cw.writer(fstream, "}")
    cw.writer(fstream, "for (int i=0; i<nnz; i++) {")
    cw.writer(fstream, f"colVals[nc*nnz + i] = base + nc*{n} + p.col_idx[i];")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream)

    cw.writer(
        fstream,
        cw.comment(
            "the CSC pattern (base 0) of NCELLS cells, block diagonal, and the"
            " dense position (column-major) of each entry of one cell"
        ),
    )
    cw.writer(
        fstream,
        "void write_csc(const JacobianPattern& p, int * rowVals, int * colPtrs,"
        " int * dense, const int NCELLS)",
    )
    cw.writer(fstream, "{")
    cw.writer(fstream, "const int nnz = static_cast<int>(p.col_idx.size());")
    cw.writer(fstream, f"amrex::Vector<int> col_ptr({n + 1}, 0);")
    cw.writer(fstream, "for (int i=0; i<nnz; i++) {")
    cw.writer(fstream, "col_ptr[p.col_idx[i] + 1]++;")
    cw.writer(fstream, "}")
    cw.writer(fstream, f"for (int k=0; k<{n}; k++) {{")
    cw.writer(fstream, "col_ptr[k + 1] += col_ptr[k];")
    cw.writer(fstream, "}")
    cw.writer(fstream, cw.comment("the rows of each column, in order"))
    cw.writer(fstream, "amrex::Vector<int> row_idx(nnz);")
    cw.writer(fstream, "amrex::Vector<int> next(col_ptr);")
    cw.writer(fstream, f"for (int m=0; m<{n}; m++) {{")
    cw.writer(fstream, "for (int i=p.row_ptr[m]; i<p.row_ptr[m + 1]; i++) {")
    cw.writer(fstream, "row_idx[next[p.col_idx[i]]++] = m;")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "colPtrs[0] = 0;")
    cw.writer(fstream, "for (int nc=0; nc<NCELLS; nc++) {")
    cw.writer(fstream, f"for (int k=0; k<{n}; k++) {{")
    cw.writer(fstream, f"colPtrs[nc*{n} + k + 1] = nc*nnz + col_ptr[k + 1];")
    cw.writer(fstream, "for (int i=col_ptr[k]; i<col_ptr[k + 1]; i++) {")
    cw.writer(fstream, f"rowVals[nc*nnz + i] = nc*{n} + row_idx[i];")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "if (dense != nullptr) {")
    cw.writer(fstream, f"for (int k=0; k<{n}; k++) {{")
    cw.writer(fstream, "for (int i=col_ptr[k]; i<col_ptr[k + 1]; i++) {")
    cw.writer(fstream, f"dense[i] = {n}*k + row_idx[i];")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "}")
    cw.writer(fstream, "} // namespace")

    def function(comment, signature, body):
        cw.writer(fstream)
        cw.writer(fstream, cw.comment(comment))
        cw.writer(fstream, signature)
        cw.writer(fstream, "{")
        cw.writer(fstream, body)
        cw.writer(fstream, "}")

    function(
        "the number of entries of the chemistry Jacobian (the same as the"
        " system Jacobian's: the patterns include the diagonal)",
        "void SPARSITY_INFO( int * nJdata, const int * consP, int NCELLS)",
        "*nJdata = NCELLS * static_cast<int>(jacobian_pattern(false,"
        " *consP).col_idx.size());",
    )
    function(
        "the number of entries of the system Jacobian",
        "void SPARSITY_INFO_SYST( int * nJdata, const int * consP, int NCELLS)",
        "SPARSITY_INFO(nJdata, consP, NCELLS);",
    )
    function(
        "the number of entries of the simplified (for preconditioning) system Jacobian",
        "void SPARSITY_INFO_SYST_SIMPLIFIED( int * nJdata, const int * consP)",
        "nJdata[0] = static_cast<int>(jacobian_pattern(true, *consP).col_idx.size());",
    )
    function(
        "the sparsity pattern of the chemistry Jacobian in CSC format -- base 0",
        "void SPARSITY_PREPROC_CSC(int *  rowVals, int *  colPtrs, const"
        " int * consP, int NCELLS)",
        "write_csc(jacobian_pattern(false, *consP), rowVals, colPtrs, nullptr,"
        " NCELLS);",
    )
    function(
        "the sparsity pattern of the chemistry Jacobian in CSR format, base 0 or 1",
        "void SPARSITY_PREPROC_CSR(int * colVals, int * rowPtrs, const int"
        " * consP, int NCELLS, int base)",
        "write_csr(jacobian_pattern(false, *consP), colVals, rowPtrs, NCELLS, base);",
    )
    function(
        "the sparsity pattern of the system Jacobian in CSR format, base 0 or 1",
        "void SPARSITY_PREPROC_SYST_CSR(int * colVals, int * rowPtr, const"
        " int * consP, int NCELLS, int base)",
        "SPARSITY_PREPROC_CSR(colVals, rowPtr, consP, NCELLS, base);",
    )
    function(
        "the sparsity pattern of the simplified (for precond) system Jacobian"
        " in CSC format -- base 0, with the dense position of each entry in indx",
        "void SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(int * rowVals, int *"
        " colPtrs, int * indx, const int * consP)",
        "write_csc(jacobian_pattern(true, *consP), rowVals, colPtrs, indx, 1);",
    )
    function(
        "the sparsity pattern of the simplified (for precond) system Jacobian"
        " in CSR format, base 0 or 1",
        "void SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(int * colVals, int *"
        " rowPtr, const int * consP, int base)",
        "write_csr(jacobian_pattern(true, *consP), colVals, rowPtr, 1, base);",
    )
