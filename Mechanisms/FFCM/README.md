# FFCM

## Source

FFCM-1, the Foundational Fuel Chemistry Model for H2/CO/C1 (draft v1.0c, released 31 May 2016). 38 species, 291 reactions. Its two CH3CHO (+M) decompositions use the SRI falloff, which no other mechanism here does.

```bibtex
@misc{FFCM1,
  author = {Smith, G. P. and Tao, Y. and Wang, H.},
  title = {Foundational Fuel Chemistry Model Version 1.0 ({FFCM-1})},
  howpublished = {\url{http://web.stanford.edu/group/haiwanglab/FFCM-1/index.html}},
  year = {2016}
}
```

## Changes to the published files

`mechanism.inp`, `therm.dat` and `tran.dat` are the published files, cut where they leave the Chemkin format, so that `ck2yaml` converts them:

- `therm.dat` ends before its trailing `ENDOFDATA` line.
- `tran.dat` ends before its `END` line, which is followed by pair-specific diffusion fits for light species (H, H2, N with He, Ar, N2 and others; Middha et al., Stallcop et al.) that neither Chemkin's transport format nor Cantera's has. CEPTR computes every binary diffusion coefficient from the species' Lennard-Jones parameters, so those corrections are left out.
