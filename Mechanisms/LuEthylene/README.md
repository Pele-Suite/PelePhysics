# Analytically Reduced Mechanisms
!!This mechanism is the skeletal version. !!

There is a fortran routine to reduce it even more to an ARC. However in that case the production rate 
of the species should NOT be evaluated via the reactions provided in the chemkin reaction data file.

Note that if a .cpp file is generated at this point, 
it will implement the skeletal version of the reduced mechanism and it will not use the *.f routine.

## Source

The 32-species skeletal mechanism for C2H4/air of Luo et al. (input header). The header gives 2011, when the paper appeared online. 32 species, 206 reactions.

```bibtex
@article{Luo2012CEMA,
  author = {Luo, Zhaoyu and Yoo, Chun Sang and Richardson, Edward S. and Chen, Jacqueline H. and Law, Chung K. and Lu, Tianfeng},
  title = {Chemical explosive mode analysis for a turbulent lifted ethylene jet flame in highly-heated coflow},
  journal = {Combustion and Flame},
  volume = {159},
  number = {1},
  pages = {265--274},
  year = {2012},
  doi = {10.1016/j.combustflame.2011.05.023}
}
```
