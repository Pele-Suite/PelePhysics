# Analytically Reduced Mechanisms
!!This mechanism is the skeletal version. !!

There is a fortran routine to reduce it even more to an ARC. However in that case the species production rates
should NOT be evaluated via the reactions provided in the chemkin reaction data file.

Note that if a .cpp file is generated at this point, 
it will implement the skeletal version of the reduced mechanism and it will not use the *.f routine.

## Source

Hemanth Kolla's CO/H2 mechanism: the skeletal mechanism of Hawkes and Sankaran with H2O2 and its reactions added, reduced from the C1 mechanism of Li et al. (input header). 12 species, 29 reactions.

```bibtex
@article{Hawkes2007,
  author = {Hawkes, Evatt R. and Sankaran, Ramanan and Sutherland, James C. and Chen, Jacqueline H.},
  title = {Scalar mixing in direct numerical simulations of temporally evolving plane jet flames with skeletal {CO/H$_2$} kinetics},
  journal = {Proceedings of the Combustion Institute},
  volume = {31},
  number = {1},
  pages = {1633--1640},
  year = {2007},
  doi = {10.1016/j.proci.2006.08.079}
}

@article{Li2007,
  author = {Li, Juan and Zhao, Zhenwei and Kazakov, Andrei and Chaos, Marcos and Dryer, Frederick L. and Scire, James J.},
  title = {A comprehensive kinetic mechanism for {CO}, {CH$_2$O}, and {CH$_3$OH} combustion},
  journal = {International Journal of Chemical Kinetics},
  volume = {39},
  number = {3},
  pages = {109--136},
  year = {2007},
  doi = {10.1002/kin.20218}
}
```
