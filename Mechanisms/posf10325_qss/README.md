This is a reduced version of the skeletal HyChem mechanism for A2
(Jet-A surrogate) without low temperature chemistry obtained here:
[https://web.stanford.edu/group/haiwanglab/HyChem/pages/download_cantera.html](https://web.stanford.edu/group/haiwanglab/HyChem/pages/download_cantera.html)

See the comments at the top of mechanism.inp for more details and citation
information.

Note that this may be a bit different from the reduced mechanism provided by
HyChem. It takes the same non-QSSA species, but rather than using the ckwyp.f
provided by HyChem, uses CEPTR to generate similar routines. Perhaps this
can lead to some minor differences.

## Source

41 species, 202 reactions (`skeletal.yaml`).

```bibtex
@article{Wang2018HyChemI,
  author = {Wang, Hai and Xu, Rui and Wang, Kun and Bowman, Craig T. and Hanson, Ronald K. and Davidson, David F. and Brezinsky, Kenneth and Egolfopoulos, Fokion N.},
  title = {A physics-based approach to modeling real-fuel combustion chemistry -- {I}. Evidence from experiments, and thermodynamic, chemical kinetic and statistical considerations},
  journal = {Combustion and Flame},
  volume = {193},
  pages = {502--519},
  year = {2018},
  doi = {10.1016/j.combustflame.2018.03.019}
}

@article{Xu2018HyChemII,
  author = {Xu, Rui and Wang, Kun and Banerjee, Sayak and Shao, Jiankun and Parise, Tom and Zhu, Yangye and Wang, Shengkai and Movaghar, Ashkan and Lee, Dong Joon and Zhao, Runhua and Han, Xu and Gao, Yang and Lu, Tianfeng and Brezinsky, Kenneth and Egolfopoulos, Fokion N. and Davidson, David F. and Hanson, Ronald K. and Bowman, Craig T. and Wang, Hai},
  title = {A physics-based approach to modeling real-fuel combustion chemistry -- {II}. Reaction kinetic models of jet and rocket fuels},
  journal = {Combustion and Flame},
  volume = {193},
  pages = {520--537},
  year = {2018},
  doi = {10.1016/j.combustflame.2018.03.021}
}
```
