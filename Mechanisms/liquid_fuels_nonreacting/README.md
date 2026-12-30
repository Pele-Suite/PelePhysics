This is a non-reactive mechanism for A1 (POSF10264), A2 (POSF10325), A3 (POSF10289), C1 (POSF11498), and air (O2, N2) with CO2 and H2O. The mechanism is based on the HyChem mechanism without low temperature chemistry available here: 
[https://web.stanford.edu/group/haiwanglab/HyChem/pages/download.html](https://web.stanford.edu/group/haiwanglab/HyChem/pages/download.html)

See the comments at the top of mechanism.inp for more details and citation
information.

The files included in `spray_input_files` are generated using FuelLib's `Export4Pele.py` script for use with the spray module of PelePhysics. More information about generating these input files can be found in [FuelLib's documentation](https://nrel.github.io/FuelLib/tutorials-export4pele.html). Note that the units in these files are in MKS as is required for PeleLMeX. Similar files can be created for PeleC using the option `--units cgs` in the `Export4Pele.py` script. As of 10/2025, PeleC only supports the MP liquid property model. Below is an example of how to generate the required input file for use with PeleC:

~~~
cd $FUELLIB_DIR/source
python Export4Pele.py --fuel_name posf10264 --units cgs --export_mix True --liq_prop_model mp
~~~

## Source

12 species, 0 reactions.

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
