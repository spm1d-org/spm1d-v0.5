# spm1d

**One-dimensional Statistical Parametric Mapping**: hypothesis testing for
smooth one-dimensional data (time series, trajectories, curves) using random field theory and related inference methods.

Find this package useful? Please press star ★ , thank you!

[![PyPI](https://img.shields.io/pypi/v/spm1d)](https://pypi.org/project/spm1d/)
[![Python](https://img.shields.io/pypi/pyversions/spm1d)](https://pypi.org/project/spm1d/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE.txt)


## Documentation

- See the [gallery](https://spm1d.org/spm1d-v0.5/gallery) for an overview.
- Full documentation is available [here](https://spm1d.org/spm1d-v0.5/).
- **spm1d** 0.5 is a major new version. Code written for **spm1d** 0.4 may require relatively minor changes. Refer to: [changes from 0.4.](https://spm1d.org/spm1d-v0.5/start_here/migration)



## Install

**spm1d** 0.5 requires Python 3.10 or newer. Install using:

```bash
pip install spm1d
```

To also install the example datasets used in the documentation:

```bash
pip install "spm1d[data]"
```

to stay on 0.4 for an existing analysis use:

```bash
pip install "spm1d<0.5"
```



## Example

```python
import spm1d
import jikudata as jd

dataset = jd.PlantarArchAngle()   # 1D dataset
y, A    = dataset.y, dataset.x    # (20,101) array of responses, and (20,) array of condition labels
y0      = y[ A == 0 ]             # (10,101) array:  group 0
y1      = y[ A == 1 ]             # (10,101) array:  group 1
t       = spm1d.stats.ttest_paired( y1, y0 )  # test statistic for  y1 - y0
ti      = t.inference( 0.05 )     # inference at alpha = 0.05 
print( ti )                       # threshold, clusters, p values 
ti.plot()                         # test statistic field with suprathreshold clusters
```

![SPM{t} with its critical threshold and one suprathreshold cluster](https://raw.githubusercontent.com/spm1d-org/spm1d-v0.5/main/.github/readme_example.png)

(The example datasets need `pip install "spm1d[data]"`.)




## Versions

| Version | Status | Location |
|---|---|---|
| **0.5** (Python) | current | this repository · [PyPI](https://pypi.org/project/spm1d/) · [docs](https://spm1d.org/spm1d-v0.5/) |
| 0.4 (Python) | maintenance only (bug fixes) | [spm1d-v0.4](https://github.com/spm1d-org/spm1d-v0.4) · [docs](https://spm1d.org/spm1d-v0.4/) |
| 0.4 (MATLAB) | maintenance only (bug fixes) | [spm1d-matlab-v0.4](https://github.com/spm1d-org/spm1d-matlab-v0.4) |

All versions are available at [spm1d.org](https://spm1d.org).



## Support

Support is provided by the spm1d.org organization.

Please refer to [spm1d.org/support](https://spm1d.org/support) for details.



## Citing

If spm1d contributes to published work, please cite:

> Pataky TC (2012). One-dimensional statistical parametric mapping in Python.
> *Computer Methods in Biomechanics and Biomedical Engineering* 15(3): 295–301.
> https://doi.org/10.1080/10255842.2010.527837



A machine-readable citation is in [CITATION.cff](CITATION.cff).



## Contributing

Please see the [spm1d.org contributing guidelines and AI policy](https://spm1d.org/contributing/).



## License

GPL-3.0-or-later. See [LICENSE.txt](LICENSE.txt).
