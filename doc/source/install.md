# Installation



## Install

```bash
pip install spm1d
```

Example datasets from [jiku-data](https://github.com/jiku-pro/jiku-data) can be optionally installed using:

```bash
pip install "spm1d[data]"
```

Installing the data is necessary only if you wish to run all examples in this documentation.
<br>

## Verify

```python
import spm1d
print( spm1d.__version__ )
```

```{parsed-literal}
:class: spm1d-output

{{ release }}
```

If `import spm1d` executes without errors then it has been successfully installed. 

Verify that `print( spm1d.__version__ )` prints the latest version: {{ release }} .

<br>

## Requirements

Python 3.10 or newer

- [numpy](https://numpy.org) --- numpy's linear algebra library used extensively in **spm1d** statistics calculations
- [scipy](https://scipy.org) --- miscellaneous statistics and linear algebra functions
- [matplotlib](https://matplotlib.org) --- plotting and visualizations
- [rft1d](https://github.com/spm1d-org/rft1d)  --- random field theory probability calculations for one-dimensional continua
-  [h5py](https://www.h5py.org)    --- saving and loading **spm1d** results in HDF5 format
- [formulaic](https://matthewwardrop.github.io/formulaic/)  --- parsing model formulas such as `"y ~ A + B"`

<br>

## Downgrade

You can downgrade to the most recent 0.4 version using:

```bash
pip install "spm1d<0.5"
```

or you can install a specific previous version ℹ️ using, for example:

```bash
pip install "spm1d==0.4.56"
```

```{dropdown}  ℹ️ Previous versions
- For **spm1d** versions earlier than 0.4: only bug support is available
- Running version 0.4 scripts run under 0.5 may require changes (see [migrating from 0.4](start_here/migration.md)).
```


<br>
<br>
