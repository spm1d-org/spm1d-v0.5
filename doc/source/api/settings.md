# Settings

## Package settings

`spm1d.settings` sets package-wide behavior including especially: warnings and progress bars. For example, all **spm1d** warnings can be enabled/disabled with:

```python
spm1d.settings.enable_warnings( False )
```

```{eval-rst}
.. currentmodule:: spm1d._settings

.. autoclass:: SPM1DSettings
   :members:
   :exclude-members: __init__, __new__
```

<br>

## System configuration for bug reports

To facilitate [bug reporting](https://spm1d.org/support), `spm1d.get_config()` collects the versions of **spm1d** and its main dependencies that you are using.


```{eval-rst}
.. currentmodule:: spm1d

.. autofunction:: get_config

.. autoclass:: spm1d._support.Config
   :members:
   :exclude-members: __init__, __new__
```

<br>
<br>
