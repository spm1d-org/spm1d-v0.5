# New users: JupyterLab

[JupyterLab Desktop](https://github.com/jupyterlab/jupyterlab-desktop) is the easiest way to get started with **spm1d** in an app that you can install on your PC. It is free to download, install and use, and no registration required.

<br>
<br>

## Step 1: Install JupyterLab Desktop

1. Download an installer from the [JupyterLab Desktop download page](https://github.com/jupyterlab/jupyterlab-desktop/releases/latest).
2. Run the installer and follow its instructions.
3. Open JupyterLab Desktop.

```{dropdown} If JupyterLab Desktop cannot find Python
If JupyterLab Desktop cannot find Python the first time it starts, you can install Python as follows:
1. Click the menu button at the top right of the JupyterLab Desktop window and choose **Manage Python environments**.
2. Open the **Create new** tab and choose the option that creates a copy of the bundled environment.
3. Enter a name for the environment (e.g., `my_spm1d_env` ) and click **Create**.
```

<br>
<br>

## Step 2: Install spm1d

Create a new notebook from the JupyterLab Desktop start screen. After the notebook appears enter the following command into the first cell, and run the cell by pressing <kbd>SHIFT</kbd>+<kbd>ENTER</kbd>.

```bash
pip install spm1d
```

The **spm1d** installation usually takes only a few seconds. Then check the installation by running the following commands in a new cell.

```python
import spm1d
print( spm1d.__version__ )
```

If these commands print a version number without any errors, then **spm1d** is ready to use. 

<br>

```{image} /_static/figures/start_here/gifs/install_light.gif
:alt: Installing spm1d in JupyterLab
:width: 80%
:class: only-light
```
```{image} /_static/figures/start_here/gifs/install_dark.gif
:alt: Installing spm1d in JupyterLab
:width: 80%
:class: only-dark
```

<br>
<br>

In JupyterLab Desktop you need to install **spm1d** only once;  **spm1d** will stay in JupyterLab's environment even if you quit and relaunch the app. You can delete **spm1d** from JupyterLab Desktop's environment any time using:

```
pip uninstall -y spm1d
```

You can upgrade to the most recent version of **spm1d** using:

```
pip install --upgrade spm1d
```

You can install a specific version using:

```
pip install spm1d==0.5.0
```


<br>
<br>
<br>

## Step 3: Analysis

Here are two CSV files that are used in the screencast below:

{download}`group0.csv <data/group0.csv>`  {download}`group1.csv <data/group1.csv>`

Each file contains `(J,Q)` data, where `J` and `Q` are the numbers of observations (rows), and domain points (columns), respectively. In this example each file has `(J,Q) = (6, 101)` data.

Jupyter looks for files in the folder that contains the notebook. To run this example, download the two CSV files and copy them into the same folder as your notebook. If you are not sure where the current notebook is saved, run the following commands, which will print the full path to the notebook's parent folder.

```python
import os
print( os.getcwd() )
```



The file browser on the left side of JupyterLab (View > File Browser) shows the contents of the active notebook's folder, so check there to ensure that you can see the two CSV files. You can also drag the files from your computer into the file browser to copy them into this folder.

The first cell loads the two CSV files using numpy.

```python
import numpy as np
import spm1d

y0 = np.loadtxt('group0.csv', delimiter=',')
y1 = np.loadtxt('group1.csv', delimiter=',')
```

The second cell plots the mean and standard deviation of each group.

```python
spm1d.plot.plot_mean_sd(y0)
spm1d.plot.plot_mean_sd(y1, linecolor='r', facecolor='r')
```

The third cell conducts a two-sample t test and plots the result. The `ttest2` function calculates the t-value at every point in the domain, and the `inference` method calculates probability values, including the critical threshold for a significance level of α = 0.05.

```python
spm = spm1d.stats.ttest2(y1, y0)
spmi = spm.inference(0.05)
spmi.plot()
```

<br>
<br>

```{image} /_static/figures/start_here/gifs/spm1d_ttest2_light.gif
:alt: A two-sample t test in a notebook
:width: 80%
:class: only-light
```
```{image} /_static/figures/start_here/gifs/spm1d_ttest2_dark.gif
:alt: A two-sample t test in a notebook
:width: 80%
:class: only-dark
```

In the resulting figure the dashed horizontal lines show the critical threshold. The t-value continuum (the thick curved line) exceeds the threshold, which indicates a statistically significant difference between the two groups' means.

<br>
<br>

## Next steps

- The [first analyses](first_analyses.md) page explains **spm1d** results in more detail.
- The [gallery](../gallery/index.rst) provides an overview of **spm1d**'s functionality.

<br>
<br>
