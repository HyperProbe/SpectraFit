# SpectraFit

SpectraFit turns hyperspectral images into maps of chromophore concentrations (oxy- and deoxyhaemoglobin, cytochrome-c-oxidase, water, fat, and any absorber you add) using the modified Beer–Lambert law, or a physical model of diffuse reflectance (δ-P1) that gives every pixel its own optical pathlength. It has a graphical interface built on the [napari](https://napari.org) image viewer, and every analysis is saved as a small settings file so it can be repeated exactly.

![The SpectraFit window](docs/screenshot.png)

_The SpectraFit window after a fit (the picture shows simulated data). **1** The five tabs with all settings, used from left to right. **2** The image with the chosen map, here the change in total haemoglobin (ΔHbT); the cyan cross is the reference pixel, the small square the inspected pixel. **3** The Fit inspector: measured and fitted attenuation of the inspected pixel, with the contribution of each chromophore. **4** The result maps: click a name to show it._

---

## 1. Installing 

**macOS and Linux**

1. Download the `SpectraFit-app` zip file from the [latest release](https://github.com/HyperProbe/SpectraFit/releases/latest) and unzip it anywhere (e.g. your Downloads folder).
2. Open a Terminal in that folder. On macOS: right-click the folder in Finder → *Services* → *New Terminal at Folder*, or open Terminal, type `cd ` (with a space) and drag the folder into the window, then press Enter.
3. Type `bash install.sh` and press Enter.

It takes a few minutes and needs an internet connection. Everything goes into `~/.spectrafit` in your home folder; nothing else on the computer is changed. Afterwards you have:

* **macOS:** a `SpectraFit.command` file on your Desktop. Double-click it. A Terminal window opens alongside the program; leave it open, it shows messages.
* **Linux:** *SpectraFit* in your applications menu (and on the Desktop). If the installer says that libraries for the window are missing, install them with the command it shows (on Ubuntu mainly `libxcb-cursor0`). The log is `~/.spectrafit/logs/spectrafit.log`.
* The `spectrafit` command in the Terminal (if `~/.local/bin` is on your PATH).

To remove it: `bash uninstall.sh` in the same folder.

<details><summary>Alternative for people who already use conda or pip</summary>

```bash
pip install "./spectrafit[gui]"      # from the repository root, or "." inside this folder
spectrafit                            # opens the program
```
SpectraFit also appears in napari under *Plugins → SpectraFit*.
</details>


**Windows** (Windows 10 or 11, 64-bit)

For a short guide to installation and your first analysis, see [SpectraFit for Windows](https://github.com/HyperProbe/SpectraFit/blob/main/spectrafit/README-Windows.md) (online). No coding is needed.

1. Download `SpectraFit-<version>-windows-x64-setup.exe` from the [latest release](https://github.com/HyperProbe/SpectraFit/releases/latest). If your browser asks whether to keep the file, choose *Keep*.
2. Double-click the downloaded file. Windows may show a blue box saying *Windows protected your PC*, because the installer does not carry a digital signature yet. Click *More info*, then *Run anyway*.
3. Click through the installer. It installs SpectraFit for your user account only and needs no administrator rights. Everything it needs, including Python, is included.
4. Open **SpectraFit** from the Start menu.

To remove it: *Settings → Apps → Installed apps → SpectraFit → Uninstall*. Your results and any chromophores you added are kept. Close SpectraFit before updating or removing it.

If SpectraFit does not start, a message tells you where its log file is. Please [report the problem](https://github.com/HyperProbe/SpectraFit/issues) and attach that file.

**Without installing (portable version).** Download `SpectraFit-<version>-windows-x64.zip` instead. Right-click it → *Extract All…* and choose a short folder such as `C:\SpectraFit` (very long folder paths can make the extraction fail). Then double-click `SpectraFit.exe` in that folder. Keep the `_internal` folder next to it.

<details><summary>For people who program</summary>

* The command-line program is `SpectraFit-cli.exe`, in `%LOCALAPPDATA%\Programs\SpectraFit` (or in the portable folder). Use it wherever this guide says `spectrafit`.
* From source, in a Python 3.12 environment: `pip install "./spectrafit[gui]"` from the repository root. `spectrafit-gui` opens the program without a console window; `spectrafit gui` opens it from a console.
* Added chromophores are saved in `%LOCALAPPDATA%\SpectraFit\chromophores`; chromophores in the older location `~/.spectrafit/chromophores` are still read, and a file with the same name in the new folder takes precedence. The log is `%LOCALAPPDATA%\SpectraFit\logs\spectrafit.log`. The environment variable `SPECTRAFIT_HOME` moves this folder, on all platforms.
</details>


## 2. Using the program

The panel on the right has five tabs, used in order (the **User guide** button above them opens this guide). Click any pixel in the image at any time: the **Fit inspector** plots its spectrum, or after a fit the measured and fitted attenuation with each chromophore's contribution (for the δ-P1 reflectance model: the attenuation each causes on its own; these do not add up to the fit). Over the image the mouse pointer becomes a crosshair, and a small yellow square marks the pixel being inspected (zoom in and it frames exactly that pixel).

### Tab 1 · Data

| Setting | What to choose |
|---|---|
| Data | A `.mat` file, or an ENVI file (a data file plus its `.hdr` header, as in the HELICOID database: choose `raw` or `raw.hdr`, or simply the sample folder). For a time series: a folder with one `.mat` file per frame, or a single file with a 4-D array. |
| Cube variable | Detected automatically (`Ref_hyper` is preferred, as written by the HyperProbe system). |
| Axis order | Detected automatically. H = rows, W = columns, B = bands, T = time, in MATLAB order. |
| Wavelengths | Read from a variable in the file when present. Otherwise 385–1015 nm / 5 nm is assumed for 127 bands, or enter the first wavelength and step. |
| Values are | *Reflectance* if already calibrated; *Raw counts* to calibrate with white and dark references: R = (raw − dark)/(white − dark). References can be variables in the same file, other `.mat` files or ENVI files, with the same size as the image; a single line or a single spectrum is fine. A line may run along the rows or the columns; for a square image, where it could be either, it is read as one value per column (save it as rows×1×bands if it holds one value per row). For ENVI data with `whiteReference`/`darkReference` files next to it (HELICOID), *Raw counts* and both references are filled in automatically. |
| Time frames | Only for a time series: which frames to load, e.g. `0-49`, or `0-49:2` for every second one. Frames are counted from 0 as in the recording, everywhere in the program and in the results. |
| Binning | Averages n×n pixels while reading. 4 turns a 2048×2048 image into 512×512: 16× faster and less noisy. |
| Crop | Click *Draw…*, drag a rectangle on the image, then *Crop to drawn rectangle*. *Undo crop* goes back to the whole image. |

Then press **Load data**. A colour preview appears; the full reflectance cube is the hidden layer *SpectraFit: reflectance* (move the band slider below the image).

**Analysing the next image.** Choose the new file and press **Load data**. Everything that belonged to the previous image is cleared: its fit results and maps, the crop, the reference pixel or region, the fit region, and white/dark references that were filled in automatically. All other settings (model, chromophores, wavelength range, binning, output folder, processor cores) are kept, so the same analysis can be repeated. Choose the reference for the new image in tab 2. If you press *Run fit* without doing so, the program asks whether to reuse the reference pixel of the previous image (for the first image it opens tab 2). Reloading the *same* image, for example with other binning, keeps its crop and reference.

### Tab 2 · Reference

The differential Beer–Lambert law fits *changes* relative to a reference spectrum.

* **Single pixel:** click *Pick on image*, then click the pixel.
* **Mean of a region:** draw a polygon; its mean spectrum is the reference.
* **Spectrum from a file:** two columns, wavelength (nm) and reflectance, with decimal points or decimal commas (see *Adding a new chromophore*). A `.npy` or `.mat` file also works: a wavelength/value table, or one value per band of your image.
* **Earlier frame (time series):** every pixel is compared with itself in the chosen frame(s), e.g. a baseline before a stimulus.
* **No reference:** the absolute attenuation −ln R is fitted instead, with concentrations constrained to be ≥ 0 and a constant offset. Only available with the δ-P1 reflectance model, which is then selected in tab 3 with the other models greyed out: the Beer–Lambert models describe changes relative to a reference. Your earlier model comes back when you choose a reference again.

*Plot reference spectrum* shows what will be used.

### Tab 3 · Model

**Fit range** (default 530–750 nm) and wavelengths to **leave out** (e.g. `600-610, 700-705`).

**Model**, with a reference (ΔA = −ln(R / R_ref)). The default is *δ-P1 reflectance* with the brightness offset:

| Model | Equation | Fitted per pixel |
|---|---|---|
| Linear, no scattering | ΔA = PL · M Δc | Δc |
| Linear, empirical scattering term with fixed b | ΔA = PL · M Δc + s · Δa · (λ/λ₀)^−b | Δc, Δa (b is fixed, the same for reference and pixels) |
| Empirical scattering term, a and b free | ΔA = PL · M Δc + s · [a (λ/λ₀)^−b − a₀ (λ/λ₀)^−b₀] | Δc, a ∈ [0, a_max], b ∈ [0, b_max] |
| Linear, slope b | ΔA = PL · M Δc + Δb · μa,ref · PL · ln(λ/λ₀), PL from the δ-P1 or Jacques model | Δc, Δb (μs′ at λ₀ is held) |
| δ-P1 reflectance | ΔA = A(μa, μs′) − A(μa,ref, μs′,ref), with A = −ln R_d from the δ-P1 model (below) | Δc, b ∈ [0, b_max], and a unless it is held |

**Offset with a reference** (δ-P1 reflectance and *Linear, slope b*; on by default, but off for older settings files that name a model and do not mention it). Uneven light, tissue height or tilt changes ΔA by the same amount at every wavelength. *Brightness offset* absorbs this per pixel, limited to ±0.1 by default (`model.reference_offset`, `model.offset_max`).

***Linear, slope b*** is the δ-P1 reflectance model for small changes: A depends only on μa/μs′, so a scattering change acts as −μa·PL·Δln μs′. Use the δ-P1 model for blood-rich pixels.

Without a reference only the δ-P1 reflectance model is available; it is applied to A = −ln R, with concentrations ≥ 0 and an optional constant offset G. Here M holds the absorption spectra (natural log, cm⁻¹ per concentration unit) and PL is the pathlength in cm. The scattering factor is s = 1/(1 − g), with the same anisotropy g as the tissue optics (default 0.9, so s = 10, as in the paper code), and λ₀ = 500 nm (both editable under *Advanced*; an s entered there overrides 1/(1 − g)).

All models except δ-P1 reflectance are Beer–Lambert models: one pathlength curve is used for every pixel. In the first three the pathlength multiplies the absorption only, as in the modified Beer–Lambert law (A = PL · μa + G). **Their a and b are nuisance parameters, not the tissue's scattering:** the formula a·(λ/λ₀)^−b is the usual one for μs′, but here it is added directly to the attenuation, which is only an approximation. In diffuse reflectance more scattering lowers the attenuation, with the spectral shape μa·PL rather than a power law, so real scattering changes also end up in the concentrations. The Beer–Lambert models need a reference, because the pathlength options give the differential pathlength ∂A/∂μa, which describes changes and not the absolute attenuation.

In the *a and b free* model the reference's own scattering (a₀, b₀) is needed. It is either found by the same grid search as in the paper code (every grid point fits the whole subsampled image; the pair with the lowest mean error wins) or entered by hand. The default grid of 3 steps for a only tries a₀ = 0, 33.3 and 66.7; increase *a steps* for a finer search.

**δ-P1 reflectance model.** Instead of a pathlength, this model computes each pixel's diffuse reflectance from its own absorption μa = Σ c · spectrum and reduced scattering μs′ = a (λ/λ₀)^−b, using the δ-P1 approximation of light transport in a homogeneous, semi-infinite tissue under wide-field illumination ([Carp, Prahl & Venugopalan 2004](https://doi.org/10.1117/1.1695412); anisotropy g and refractive index n from *Tissue optics*). Every pixel therefore gets its own pathlength, which follows from its fitted μa and μs′, and a and b are the tissue's actual μs′ (a in cm⁻¹ at λ₀). It is non-linear and fitted pixel by pixel.

* **Reference.** With a reference, the reference is taken to be baseline tissue: the baseline concentrations of tab 4 and the tissue μs′ = a (λ/500)^−b. This holds for every kind of reference, also for an earlier frame (each pixel's reference frame is assumed to be baseline tissue). Concentration changes are limited so that baseline + Δc stays ≥ 0; a chromophore with baseline 0 can therefore only increase. Without a reference, A = −ln R is fitted with the optional offset G, which absorbs the overall calibration scale.
* **Absolute scale.** Diffuse reflectance depends only on the ratio μs′/μa: doubling every absorption and the scattering gives the same spectrum. The model therefore needs one anchor. By default the scattering amplitude a is held at the tissue value (*hold μs′ amplitude a*), so concentrations and pathlengths are as accurate as that assumed μs′; StO₂ and other ratios do not depend on it. Alternatively, untick it and *hold at baseline* a chromophore whose absorption shows in the fit range, typically water with a range up to 970–1000 nm; then a is fitted too. In the visible, water absorbs too little to fix the scale, and the run notes warn when it is poorly determined.
* **Validity.** The model assumes homogeneous tissue thicker than the light penetrates, and no specular reflection (exclude highlights with *Advanced → Pixels to fit*). It is least accurate where absorption is strongest relative to scattering, at the haemoglobin peaks near 540–580 nm.

**Optical pathlength** (Beer–Lambert models; with the δ-P1 reflectance model this box becomes *Tissue optics*):

| Option | Pathlength used | Name in the paper code |
|---|---|---|
| Constant | the value given (1 cm = unitary). In tissue the pathlength varies strongly with wavelength below about 650 nm (gray matter: about 0.1 cm at 550 nm, 1.4 cm at 700 nm); there a constant can mix up the chromophores, and the run notes warn about it | `ones` |
| Gray matter (fixed curve) | simulated (Monte Carlo) gray-matter curve, 450–950 nm, for about 85 % oxygen saturation and g = 0.85; the same whatever the baselines and tissue optics, and 15–17 % longer at 620–650 nm than for the default 70 % saturation | `pathlength_from_wavelength` |
| Table from my own file | your curve: wavelength (nm), pathlength (cm) | – |
| δ-P1 model, tissue baseline (default) | from μa = Σ baseline · spectrum and μs′ = a (λ/500)^−b, with anisotropy g and refractive index n | `gray_matter_delta_p1` |
| Jacques model, tissue baseline | same μa and μs′ as above, Jacques' empirical model (gray matter / tumour / blood vessel / general parameters). Each parameter set was fitted for its own g and n, so those two settings are not used; *blood vessel* is meant for blood-like optics (μs′/μa ≈ 0.3–30) and the run notes warn outside that range | `gray_matter_jacques` |

All options work with any chromophore set, including new chromophores. For the model-based ones every chromophore contributes its baseline to μa; unknown baselines can stay 0. Each of them gives one curve, used for every pixel; for a pathlength per pixel, use the δ-P1 reflectance model. *Plot pathlength* shows the curve that will be used. For the δ-P1 reflectance model it shows the curve of the baseline tissue before a fit, and afterwards the curves of the reference pixel and the inspected pixel.

**Pixels to fit** (under *Advanced*): skip pixels that are too dark (background) or too bright (specular highlights), or fit only inside polygons you draw.

**Advanced** (tick to open): *Pixels to fit*, limits of a and b, the scattering factor and λ₀, the absolute-mode offset (δ-P1 reflectance model without a reference), the solver, and the iteration limit of the δ-P1 reflectance model. *Fast* fits the whole image at once. *Exact* fits pixel by pixel with scipy, exactly like the paper code: slow, meant for checking small regions.

### Tab 4 · Chromophores

Tick the absorbers to fit. The checks on this tab use the fit range and model chosen in tab 3, so set those first. Built in (from the [White Monte Carlo framework](https://github.com/CCaredda/White-Monte-Carlo/tree/main/spectra) and the [UCL BORL spectra](https://github.com/multimodalspectroscopy/UCL-NIR-Spectra), 400–1000 nm; oxCCO, redCCO and cytochrome c (oxCytc, redCytc) from 500 nm; cytochrome b (oxCytb, redCytb) from 402 nm): HbO2, HHb, oxCCO, redCCO, water, fat, and oxidised/reduced cytochromes b and c. The fit range starts where all selected spectra have values, so with oxCCO, redCCO or cytochrome c at 500 nm at the earliest (no measured absolute CCO spectrum below 500 nm is included).

* **Baseline:** the concentration in the reference tissue. The δ-P1 reflectance model uses it as the composition of the reference and the starting point of every pixel, the δ-P1 and Jacques pathlength models to compute the pathlength, and StO₂ is the baseline plus the fitted changes.
    * **HbO2 and HHb are calculated from the reference you chose** (pixel, region, file or frames): its spectrum is fitted on its own with the δ-P1 reflectance model, with the scattering amplitude of *Tissue optics*, the other chromophores at their baselines, and a free brightness. The values appear in the table and in the run notes. If this is not possible, for example because the reference is not tissue or the range hardly determines haemoglobin, the run notes say so and typical gray-matter values are used (76 µM in total at an oxygen saturation of 70 %).
    * **The others** are typical values; a dye you add starts at the value in its file (0 when it is not there yet).
    * To enter values yourself, tick *set baselines by hand* under *Advanced* in tab 3. Settings files from before version 0.5.0 are read that way, so they give the same results as before.
    * With a constant pathlength the fitted changes assume that pathlength (e.g. 1 cm = unitary), and the StO₂ label says so.
* **± resolvable:** the smallest change the fit can resolve (one standard deviation) for noise of 0.001 in ΔA, with the current wavelength range (without the parts left out), model and pathlength (for the Beer–Lambert models, with the pathlength curve of tab 3, since the change a fit resolves scales with 1/pathlength; for the δ-P1 reflectance model, at the baseline tissue; held chromophores show *held*; *–* means the pathlength cannot be computed for the range yet). Green means small compared with the baseline; orange or red means the data will hardly constrain that chromophore.
* The plot shows the selected spectra over the fit range. The coloured dot warns when two spectra are too similar to be separated.

**Adding a new chromophore:** *Add chromophore from file…*, choose a two-column text/CSV file (wavelength in nm, value), give it a name that is not taken yet and say what the values are. Columns may be separated by semicolons, tabs, spaces or commas; with semicolons, tabs or spaces, a comma inside a number is a decimal comma, as in files saved by a German Excel.

| Choice in the dialog | `unit:` in the file | Concentration unit |
|---|---|---|
| Molar extinction coefficient, base 10, cm⁻¹ M⁻¹ (e.g. Prahl tables) | `eps10_per_M_cm` | mM |
| Molar extinction coefficient, base 10, cm⁻¹ mM⁻¹ | `eps10_per_mM_cm` | mM |
| Specific absorption coefficient, natural log, cm⁻¹ mM⁻¹ | `mua_per_mM_cm` | mM |
| Absorption coefficient of the pure substance, cm⁻¹ | `mua_per_cm` | volume fraction |

It is saved in `~/.spectrafit/chromophores` on macOS/Linux, or `%LOCALAPPDATA%\SpectraFit\chromophores` on Windows (under `SPECTRAFIT_HOME` when set), and is available from then on. You can also put files there directly, in this format (a file that cannot be read is skipped, and tab 4 says why):

```text
# name: ICG
# label: Indocyanine green
# unit: eps10_per_M_cm
# baseline: 0
# source: where the spectrum comes from
wavelength_nm,value
600,1234
601,1250
...
```

A results folder contains the spectra of added chromophores that were used, so it can be repeated on another computer. A settings file made with *Save settings…* refers to them by their file path: when you share it, put the chromophore file next to it.

### Tab 5 · Run

Press **Run fit**. Afterwards the main maps are ticked in the list, each with a colour bar on the image; StO₂ and the others can be ticked too. Progress is shown at the bottom, and *Stop* interrupts. **Processor cores** (1 to the number of cores minus one; default all but one, so the computer stays usable) speeds up the non-linear fits (*a and b free*, *δ-P1 reflectance*) and the a₀/b₀ grid search; the results are the same as with one core, apart from rounding in the last digit. The linear models are already fast and always use one core. With *save after each run* ticked, every run creates a new time-stamped folder; *Save results* also makes a new one, inside the folder you choose, so earlier results are never overwritten. *.mat*, *.npz* and *TIFF* hold the same maps: tick those you need. The maps appear as layers; click a name in the list to view it, or tick *side by side* to compare several. Notes and warnings about the run appear below the list.

**Save settings…** (top) writes the current settings to a file; **Load settings…** restores them.

---

## 3. What you get

Each results folder contains:

| File | Content |
|---|---|
| `settings.yaml` | all settings of this run: reload in the program or run from the command line |
| `chromophores/` | the spectra of your own chromophores, when some were used |
| `results.mat` | all maps as MATLAB variables (time series: H×W×T) |
| `results.npz` | the same for Python (`numpy.load`) |
| `tiff/*.tif` | one 32-bit grayscale TIFF per map, for ImageJ/Fiji; time series use separate pages with a time axis |
| `summary.csv` | mean, standard deviation, median, 5th/95th percentile of every map (per frame) |
| `fit_info.json` | wavelengths used, reference, baselines, a₀/b₀, frames, warnings, run time |
| `pathlength_used.csv` | the pathlength curve (for the δ-P1 reflectance model: the mean over the fitted pixels) |

Maps: one per chromophore (Δc, or c without reference); scattering (`a`, `b`, `delta_a`, `delta_b`; in the δ-P1 reflectance model a is μs′ at λ₀ in cm⁻¹; in the two models with an empirical scattering term they are not tissue scattering); `offset` (brightness) if fitted; derived `HbT`, `diffCCO` and `StO2`; `residual_rms` (fit quality); `se_*` (standard error of every fitted quantity, in the saved results only); and `flag` (0 ok, 1 a parameter at its limit, 2 not converged). Held parameters of the δ-P1 reflectance model have no standard error (NaN). In differential mode StO₂ is computed from the baseline plus the fitted changes, and its label says where the baseline comes from; with a constant pathlength the label also gives the pathlength the changes assume (1 cm = unitary). Where baseline plus change is negative for HbO2 or HHb, which only the Beer–Lambert models can produce, StO₂ is NaN and the run notes give the number of pixels. Pixels that were not fitted are NaN.

---

## 4. Command line and batch processing

```bash
spectrafit                          # open the program
spectrafit gui my_settings.yaml     # open with settings loaded
spectrafit run my_settings.yaml     # run without the interface
spectrafit run my_settings.yaml --batch "/data/session3/*.mat"   # same settings on every file
spectrafit new-config               # write a commented settings file to edit
spectrafit chromophores             # list available chromophores
```

With `--batch` every file gets its own folder and, for ENVI data, the white and dark references stored next to it, also when the settings file names those of another recording of the batch (the window writes them there). A reference kept in any other folder is used for all files; a file that cannot be processed is reported at the end and does not stop the others. If the output folder already holds a result, a new time-stamped folder is made next to it; `--overwrite` replaces the old result instead. `--debug` shows the technical details of an error.

Paths in a settings file are relative to the file. Pixel coordinates are [row, column] in the original image (before crop and binning), so a settings file stays valid when binning changes.

---

## 5. Things to know about accuracy

* **Water and fat are barely constrained below ~750 nm.** Their absorption there is tiny, and it can be traded against the scattering slope and the offset. The run notes give their standard errors and warn when these are large, and pixels where one of them reaches zero are flagged. Holding both at their baseline (*Hold at baseline*: `water, fat`) avoids this. Use a range extending into the near infrared (e.g. 500–900 nm) if water and fat matter.
* **Check the standard errors** before interpreting a chromophore map: the run notes list the typical standard error of each chromophore, and a map whose values are not much larger than it is noise. The per-pixel `se_*` maps are in the saved results but not in the map list: they all show the pattern of the fit-residual map, each scaled by its own factor (the error at a pixel is its residual times a factor set by the model), so the residual map shows *where* the fit is less certain and the number shows *how much* for each chromophore.
* **Haemoglobins** are well determined in 530–750 nm, **CCO** less so. Check the standard errors in the run notes before interpreting a CCO map. Against Monte Carlo simulations of homogeneous tissue the δ-P1 model gives haemoglobin changes about 10–15 % too large, and a wrong assumed μs′ scales all concentrations with it.
* **The calculated haemoglobin baseline** needs reflectance calibrated with a white reference at every wavelength (a wrong overall brightness does not matter). In simulated tests with a true saturation of 20–98 % and tissue that differed from the assumptions (scattering, CCO, water and fat), the StO₂ of the reference was typically within 2–3 percentage points, but up to about 16 off in tissue with little blood. The total haemoglobin is as accurate as the assumed μs′. It has not been validated on tissue yet.
* **Binning** reduces noise as well as run time; 4×4 is a good start for 2048×2048 images.
* **The δ-P1 reflectance model fixes ratios, not scale, on its own.** Its concentrations and pathlengths are as accurate as the anchor (the held μs′ amplitude, or held chromophores); StO₂ is not affected. On simulated tissue with 0.5 % noise, whose μs′ differed from the assumed value by 18 % (median), holding a gave haemoglobin errors of the same size (median 15–18 %) and StO₂ within 0.5 percentage points; holding water with a fit range of 530–1000 nm gave 1–3 %.
* **Speed** for 512×512 pixels (2048² binned 4×): linear models take under 1 s. *a and b free* takes about 70 s on one core plus about 60 s for the a₀/b₀ grid search (skip it by entering a₀, b₀); both run on several cores, which on two cores halves the time and on an 8-core laptop should cut it 4–6 times. The δ-P1 reflectance model takes about a third of the time of *a and b free* and needs no grid search. Reading a 2 GB 2048×2048×127 file with binning takes a few seconds and about 0.4 GB of memory.

---

<details><summary><strong>6. For developers: relation to the research code</strong></summary>

The application implements its forward model in `spectrafit.model.Problem.predict()`. The original `src/scattering_model/scatter.py` / `compute_delta_A()` is only an optional validation reference: when that research file is present, a test compares the two implementations (`tests/test_core.py::test_matches_research_code_model`). The application does not import or require it. The δ-P1 and Jacques formulas were converted from the sympy pickles into plain NumPy (`_pathlength_formulas.py`) and checked to give identical values, so sympy and pickle files are no longer needed. The δ-P1 reflectance itself is in `spectrafit.dp1`: Carp et al.'s α + β written over one denominator, which removes the removable singularity of the original form (where μeff equals μt*). The tissue-baseline δ-P1 pathlength now uses it too; a test checks it against the research code's formula (`test_dp1_reflectance_matches_paper_and_research_pathlength`). Differences:

* **Solver.** The free-scattering fit scans b on a grid, refines it per pixel (golden section, then Gauss–Newton), and solves the linear part exactly with bounds for every b. This gives the global optimum in b on the grid instead of scipy's local optimum from (a₀, b₀). On noisy test data its residual is never larger than scipy's. The scipy pixel-by-pixel solver is still available as *Exact*.
* **Linear modes** ("no scattering" and "fixed b") are new. They are solved for the whole image in one step.
* **Per-pixel pathlengths.** The research code's two-pass modes (`pixelwise_delta_p1_from_unitary`, `pixelwise_jacques_from_unitary`) were removed in 0.2.0: their per-pixel μa and μs′ came from a first fit with a 1 cm pathlength and the empirical scattering term, so they had no physical meaning. Settings files that use them stop with a message naming the replacement, the δ-P1 reflectance model (new; not in the research code).
* **Resolution.** *Binning* averages n×n pixels; the paper code's *coarseness* kept every n-th pixel. The grid search's own subsampling is a setting (default 8, as before).
* **Normalisation offset.** The research code adds 0.1 to the reflectance after white/dark calibration. SpectraFit no longer does: the offset distorts the attenuation (it shrinks every change by R/(R + 0.1)) and biases the concentrations. Older settings files that set `data.normalisation_offset` still run, with a warning.
* **Pathlength and scattering term.** The research code computes ΔA = PL · (M Δc + S); SpectraFit multiplies only the absorption by the pathlength, ΔA = PL · M Δc + S. With a unitary pathlength the two are identical (`tests/test_core.py::test_matches_research_code_model`).
* **No absolute Beer–Lambert fits.** Without a reference only the δ-P1 reflectance model is available. The pathlength options give the differential pathlength ∂A/∂μa; using it for the absolute attenuation overestimates concentrations about 2–3 times.
* **Chromophores and baselines** come from files, not code. The gray-matter baseline values are the defaults; with a reference, HbO2 and HHb are calculated from it (new in 0.5.0, not in the research code).
* **HELICOID data** (ENVI files with white/dark references) is read directly, calibrated as (raw − dark)/(white − dark), with non-positive values set to 0.01 (the research code also adds 0.1; see *Normalisation offset*).
* **Not carried over:** HELICOID label maps and the automatic blood-pixel reference (pick the reference pixel on the image instead), wavelength selection, and the deep-learning models. Those remain in `src/`.

Calling SpectraFit from your own Python script: the multi-core fit starts worker processes with the "spawn" method, so put the script's code under `if __name__ == "__main__":`. Without it SpectraFit notices, uses one core and says so in the notes.

Run the tests with `pip install -e ".[gui,test]" pytest-qt` and `python -m pytest` (on a Linux server without a screen: `xvfb-run -a python -m pytest`).

**User guide and screenshot.** Edit only this `README.md`. Then run `python tools/build_guide.py`, which writes `README.html` (the guide in the release zip, which opens with a double-click) and the identical `src/spectrafit/data/README.html` shipped inside installed packages. A test fails if either copy is out of date. `python tools/make_screenshot.py --data FILE --ref ROW COL --credit "…"` remakes `docs/screenshot.png` from a recording; `--credit` is the note shown on the picture. `README.md`, `docs/`, `tools/` and `tests/` are left out of the release zip (`.gitattributes`).

**Windows application.** How the Windows installer and portable ZIP are built and checked is described in the [Windows packaging guide](https://github.com/HyperProbe/SpectraFit/blob/main/spectrafit/packaging/windows/README.md).
</details>
