# SpectraFit for Windows

SpectraFit turns hyperspectral images into maps of haemoglobin, cytochrome-c-oxidase (CCO), water and fat. Load your measurements, choose an analysis, inspect the maps and save your results using the graphical interface.

**You do not need to install Python or write any code.**

## 1. Install and open SpectraFit

You need Windows 10 or 11, 64-bit.

1. Get the Windows installer from your lab or the [SpectraFit downloads page](https://github.com/HyperProbe/SpectraFit/releases). Choose the file whose name ends in **windows-x64-setup.exe**.
2. Double-click the downloaded file and follow the instructions. You do not need administrator rights.
3. Open **SpectraFit** from the Windows Start menu.

Windows may show **Windows protected your PC** because the installer is not digitally signed. If you obtained it from your lab or the SpectraFit repository, select **More info**, then **Run anyway**.

**Using the ZIP instead:** right-click the Windows ZIP file, choose **Extract All**, and extract it into a folder with a short name, such as a SpectraFit folder in Downloads. Open the extracted folder and double-click **SpectraFit.exe**. Keep all the extracted files and folders together.

## 2. Have your measurement files ready

You will need:

- Your hyperspectral image: a MATLAB **.mat** file or an **ENVI** image with its matching **.hdr** file.
- The acquisition wavelengths, unless they are already stored in the image file.
- White and dark reference measurements if your data are raw camera counts. These are not needed if your data are already calibrated reflectance.
- A settings file from your lab, if one is available. Click **Load settings…** to use it.

## 3. Work through the five tabs

### 1 · Data: load your image

Choose your measurement file. For ENVI data, select the image, its header or the sample folder.

Check the wavelengths and whether the values are **Reflectance** or **Raw counts**. For raw counts, select the white and dark references. Do not calibrate already-calibrated reflectance a second time.

**Binning** averages neighbouring pixels. A larger value makes the analysis faster and reduces noise, but gives a less detailed image.

Click **Load data**. A colour preview of your sample will appear.

### 2 · Reference: choose what to compare with

Most analyses measure changes relative to a reference. Use the reference specified in your experimental protocol:

- A pixel selected on the image.
- The average of a region you draw.
- A reference spectrum saved in a file.
- An earlier frame for a time-series measurement.

Click **Plot reference spectrum** to check your selection. With a reference, positive and negative concentration maps show increases and decreases relative to it.

### 3 · Model: choose the analysis settings

Set the wavelength range and model required by your experiment. If your lab has supplied a settings file, use those settings as your starting point.

The **pathlength** setting describes how far light travels through the tissue. Keep it consistent when comparing measurements. The *δ-P1 reflectance* model works it out for each pixel instead; see the user guide (section 2, Tab 3) for what it assumes. Ask your supervisor or a colleague if you are unsure which model or pathlength to use.

### 4 · Chromophores: choose the molecules

Tick the molecules you want to fit. The initial selection is oxyhaemoglobin, deoxyhaemoglobin, oxidised and reduced CCO, water and fat.

Read the messages on this tab: not every wavelength range can separate every molecule reliably. Water and fat are difficult to estimate from visible wavelengths alone.

### 5 · Run: calculate and save the maps

1. Choose a folder under **Save results to**. Use a separate folder for each sample or analysis.
2. Select the output formats. **TIFF** is convenient for ImageJ/Fiji; **.mat** is for MATLAB.
3. Tick **save after each run** to save automatically, or click **Save results** after the calculation.
4. Click **Run fit** and wait for the progress bar to finish. Use **Stop** if you need to interrupt it.

Click a map name to display it. Click a pixel in the image to compare its measured spectrum with the fitted curve in the **Fit inspector**. Read the notes below the run controls before interpreting the maps.

## 4. Keep a record of your analysis

Click **Save settings…** to keep the choices used for your analysis. You can reload this file for another measurement. Check the data file and choose the reference for each new sample.

Depending on the formats selected, the results folder contains image maps, MATLAB or Python data, a summary table, and a record of the analysis settings. Keep the whole results folder together.

## Help, updates and removal

- **More detail:** click **User guide** in the app. It opens without an internet connection.
- **No preview or unexpected spectra:** check the file, wavelengths and calibration in the Data tab.
- **Analysis is slow:** try a smaller region or more binning for an initial check.
- **The app does not open or reports an error:** save the error message. If a log file is mentioned, share it with your lab contact or attach it to a [problem report](https://github.com/HyperProbe/SpectraFit/issues).
- **Update:** close SpectraFit, then run the new installer.
- **Remove:** open Windows **Settings → Apps**, find **SpectraFit**, and choose **Uninstall**. Your saved results, settings and added chromophores are kept.
