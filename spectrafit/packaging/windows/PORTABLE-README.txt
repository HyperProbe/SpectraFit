SpectraFit for Windows

SpectraFit turns hyperspectral images into maps of haemoglobin,
cytochrome-c-oxidase (CCO), water and fat. No coding or separate Python
installation is needed.

OPEN THE APP

If you used the installer, open SpectraFit from the Windows Start menu.

If you downloaded the ZIP, right-click it and choose Extract All. Use a
folder with a short name, then open that folder and double-click
SpectraFit.exe. Keep all the extracted files and folders together.

BEFORE YOU START

Have your measurement file and acquisition wavelengths ready. The app reads
MATLAB (.mat) and ENVI images. Keep ENVI images and their .hdr files together.
Raw camera counts also need white and dark reference measurements.
Already-calibrated reflectance does not need calibration again.

If your lab supplied a settings file, click Load settings to use it.

FOLLOW THE FIVE TABS

1. Data
   Choose the image. Check the wavelengths and select Reflectance or Raw
   counts. Select calibration references if needed, then click Load data.
   Binning makes the analysis faster but reduces spatial detail.

2. Reference
   Choose a pixel, a region, a saved reference spectrum or an earlier frame,
   as specified in your experimental protocol. Use Plot reference spectrum
   to check it. The resulting maps show changes relative to this reference.

3. Model
   Choose the wavelength range, model and pathlength used by your lab.
   Ask a colleague if you are unsure which settings match your experiment.

4. Chromophores
   Tick the molecules you want to fit and read any warnings. Not every
   wavelength range can separate all molecules reliably; water and fat
   are difficult to estimate from visible wavelengths alone.

5. Run
   Choose a results folder and output formats. TIFF is convenient for
   ImageJ/Fiji; .mat is for MATLAB. Tick save after each run, or click
   Save results after the calculation. Click Run fit and wait for it to
   finish. Use Stop to interrupt a calculation.

CHECK AND KEEP YOUR RESULTS

Click a map name to display it. Click a pixel to inspect its measured and
fitted spectra. Read the analysis notes before interpreting the maps.

Click Save settings to record your choices. Keep the whole results folder.
For each new sample, check the data file and choose its reference.

HELP

Click User guide in the app for detailed instructions; it works offline.
If there is an error, save the message and any log file it mentions, then
share them with your lab contact or report the problem at:
https://github.com/HyperProbe/SpectraFit/issues

Close SpectraFit before updating or uninstalling it. Uninstalling keeps
your saved results, settings and added chromophores.
