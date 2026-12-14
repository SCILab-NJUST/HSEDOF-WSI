# HSEDOF-WSI MATLAB Reconstruction

MATLAB reconstruction code for high-speed extended depth-of-field whole-slide
imaging (HSEDOF-WSI). Two methods are provided:

- **RLD:** Richardson-Lucy deconvolution with total variation (TV) regularization.
- **WB-ARL:** TV-regularized Richardson-Lucy deconvolution with a
  Wiener-Butterworth accelerated back-projector.

The code reconstructs one RGB image per run and supports CPU execution,
GPU acceleration, and batched RGB processing on the GPU.

## Requirements

- MATLAB with Image Processing Toolbox.
- For GPU acceleration: Parallel Computing Toolbox and a compatible NVIDIA GPU.

If GPU initialization fails, the code automatically falls back to the CPU.

## Repository Structure

```text
Main.m                 # Reconstruction entry point and user configuration.
Data/                  # RAW_IFS.tif, RAW_LBC.tif and the two SI spectral tables.
Functions/             # PSF calculation, deconvolution, and post-processing.
PSFR.mat               # Precomputed red-channel PSF (variable: PSFR).
PSFG.mat               # Precomputed green-channel PSF (variable: PSFG).
PSFB.mat               # Precomputed blue-channel PSF (variable: PSFB).
Result/                # Reconstructed images and run metadata.
LICENSE                # MIT License.
```

## Quick Start

Set MATLAB's Current Folder to the repository root and run `Main.m`. The
defaults use the spectral curves from the Supplementary Information
and the matching precomputed PSFs. To change the settings, edit the
configuration block in `Main.m`.

```matlab
methodName = "WB-ARL";     % "RLD" or "WB-ARL".
rawFile = "RAW_IFS.tif";   % Example image in Data/; match filename capitalization.
requestGPU = true;         % false: use CPU.
batchRGBOnGPU = true;      % false: process channels sequentially on the GPU.
gpuPrecision = 'single';   % GPU array precision: 'single' or 'double'.
forceRecomputePSF = false; % Use the included PSFs.
ledPowerRGB = [1 1 1];     % Relative integrated LED powers in R, G, B order.
spectrumFile = "";         % Empty selects the two SI tables in Data/.
cropBorder = 50;           % Pixels removed from each image border.
thresholdRate = 0.99;      % Bright-intensity clipping ratio.
```

```matlab
run("Main.m")
```

For custom data, place a three-channel RGB image in `Data/` and update
`rawFile`, or specify its absolute path. If GPU memory is insufficient, try
`batchRGBOnGPU = false` or `requestGPU = false`.

## Reconstruction Workflow

1. Load the raw RGB image and prepare the channels for CPU or GPU processing.
2. Load the precomputed PSFs, or calculate them from the optical model.
3. Apply RLD or WB-ARL independently to the RGB channels.
4. Normalize the reconstruction, transfer color from the raw image, clip bright
   intensities, crop the borders, and save the result.

## Wavelength-integrated RGB PSFs

### Spectral inputs

With `spectrumFile = ""`, `Functions/readSISpectra.m` reads both source
tables directly. The original columns are retained in `Data/`.

| Source table | Data used for reconstruction |
| --- | --- |
| `RGB_reference_points.csv` | The `DisplayWavelength_nm` and `DisplayIntensity_norm` for each LED. |
| `Emerald67M_QE_digitised.csv` | The four quantum-efficiency (QE) columns are read by name in B, G1, G2, R order. |


### Calculation

1. Linearly interpolate the LED and QE curves onto a 400–700 nm grid at
   1 nm intervals. Set each LED to zero outside its sampled range and
   clip negative LED baseline values to zero. Scale each LED to the
   corresponding integral in `ledPowerRGB`.
2. `spectralWeights.m` converts QE to responsivity proportional to
   wavelength times QE. It computes the 4-by-3 mixing matrix from the
   LED–responsivity overlaps and applies its pseudoinverse to obtain
   the signed effective channel responses $D_c(\lambda)$. The matrix columns
   follow the code's RGB order.
3. `integratePSFs.m` uses trapezoidal integration to sum the monochromatic
   annular transfer functions with their signed channel weights before
   the inverse FFT. The original non-negative axial summation and
   203-by-203 crop are retained. Each final kernel has unit sum.

### Using an independent calibration

Set `spectrumFile` in `Main.m` to your own CSV path, for example `"Data/PSF_spectra.csv"`. 
Include a header, strictly increasing wavelengths in nm and one of the following column orders.

| Columns | Contents |
| --- | --- |
| `lambda_nm,E_R,E_G,E_B,QE_B_pct,QE_G1_pct,QE_G2_pct,QE_R_pct` | LED spectral power densities and four Bayer quantum efficiencies in percent. Retain the relative LED powers. |
| `lambda_nm,D_R,D_G,D_B` | Calibrated, signed effective spectral responses. Supply the densities without quadrature weights. |

The four-column format bypasses spectral unmixing. Running `Main.m` rebuilds
all three PSFs if the numerical spectrum, optical parameters or image
dimensions change. To force a rebuild, set `forceRecomputePSF = true`.

## Default Method Parameters

Parameters are defined in `Functions/defaultMethodParameters.m`.

| Method | Iterations | TV weight |
| --- | ---: | ---: |
| RLD | 100 | `1e-4` |
| WB-ARL | 10 | `1e-5` |

WB-ARL uses `alpha = 0.1`, `beta = 0.1`, and Butterworth order `n = 20`.
Both methods use a non-negativity lower bound of zero.

## Outputs

Results are saved in `Result/`:

- `Result_RLD.tif` or `Result_WBARL.tif`: post-processed RGB reconstruction.
- `RunInfo_RLD.mat` or `RunInfo_WBARL.mat`: method, reconstruction time,
  execution settings, crop indices, and method parameters.

The script also displays the cropped raw image and reconstruction side by side.
Reported time covers reconstruction, excluding input/PSF loading or PSF
recomputation, post-processing, and file saving. Repeating a method overwrites
its previous outputs.

## Citation

If you use this code in academic work, please cite the corresponding paper:

> High-speed extended depth-of-field whole-slide imaging (HSEDOF-WSI):
> bridging resolution, depth, and throughput for advanced digital pathology.

## License

This project is released under the [MIT License](LICENSE).

## Contact

- Runnan Zhang: runnanzhang@njust.edu.com
- Chao Zuo: zuochao@njust.edu.com
