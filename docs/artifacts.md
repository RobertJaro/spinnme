# Instrument corrections

Corrections are off in the bundled templates. Enable them in a new run and compare the resulting Stokes residuals and field maps with an uncorrected run.

## Correct intensity leakage into polarization

Set `artifact_correction: true` in the relevant `instrument` entry of your YAML, then run that config:

```bash
spinnme run --config phi-corrected.yaml --run_path ./runs/phi-corrected
```

The model learns spatial coefficients for intensity leaking into Q/U/V, multiplied by a learned gate. It leaves I unchanged and starts with zero leakage. This corrects a fitted leakage pattern; it does not replace flat-field, fringe or cavity calibration. A lower residual after adding fitted corrections does not independently establish an instrumental origin; compare with calibration evidence and a controlled run without corrections.

Export the fitted coefficients and gate:

```bash
spinnme export ./runs/phi-corrected/inversion.pme \
  --all-observations --parameters Artifact --format fits \
  --output ./products/phi-artifacts
```

`Artifact` writes `artifact_alpha_Q`, `artifact_alpha_U`, `artifact_alpha_V` and `artifact_gate`. Interpret each coefficient together with the gate: their product sets the leakage amplitude. The gate is separate from a magnetic filling factor.

For stable detector-coordinate corrections across cutouts, generic inputs can provide `detector_shape`, `detector_origin` and `detector_step`; HMI/PHI readers retain detector mappings. Without that mapping, the fitted pattern follows normalized image coordinates.

## Other optional corrections

| Instrument setting | Effect | Diagnostic export |
| --- | --- | --- |
| `limb_correction: true` | Fits viewing-angle-dependent source scaling, Doppler correction and magnetic filling | `limb_filling_factor` |
| `velocity_correction: true` | Fits an instrument-specific time-dependent Doppler offset | `forward_vdop` |

Default presets use one magnetic component. Enabling limb correction adds a magnetic/field-free mixture using the same atmosphere; its filling factor differs from the artifact leakage gate. A learned velocity offset can trade against the fitted solar Doppler zero-point. Keep correction settings fixed when comparing training options. Select intrinsic parameters individually, such as `Vdop`, `vmac` or `b0`. Use explicit corrected keys such as `forward_vdop` or `forward_b0` for values after configured instrument corrections. Use `IQUV` to export the synthesized spectra through the same correction path.

## Spatial point-spread function

By default each observed pixel is fitted by the model profile at its centre. Setting `psf` on a dataset instead evaluates the model at every kernel offset around the pixel, synthesizes each profile and sums them with the kernel weights before the loss. The fitted atmosphere then describes the scene before instrumental smearing, as in the PINN ME PSF mode.

```yaml
data:
  train_configs:
  - type: hinode
    instrument_id: HINODE_6302
    psf:
      file: /data/hinode_psf_0.16.fits   # .fits, .npy or .npz with a PSF array
      crop: [18, -18, 18, -18]           # optional [y0, y1, x0, x1] slice of the stored kernel
```

Two instrument kernels ship with the package and need no file:

| `psf` | Kernel | Stored size | Sampling |
| --- | --- | --- | --- |
| `{instrument: hinode, size: 11}` | Hinode SOT/SP diffraction PSF including defocus (Danilovic et al. 2008; van Noort 2012), from [pcaDeconvolution](https://github.com/aasensio/pcaDeconvolution) | 61 × 61 | 0.16″ (normal-map pixels) |
| `{instrument: hmi, size: 7}` | SDO/HMI Airy ⊗ Lorentzian PSF of the JSOC `_dcon` products (Norton et al. 2025, [arXiv:2511.13348](https://arxiv.org/abs/2511.13348)), computed by `spinnme.instruments.hmi.psf.hmi_psf` | 65 × 65 | 0.5″ (native 4096 × 4096 pixels) |

`size` centre-crops the stored kernel to an odd width and defaults to the full kernel, which is rarely affordable: a width of 5, 11 or 25 pixels keeps 71 %, 88 % or 97 % of the Hinode kernel and 79 %, 91 % or 96 % of the HMI kernel. The cropped kernel is renormalized. Both kernels describe native pixels, so they do not match Hinode fast maps or an HMI dataset resampled with `resolution`.

Use `psf: {fwhm: 2.0, size: 5}` for a Gaussian instead; `fwhm` is in pixels and `size` is the odd kernel width (default: about ±2σ). Kernels are `[y, x]` arrays sampled on this dataset's own pixel grid, including any `resolution` resampling or raster step, must have odd side lengths and are normalized to unit sum. Zero-weight entries cost nothing.

Add `jitter: true` to any of these mappings, for example `psf: {instrument: hmi, size: 7, jitter: true}`, to super-sample the kernel during training. Every sub-sample then moves by an independent random shift of up to half a pixel on each read and takes the bilinearly interpolated kernel value at its new position, so the fit approaches the continuous convolution instead of a sum over pixel centres. The cost per step is unchanged. Validation and export ignore `jitter` and keep the pixel-centre kernel.

- Set the same `psf` on the matching `valid_config` entry; validation profiles and losses are then convolved, while validation parameter maps show the pixel-centre atmosphere.
- Every pixel costs one network and synthesis evaluation per nonzero kernel entry. Divide `data.batch_size` by roughly that number (25 for a 5 × 5 kernel) to keep memory and step time comparable.
- Sub-samples that fall off the visible disk or below `mu_limit` are dropped and the remaining weights renormalized. Sub-samples outside the image use the continuous model there, constrained only by the pixels whose kernel reaches them.
- All sub-samples use the pixel's own acquisition time, observer and spectral response. For Hinode slit scans the positions across the scan are interpolated between neighbouring slits.
- The kernel is stored with the run. `spinnme export` and `evaluate()` apply it to `IQUV` on the saved observing grid; parameter maps are never convolved. Resampled grids (`shape`) and coordinate samples return unconvolved profiles.
