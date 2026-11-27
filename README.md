# mutools-dti

Processing pipeline for muscle diffusion MRI acquired with stimulated echoes (STE) and Dixon olefinic fat
suppression (DOFS): DICOM parsing, LPCA denoising, rigid in-plane registration, water/fat separation, diffusion
tensor fit, ROI templates and random permeable barrier model (RPBM) fits. It reads Siemens AIM STE DICOM data
(several mixing times, 6 echo-shifted readouts) and Bruker ParaVision single-readout data.

Methods, references and differences with version 1: [docs/pipeline.md](docs/pipeline.md).

## Install

Python ≥ 3.12, with `tomio`, `dicomstack` and `machines` installed:

```bash
pip install -e .            # add [test] for the unit tests (pytest)
```

## Usage

Each stage is a program of the `mutools-dti` command; programs read and write named targets in a work folder
(`-d path=WORK`), per subject identifier:

```bash
mutools-dti -d path=work dti-parse subject01 --path /data/subject01/dicom   # DICOM -> dti_parsed
mutools-dti -d path=work dti-denoise subject01                              # -> dti_denoised
mutools-dti -d path=work dti-register subject01                             # -> dti_registered
mutools-dti -d path=work dti-regmaskSNR subject01                           # -> dti_snr_masked
mutools-dti -d path=work dti-dofs subject01                                 # -> dti_dofs (water/fat)
mutools-dti -d path=work dti-tensor subject01                               # -> dti_fit (FA, MD, ...)
mutools-dti -d path=work dti-roi subject01 --no-labels                      # -> roi_dti (ROI template)
mutools-dti -d path=work dti-rpbm subject01                                 # -> dti_rpbm
```

`mutools-dti --help` lists the programs, `mutools-dti <program> --help` their options (e.g. `dti-parse
--series/--match` to select DICOM series, `--input` to choose another upstream target).

## License

See [LICENSE](LICENSE).
