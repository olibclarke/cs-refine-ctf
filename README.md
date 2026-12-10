# cs-refine-ctf
Fit defocus and astigmatism per particle or per micrograph against matching half-maps. Options include filament (spatial prior for per-segment defocus) and symmetry-copy restraints, Ewald-sphere curvature, and dataset-wide anisotropic magnification.

### Run

Use Python 3.10+ on Linux or macOS with project file access. Install PyTorch, NumPy, SciPy, mrcfile, Matplotlib ≥3.6, and cryosparc-tools matching your server. CUDA requires a registered Linux worker and a compatible PyTorch build (tested on an RTX 6000 Ada with CryoSPARC 5.13). For CPU, use `--interactive --device cpu`. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
python3 -m cryosparc.tools login   # or use ~/instance_info.json
python3 cs_refine_ctf.py             # guided setup
python3 cs_refine_ctf.py --help      # scripted options
```

Choose aligned particles, half-maps, and a reference mask (default `mask_refine` when available). Once the running job ID appears, you can close the terminal. The External job publishes refined `particles`, `ctf_micrographs.csv`, and diagnostic plots.

### References

The script runs in [CryoSPARC](https://doi.org/10.1038/nmeth.4169). Earlier reference-based CTF and optics methods used for guidance include [RELION 3](https://doi.org/10.7554/eLife.42166), [RELION 3.1](https://doi.org/10.1107/S2052252520000081), [Frealign](https://doi.org/10.1016/bs.mie.2016.04.013), [cisTEM](https://doi.org/10.7554/eLife.35383), and [JSPR](https://doi.org/10.1016/j.pbiomolbio.2020.05.006).
