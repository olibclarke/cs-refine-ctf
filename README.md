# cs-refine-ctf

[cs_refine_ctf.py](cs_refine_ctf.py) refines CTFs against CryoSPARC half-maps. Defaults are **per-particle defocus** (±400 Å), **per-micrograph astigmatism**, no spatial smoothing and no magnification refinement.

## Run

Use Python 3.10+ on Linux or macOS with access to the project files. Install [PyTorch](https://pytorch.org/get-started/locally/), NumPy, SciPy, mrcfile, Matplotlib ≥3.6 and cryosparc-tools matching your server.

```bash
python3 -m cryosparc.tools login  # or use ~/instance_info.json
python3 cs_refine_ctf.py         # guided setup, b to go back
python3 cs_refine_ctf.py --help  # all options
```

Choose aligned particles and matching half-maps (`--volume J123` for a separate reference). Use a registered Linux worker for automatic GPU selection or `--interactive --device cpu` for CPU.

You can close the terminal once the External job is running. It publishes `particles` for reconstruction or refinement, saves `ctf_micrographs.csv` and logs correction plots, micrograph overlays and fit reliability.

## CTF options

Set `--defocus` and `--astigmatism` independently to `particle`, `micrograph` or `fixed`. A micrograph fit adds a shared correction, preserving existing particle differences.

To refine defocus alone and publish only a 20-micrograph subset, substitute your own IDs below.

```bash
python3 cs_refine_ctf.py P1 W2 --particles J100 --astigmatism fixed --max-micrographs 20
```

| Option | Use |
| --- | --- |
| `--defocus-range-A 200` | Search ±200 Å around each input. Add `--defocus-max-range-A 800` for adaptive search up to ±800 Å. |
| `--astigmatism particle` | Restrain particle corrections toward the micrograph fit (75 Å). Use `--astigmatism-prior-A auto` to tune the width. |
| `--mask-slot mask_fsc` | Select the FSC mask. Scripted runs use `mask_refine` if available, otherwise no mask. |
| `--ewald-sign +1` or `-1` | Enable Ewald curvature. Match the reconstruction sign. |
| `--retry-compact-outliers` | Retry poor fits after temporarily replacing compact contaminants such as gold with noise. |
| `--fourier-outlier-power 25` | Reject diffraction spots above 25× local power. For rings, use `--exclude-band-A` with two spacings in Å. |
| `--dry-run --report fit.csv` | Calculate a report without creating a job. |

### Per-particle defocus restraints

- `--spatial-prior xy` favors similar heights for neighbors on smooth supports such as graphene.
- `--spatial-prior filament` fits a smooth height profile along each filament. Outliers can start outside the initial range. `auto` adds XY smoothing for other particles.
- `--subparticle-prior-A auto` tunes how tightly symmetry copies share a correction while allowing different starting defoci. Set a width in Å or use `off`.

## Magnification

`--global-anisomag` applies one fitted anisotropic magnification matrix to all exposure groups. For magnification alone, add `--defocus fixed --astigmatism fixed`.

**Experimental isotropic magnification** writes new stacks at the original box and pixel size, with updated shifts and defoci. Allow extra disk space.

| `--isotropic-mag` | Relative scale model |
| --- | --- |
| `micrograph` | One scale per micrograph |
| `defocus` | Linear trend with micrograph mean defocus |
| `detector` | One quadratic XY field across the dataset, optionally with defocus and group offsets |
| `position` | Quadratic XY field centered separately on each micrograph |
| `combined` | The `position` model plus a fitted offset per micrograph |
| `particle` | One scale per particle |

For `detector`, add `--detector-defocus` for a linear trend with micrograph mean defocus. Group offsets default to off.

- `--acquisition-groups leginon` reads grid squares from filenames. `epu` needs an explicit `GridSquare_<id>` in the path. Use `--acquisition-movies J1` to check original movie paths.
- For SerialEM or flattened paths, use `--acquisition-csv groups.csv` with `micrograph_uid,group` columns. Use `--acquisition-groups exposure` if CryoSPARC CTF exposure groups already match the intended groups.

Search defaults are ±1% in 0.2% steps for `detector`, `combined` and `particle`, otherwise ±0.5% in 0.1% steps. `--isotropic-limit keep-input` keeps the input scale when a particle or pooled micrograph peak reaches the limit. For shared models it checks the predicted scale. The default applies the bounded estimate. Particle scale can absorb real conformational changes.

Stacks default to float16 and matched noise padding. Override with `--isotropic-stack-precision float32` or `--isotropic-padding zero`.

## References

[CryoSPARC](https://doi.org/10.1038/nmeth.4169) · [RELION 3](https://doi.org/10.7554/eLife.42166) · [RELION 3.1](https://doi.org/10.1107/S2052252520000081) · [Frealign](https://doi.org/10.1016/bs.mie.2016.04.013) · [cisTEM](https://doi.org/10.7554/eLife.35383) · [JSPR](https://doi.org/10.1016/j.pbiomolbio.2020.05.006) · [Liu et al. on isotropic magnification](https://doi.org/10.1016/j.str.2015.12.006).
