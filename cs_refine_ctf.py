#!/usr/bin/env python3
"""Refine CryoSPARC particle CTF metadata against aligned half-maps."""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy
import csv
from dataclasses import dataclass, replace
from functools import wraps
from importlib import import_module
import json
import math
import operator
from pathlib import Path
import sys
import tempfile
import time
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor


def _no_grad(function):
    """Keep autograd off during CTF fitting and allow CLI setup before PyTorch loads."""

    @wraps(function)
    def evaluate(*args, **kwargs):
        import torch
        with torch.no_grad():
            return function(*args, **kwargs)

    return evaluate


# CLI and CryoSPARC workflow

CTF_FIELDS = ("ctf/df1_A", "ctf/df2_A", "ctf/df_angle_rad")
REQUIRED_PARTICLE_FIELDS = (
    "uid", "blob/path", "blob/idx", "blob/shape", "blob/psize_A", "blob/sign",
    "alignments3D/pose", "alignments3D/shift", "alignments3D/psize_A", "alignments3D/split",
    "location/micrograph_uid", "ctf/accel_kv", "ctf/cs_mm", "ctf/amp_contrast", *CTF_FIELDS,
)
XY_FIELDS = (
    "location/center_x_frac", "location/center_y_frac",
    "location/micrograph_shape", "location/micrograph_psize_A",
)
TRACK_FIELD = "filament/position_A"
FILAMENT_FIELD = "filament/filament_uid"
REPORT_NAME = "ctf_micrographs.csv"


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def astigmatism_prior(value):
    return "auto" if value.lower() == "auto" else nonnegative(value)


def sibling_prior(value):
    return 0.0 if value.lower() == "off" else astigmatism_prior(value)


def uid(value, prefix):
    value = value.strip().upper().removeprefix(prefix)
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"Expected a CryoSPARC {prefix} UID, found {value!r}")
    return f"{prefix}{int(value)}"


DEFAULT_ISOTROPIC_PRECISION = "float16"
DEFAULT_ISOTROPIC_PADDING = "matched"


def _isotropic_search_defaults(args):
    """Apply model-specific defaults after either the CLI or the chooser selects the model."""
    width, step = (1., .2) if args.isotropic_mag in ("particle", "combined", "detector") else (.5, .1)
    if "isotropic_max_percent" not in args.supplied:
        args.isotropic_max_percent = width
    if "isotropic_step_percent" not in args.supplied:
        args.isotropic_step_percent = step


def build_parser():
    parser = argparse.ArgumentParser(
        description="Refine CryoSPARC particle CTFs against aligned half-maps. "
                    "Choose the mean-defocus search half-width with --defocus-range-A (default ±400 Å). "
                    "To permit evidence-based expansion, also set --defocus-max-range-A.",
        epilog="Run with no arguments or use --interactive for guided setup. "
                                   "Provide project, workspace and particles for a scripted run.",
    )
    parser.add_argument("-i", "--interactive", action="store_true", help="Choose inputs and fit settings in guided setup")
    parser.add_argument("project_uid", metavar="PROJECT", nargs="?", help="Project UID, for example P18")
    parser.add_argument("workspace_uid", metavar="WORKSPACE", nargs="?", help="Workspace UID, for example W7")
    parser.add_argument("--project", help="CryoSPARC project UID")
    parser.add_argument("--workspace", help="Workspace for the External job")
    parser.add_argument("--particles", metavar="JUID[:GROUP]",
                        help="Source of particle images, alignments, CTF and micrograph IDs")
    parser.add_argument("--volume", metavar="JUID[:GROUP]", help="Source of half-maps, defaults to the particle job")
    masking = parser.add_mutually_exclusive_group()
    masking.add_argument("--mask-slot", metavar="SLOT",
                         help="Reference mask slot in the selected volume, e.g. mask_refine or mask_fsc. "
                              "Scripted runs use mask_refine when present by default.")
    masking.add_argument("--no-mask", action="store_true", help="Use unmasked reference half-maps")
    parser.add_argument("--ewald-sign", type=int, choices=(-1, 0, 1), default=0,
                        help="Ewald curvature sign for reference prediction in CryoSPARC convention (0 = flat slice)")
    parser.add_argument("--instance-info", type=Path, metavar="FILE",
                        help="CryoSPARC connection JSON. Default: ~/instance_info.json if present, "
                             "otherwise the cryosparc-tools login or environment.")
    parser.add_argument("--project-dir", type=Path, help="Accessible directory containing the project files")
    parser.add_argument("--device", default="cuda", help="cuda selects an idle local CryoSPARC GPU (default), cuda:N requests CryoSPARC GPU ID N, or use cpu")
    parser.add_argument("--fallback-gpu", type=nonnegative_int, metavar="CS_ID",
                        help="Allow this registered CryoSPARC GPU if the allocation list is unreachable. "
                             "Local compute processes are still checked. Default: wait for CryoSPARC.")
    scopes = ("fixed", "micrograph", "particle")
    parser.add_argument("--defocus", choices=scopes, default="particle", help="Fit scope for mean defocus")
    parser.add_argument("--astigmatism", choices=scopes, default="micrograph", help="Fit scope for both astigmatism components")
    optics = parser.add_mutually_exclusive_group()
    optics.add_argument("--global-anisomag", action="store_true", default=False,
                        help="Fit one absolute anisotropic magnification tensor and apply it to all particle exposure groups")
    optics.add_argument("--no-global-anisomag", dest="global_anisomag", action="store_false",
                        help="Keep the incoming magnification matrices during guided setup")
    parser.add_argument("--anisomag-micrographs", type=nonnegative_int, default=96, metavar="N",
                        help="Micrographs sampled for the shared magnification fit and validation (default 96, 0 uses all)")
    parser.add_argument("--anisomag-max-percent", type=positive, default=3., metavar="PERCENT",
                        help="Maximum principal log stretch in percent relative to isotropy (default 3)")
    scale = parser.add_argument_group(
        "Experimental isotropic magnification",
        "Off by default. Publishing writes resampled stacks at the original pixel size and box size. "
        "For magnification alone, add --defocus fixed --astigmatism fixed.",
    )
    scale.add_argument("--isotropic-mag", choices=("off", "defocus", "position", "micrograph", "particle", "combined", "detector"),
                       default="off", help="Use detector for one shared quadratic XY field, combined for a field "
                                           "plus free micrograph offsets, or particle for individual scales. "
                                           "Particle scales can absorb real structural differences.")
    scale.add_argument("--detector-defocus", action="store_true",
                       help="Add a linear dependence on incoming micrograph mean defocus to the detector model")
    scale.add_argument("--acquisition-groups", choices=("none", "leginon", "epu", "exposure", "csv"), default="none",
                       help="Detector model offsets by Leginon or EPU grid square, CryoSPARC CTF exposure group, "
                            "or explicit CSV. Default none. No acquisition time is inferred.")
    scale.add_argument("--acquisition-csv", type=Path, metavar="FILE",
                       help="CSV with micrograph_uid,group columns. Implies --acquisition-groups csv.")
    scale.add_argument("--acquisition-movies", metavar="JUID[:GROUP]",
                       help="Read Leginon or EPU movie paths from this exposure output by UID. "
                            "Otherwise use particle micrograph paths.")
    scale.add_argument("--isotropic-limit", choices=("apply", "keep-input"), default="apply",
                       help="At the search limit, apply the bounded estimate (default) or keep unit scale. "
                            "Checks raw peaks for particle/micrograph fits and final scale in all modes.")
    scale.add_argument("--isotropic-max-percent", type=positive,
                       help="Search half-width in log percent (default 1 for particle, combined or detector, 0.5 otherwise)")
    scale.add_argument("--isotropic-step-percent", type=positive,
                       help="Maximum spacing in log percent (default 0.2 for particle, combined or detector, 0.1 otherwise)")
    scale.add_argument("--isotropic-prior-percent", type=astigmatism_prior, default="auto", metavar="PERCENT|auto",
                       help="Particle or micrograph restraint width in log percent (default auto, 0 disables). "
                            "In combined mode this applies to the micrograph offsets only")
    scale.add_argument("--isotropic-stack-precision", choices=("float16", "float32"),
                       default=DEFAULT_ISOTROPIC_PRECISION,
                       help="Corrected stack storage precision (default %(default)s)")
    scale.add_argument("--isotropic-padding", choices=("matched", "zero"), default=DEFAULT_ISOTROPIC_PADDING,
                       help="Outside the source box use noise matched to each particle's background "
                            "(default) or zero. Only affects the exported stacks.")
    parser.add_argument("--defocus-range-A", type=positive, default=400.0, metavar="HALF_WIDTH",
                        help="Search ±HALF_WIDTH Å about each incoming mean defocus (default ±400). "
                             "Adaptive search or robust filament starts can extend this window.")
    parser.add_argument("--defocus-max-range-A", "--adaptive-defocus-max-A", type=positive, metavar="CAP",
                        help="Enable adaptive search out to ±CAP Å where separate training shells support it. "
                             "This also caps robust filament starts.")
    parser.add_argument("--defocus-step-A", type=positive, default=50.0, metavar="STEP",
                        help="Coarse mean-defocus step in Å (default 50, limited to the starting half-width)")
    parser.add_argument("--astigmatism-range-A", type=positive, default=250.0, help="Maximum component change (Å)")
    parser.add_argument("--astigmatism-prior-A", type=astigmatism_prior, default=75.0, metavar="Å|auto",
                        help="Particle astigmatism prior width, 0 for unrestrained, or auto to select "
                             "from training-shell cross-validation on up to 48 micrographs (default 75 Å)")
    parser.add_argument("--min-fit-resolution-A", type=positive, default=20.0, help="Low-frequency cutoff (Å)")
    parser.add_argument("--max-fit-resolution-A", type=positive, help="High-frequency cutoff (Å), defaults to half-map FSC 0.5")
    parser.add_argument("--fourier-outlier-power", type=positive, metavar="RATIO",
                        help="Reject isolated diffraction spots above this multiple of local shell power (e.g. 25, off by default)")
    parser.add_argument("--exclude-band-A", action="append", nargs=2, type=positive, metavar=("D1", "D2"),
                        help="Omit a measured diffraction ring between two spacings in Å, repeatable")
    parser.add_argument("--retry-compact-outliers", action="store_true",
                        help="Retry poorly fitting particles with temporary noise in compact high-contrast regions")
    parser.add_argument("--spatial-prior", choices=("none", "xy", "filament", "auto"), default="none",
                        help="Optional XY or filament-height prior for particle mean defocus (default none)")
    parser.add_argument("--spatial-prior-A", type=positive, default=100.0,
                        help="XY prior standard deviation of neighboring defocus differences (Å)")
    parser.add_argument("--filament-bend-A", type=positive, default=30.0,
                        help="Allowed midpoint departure from a straight height profile (Å) at the reference span set by --neighbor-distance-A")
    parser.add_argument("--filament-init", choices=("robust", "standard"), default="robust",
                        help="With filament or auto, also try a neighbor prediction for suspect segments, "
                             "even beyond the starting window (robust, default). Standard uses only the input start.")
    parser.add_argument("--neighbor-distance-A", type=positive, default=500.0,
                        help="Maximum XY neighbor distance or along-filament gap, also the filament bend reference span (Å)")
    parser.add_argument("--subparticle-prior-A", type=sibling_prior, default="auto", metavar="auto|off|Å",
                        help="Mean-defocus correction restraint for symmetry-expanded siblings. "
                             "Auto chooses a width or off using training shells when families are present (default).")
    parser.add_argument("--min-micrograph-particles", type=positive_int, default=2,
                        help="Minimum particles for a shared fit and for micrographs selected by --max-micrographs")
    parser.add_argument("--max-micrographs", type=positive_int,
                        help="Test on a random subset of complete micrographs and emit only their particles")
    parser.add_argument("--seed", type=nonnegative_int, default=0,
                        help="Seed for micrograph sampling, diagnostic examples and particle padding")
    parser.add_argument("--micrograph-plots", type=nonnegative_int, default=3, metavar="N",
                        help="Number of randomly sampled micrographs to overlay in the External job log (0 disables)")
    parser.add_argument("--impact-micrographs", type=nonnegative_int, default=32, metavar="N",
                        help="Complete micrographs to refit on complementary shells for the impact plot (0 disables repeatability estimation)")
    parser.add_argument("--micrographs", metavar="JUID[:GROUP]", type=str,
                        help="Optional exposure output with micrograph_blob backgrounds, matched by micrograph UID")
    parser.add_argument("--batch-size", type=positive_int, default=24, help="Number of images projected per GPU batch")
    parser.add_argument("--report", type=Path, help="Additional local copy of the per-micrograph CSV")
    parser.add_argument("--dry-run", action="store_true", help="Compute fits without creating a CryoSPARC job")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    # A sentinel records which settings the caller supplied, including values
    # equal to defaults. Those choices stay in place during guided setup.
    destinations = tuple(action.dest for action in parser._actions if action.dest != "help")
    unset = object()
    # argparse append actions need a list or None as their initial value.
    initial = dict.fromkeys(destinations, unset)
    initial["exclude_band_A"] = None
    args = parser.parse_args(argv, namespace=argparse.Namespace(**initial))
    args.supplied = frozenset(name for name in destinations if getattr(args, name) is not unset)
    if args.exclude_band_A is None:
        args.supplied -= {"exclude_band_A"}
    args.converters = {action.dest: action.type for action in parser._actions if action.type is not None}
    for name in set(destinations) - args.supplied:
        setattr(args, name, parser.get_default(name))
    if args.acquisition_csv is not None and "acquisition_groups" not in args.supplied:
        args.acquisition_groups = "csv"
    if args.interactive and "isotropic_mag" not in args.supplied and _detector_requested(args):
        args.isotropic_mag = "detector"
    _isotropic_search_defaults(args)
    if args.instance_info is None:
        default_info = Path.home() / "instance_info.json"
        if default_info.exists():
            args.instance_info = default_info
    if "defocus_step_A" not in args.supplied:
        args.defocus_step_A = min(args.defocus_step_A, args.defocus_range_A)
    try:
        for name, prefix in (("project", "P"), ("workspace", "W")):
            values = [uid(v, prefix) for v in (getattr(args, name + "_uid"), getattr(args, name)) if v]
            if len(set(values)) > 1:
                raise ValueError(f"the positional {name} and --{name} refer to different UIDs")
            if values:
                setattr(args, name, values[0])
    except ValueError as exc:
        parser.error(str(exc))
    if args.astigmatism_prior_A == "auto" and "astigmatism" not in args.supplied:
        args.astigmatism = "particle"
    args.interactive = args.interactive or not argv or (
        args.particles is None and args.volume is None and bool(args.project or args.workspace)
    )
    if not args.interactive:
        try:
            validate_args(args)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def _detector_requested(args):
    return bool(args.detector_defocus or args.acquisition_groups != "none" or args.acquisition_csv
                or args.acquisition_movies)


def validate_args(args):
    missing = [f"--{name}" for name in ("project", "workspace", "particles") if not getattr(args, name)]
    if missing:
        raise ValueError(f"provide {', '.join(missing)} or use --interactive for guided setup")
    if args.fallback_gpu is not None and args.device not in ("cuda", f"cuda:{args.fallback_gpu}"):
        raise ValueError("--fallback-gpu requires --device cuda or the same CryoSPARC GPU ID in --device cuda:N")
    if args.max_fit_resolution_A and args.max_fit_resolution_A >= args.min_fit_resolution_A:
        raise ValueError("--max-fit-resolution-A must be smaller than --min-fit-resolution-A")
    if args.defocus != "fixed" and args.defocus_step_A > args.defocus_range_A:
        raise ValueError("--defocus-step-A must be no larger than --defocus-range-A")
    if args.defocus_max_range_A is not None:
        if args.defocus == "fixed":
            raise ValueError("--defocus-max-range-A requires particle or micrograph defocus refinement")
        if args.defocus_max_range_A <= args.defocus_range_A:
            raise ValueError("The adaptive --defocus-max-range-A must exceed the starting --defocus-range-A")
    if args.spatial_prior != "none" and args.defocus != "particle":
        raise ValueError("a spatial prior requires --defocus particle")
    if "filament_init" in args.supplied and args.spatial_prior not in {"filament", "auto"}:
        raise ValueError("--filament-init requires --spatial-prior filament or auto")
    if args.subparticle_prior_A and args.defocus != "particle" and "subparticle_prior_A" in args.supplied:
        raise ValueError("a symmetry-sibling prior requires --defocus particle")
    if args.astigmatism_prior_A == "auto" and args.astigmatism != "particle":
        raise ValueError("--astigmatism-prior-A auto requires particle astigmatism")
    if args.defocus == args.astigmatism == "fixed" and not args.global_anisomag and args.isotropic_mag == "off":
        raise ValueError("select defocus, astigmatism, --global-anisomag or --isotropic-mag")
    if args.isotropic_mag == "off" and any(k.startswith("isotropic_") and k != "isotropic_mag" for k in args.supplied):
        raise ValueError("isotropic search and stack options require --isotropic-mag")
    if _detector_requested(args) and args.isotropic_mag != "detector":
        raise ValueError("Acquisition groups and --detector-defocus require --isotropic-mag detector")
    if (args.acquisition_groups == "csv") != (args.acquisition_csv is not None):
        raise ValueError("Use --acquisition-csv FILE with CSV grouping only")
    if args.acquisition_csv is not None and not args.acquisition_csv.expanduser().is_file():
        raise ValueError(f"Cannot read acquisition group CSV {args.acquisition_csv}")
    if args.acquisition_movies and args.acquisition_groups not in ("leginon", "epu"):
        raise ValueError("--acquisition-movies requires Leginon or EPU grouping")
    if "isotropic_prior_percent" in args.supplied and args.isotropic_mag not in ("micrograph", "particle", "combined"):
        raise ValueError("--isotropic-prior-percent requires --isotropic-mag micrograph, particle or combined")
    if args.isotropic_max_percent > 10 or args.isotropic_max_percent / args.isotropic_step_percent > 50:
        raise ValueError("Use an isotropic half-width up to 10% and at most 50 steps per side")
    if args.fourier_outlier_power is not None and args.fourier_outlier_power <= 1:
        raise ValueError("--fourier-outlier-power must be greater than one")
    if any(a == b for a, b in args.exclude_band_A or ()):
        raise ValueError("--exclude-band-A requires two distinct spacings")
    if args.retry_compact_outliers and "particle" not in (args.defocus, args.astigmatism):
        raise ValueError("--retry-compact-outliers requires a per-particle fit coordinate")
    if args.dry_run and args.report is None:
        raise ValueError("--dry-run requires --report")


def print_progress(message, job=None):
    if job is None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    else:
        job.log(message)


def compatible_outputs(job, type_name, required_slots):
    if job.status != "completed":
        raise ValueError(f"{job.uid} has status {job.status}; select a completed source job")
    compatible = {}
    for name, output in job.outputs.items():
        slots = {result.name: result.dtype for result in output.results}
        if output.type == type_name and required_slots <= slots.keys():
            compatible[name] = slots
    return compatible


def source_group(project, endpoint, default_group, type_name, required_slots):
    job_uid, separator, requested_group = endpoint.partition(":")
    job = project.find_job(uid(job_uid, "J"))
    compatible = compatible_outputs(job, type_name, required_slots)
    if separator or default_group in compatible:
        group = requested_group if separator else default_group
    elif len(compatible) == 1:
        group = next(iter(compatible))
    else:
        choices = ", ".join(compatible) or "none"
        raise ValueError(f"Select {job.uid}:GROUP for {type_name}; compatible outputs: {choices}")
    if group not in compatible:
        raise ValueError(f"{job.uid}:{group} must provide {type_name} slots {', '.join(sorted(required_slots))}")
    return job, group, compatible[group]


PARTICLE_OUTPUT = ("particles", "particle", {"blob", "ctf", "alignments3D", "location"})
VOLUME_OUTPUT = ("volume", "volume", {"map_half_A", "map_half_B"})
MOVIE_OUTPUT = ("imported_movies", "exposure", {"movie_blob"})


class _GoBack(Exception):
    """Restart guided setup at the previous answered question."""


class _GuidedAnswers:
    def __init__(self):
        self.answers = []
        self.position = 0
        self.frontier = 0
        self.particle_source = None
        self.particles = None
        self.has_siblings = None
        self.reserved_gpu_slots = set()

    def back(self):
        if self.position == 0:
            print("Already at the first question.")
            return
        self.frontier = self.position - 1
        self.position = 0
        raise _GoBack()

    def reject(self):
        del self.answers[self.position:]
        self.frontier = min(self.position, self.frontier)


_GUIDE = ContextVar("ctf_guided_answers", default=None)


def _answer_text(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return "" if value is None else str(value)


def _read_answer(label, default=None, *, options=(), blank=None):
    guide = _GUIDE.get()
    if guide is not None and guide.position < len(guide.answers):
        old_label, previous = guide.answers[guide.position]
        if old_label != label:
            guide.reject()
        elif guide.position < guide.frontier:
            return previous
        else:
            default = previous

    if options:
        print(f"\n{label}")
        for index, (key, detail) in enumerate(options, 1):
            print(f"  {index:>3}  {key}" + (f"   {detail}" if detail else ""))
        if guide is not None and guide.position:
            print("    b  Back")
    display = blank if default is None or default == "" else _answer_text(default)
    suffix = f" [{display}]" if display is not None else ""
    prompt = f"{'Choice' if options else label}{suffix} > "
    while True:
        response = input(prompt).strip()
        if response.lower() in ("b", "back") and guide is not None:
            guide.back()
            continue
        return response or (str(default) if default is not None else "")


def _accept_answer(label, value):
    guide = _GUIDE.get()
    if guide is not None:
        answer = (label, _answer_text(value))
        if guide.position == len(guide.answers) or guide.answers[guide.position] != answer:
            # A different source, target or branch invalidates its dependent answers.
            guide.answers[guide.position:] = [answer]
        guide.position += 1
    return value


def _reject_answer():
    guide = _GUIDE.get()
    if guide is not None:
        guide.reject()


def _has_guided_siblings(particles):
    guide = _GUIDE.get()
    if guide is None:
        return bool(len(sibling_micrographs(particles)))
    if guide.has_siblings is None:
        guide.has_siblings = bool(len(sibling_micrographs(particles)))
    return guide.has_siblings


def choose_option(label, options, default=None, *, aliases=None):
    options = list(options)
    if not options:
        guide = _GUIDE.get()
        if guide is not None and guide.position:
            print(f"No choices available for {label}.")
            guide.back()
        raise ValueError(f"No choices available for {label}")
    while True:
        response = _read_answer(label, default, options=options)
        if response.isdecimal() and 1 <= int(response) <= len(options):
            return _accept_answer(label, options[int(response) - 1][0])
        if aliases:
            response = aliases.get(response.casefold(), response)
        matches = [key for key, _ in options if key.casefold() == response.casefold()]
        if len(matches) == 1:
            return _accept_answer(label, matches[0])
        _reject_answer()
        print("Enter a listed number or name.")


def guided_source(project, endpoint, label, output, default_job=None):
    default_group, type_name, required_slots = output
    default_uid = (default_job.uid if endpoint is None and default_job is not None
                   and compatible_outputs(default_job, type_name, required_slots) else None)
    job_prompt = f"{label} job (JUID or JUID:GROUP)"
    while True:
        if endpoint is None:
            entry = _read_answer(job_prompt, default_uid)
            if not entry:
                _reject_answer()
                print("Enter a job UID.")
                continue
        else:
            entry = endpoint
        try:
            job_uid, separator, group = entry.partition(":")
            selected_uid = uid(job_uid, "J")
            job = default_job if default_job is not None and default_job.uid == selected_uid else project.find_job(selected_uid)
            compatible = compatible_outputs(job, type_name, required_slots)
            if not compatible or (separator and group not in compatible):
                available = ", ".join(compatible) or "none"
                raise ValueError(f"{job.uid} compatible {type_name} outputs are {available}")
        except Exception as exc:
            if endpoint is not None:
                raise ValueError(f"Could not select {label.lower()} from {endpoint}. {exc}") from exc
            _reject_answer()
            print(exc)
            continue
        if endpoint is None:
            _accept_answer(job_prompt, f"{selected_uid}:{group}" if separator else selected_uid)
        if not separator:
            if len(compatible) == 1:
                group = next(iter(compatible))
            else:
                options = ((name, getattr(job.outputs[name], "title", "")) for name in compatible)
                group = choose_option(f"{label} output on {job.uid}", options,
                                      default_group if default_group in compatible else None)
        return job, group, compatible[group]


def prompt_setting(args, field, label, *, blank=None, check=None):
    if field in args.supplied:
        return
    default = getattr(args, field)
    while True:
        reply = _read_answer(label, default, blank=blank)
        try:
            if not reply or (blank is not None and reply.casefold() == blank.casefold()):
                value = default
            else:
                value = args.converters.get(field, str)(reply)
            if value is not None and check is not None and not check(value):
                raise ValueError("Enter a value consistent with the other settings.")
            setattr(args, field, _accept_answer(label, value))
            return
        except (ValueError, argparse.ArgumentTypeError) as exc:
            _reject_answer()
            print(f"Invalid value. {exc}")


def prompt_yes(label, *, default=False):
    while True:
        response = _read_answer(label, "yes" if default else "no").lower()
        if response in ("y", "yes", "n", "no"):
            return _accept_answer(label, "yes" if response in ("y", "yes") else "no") == "yes"
        _reject_answer()
        print("Enter yes or no.")


def choose_fit_parameters(args):
    """Offer the target combinations and correction levels allowed by any supplied flags."""
    levels = ("particle", "micrograph", "fixed")
    defocus = astigmatism = levels
    if args.spatial_prior != "none" or ("subparticle_prior_A" in args.supplied and args.subparticle_prior_A):
        defocus = ("particle",)
    elif args.defocus_max_range_A is not None:
        defocus = ("particle", "micrograph")
    if args.astigmatism_prior_A == "auto":
        astigmatism = ("particle",)
    if "defocus" in args.supplied:
        defocus = [level for level in defocus if level == args.defocus]
    if "astigmatism" in args.supplied:
        astigmatism = [level for level in astigmatism if level == args.astigmatism]

    mag_only = "anisotropic magnification only"
    iso_only = "isotropic magnification only"
    targets = {"defocus": (True, False), "astigmatism": (False, True), "both": (True, True), mag_only: (False, False)}
    if "isotropic_mag" not in args.supplied or args.isotropic_mag != "off":
        targets[iso_only] = (False, False)
    if args.isotropic_mag != "off" or ("global_anisomag" in args.supplied and not args.global_anisomag):
        del targets[mag_only]
    fits = [(d, a) for d in defocus for a in astigmatism if not args.retry_compact_outliers or "particle" in (d, a)]
    enabled = {(d != "fixed", a != "fixed") for d, a in fits}
    choices = [name for name, pair in targets.items() if pair in enabled]
    if not choices:
        validate_args(args)  # Report the specific conflicting flags.
        raise ValueError("No refinement is compatible with the supplied settings.")
    target = choices[0]
    if len(choices) > 1:
        # Prefer just the explicitly requested fit. With unconstrained CTF settings, retain the usual joint fit.
        if args.isotropic_mag != "off" and iso_only in choices:
            target = iso_only
        elif args.global_anisomag and mag_only in choices:
            target = mag_only
        elif "defocus" in choices and "astigmatism" in choices:
            target = "both"
        options = [(name, "Experimental · writes new stacks" if name == iso_only else "") for name in choices]
        target = choose_option("What would you like to refine?", options, target,
                               aliases={"defocus and astigmatism": "both", "anisomag": mag_only,
                                        "anisotropic magnification": mag_only})
    if target == mag_only:
        args.global_anisomag = True
    if target == iso_only and args.isotropic_mag == "off":
        args.isotropic_mag = "micrograph"

    fits = [(d, a) for d, a in fits if (d != "fixed", a != "fixed") == targets[target]]
    for index, field in enumerate(("defocus", "astigmatism")):
        possible = {pair[index] for pair in fits}
        if len(possible) == 1:
            level, = possible
        else:
            options = [("per particle", ""), ("per micrograph", "Apply a shared correction to the input CTFs")]
            choice = choose_option(f"How should {field} be refined?", options, "per " + getattr(args, field),
                                   aliases={"particle": "per particle", "micrograph": "per micrograph"})
            level = choice.removeprefix("per ")
        setattr(args, field, level)
        fits = [pair for pair in fits if pair[index] == level]


def guided_fit(args, particles, volume_slots, cs=None):
    import numpy as np

    if _detector_requested(args) and "isotropic_mag" not in args.supplied:
        args.isotropic_mag = "detector"
    # A scale-specific flag requests the model chooser even if anisotropy
    # was set separately. An explicit --isotropic-mag off remains binding.
    if ("isotropic_mag" not in args.supplied and not _detector_requested(args)
            and any(k.startswith("isotropic_") for k in args.supplied)):
        args.isotropic_mag = "micrograph"
    choose_fit_parameters(args)
    if args.defocus != "fixed":
        prompt_setting(args, "defocus_range_A", "Maximum defocus change in initial search (± Å)",
                       check=lambda value: ("defocus_step_A" not in args.supplied or value >= args.defocus_step_A)
                       and (args.defocus_max_range_A is None or value < args.defocus_max_range_A))
        if "defocus_step_A" not in args.supplied:
            args.defocus_step_A = min(args.defocus_step_A, args.defocus_range_A)
        prompt_setting(args, "defocus_max_range_A", "Allow larger changes by adaptive search up to (± Å)",
                       blank="off", check=lambda value: value > args.defocus_range_A)
    fields = set(particles.fields())
    if "global_anisomag" not in args.supplied and not args.global_anisomag and args.isotropic_mag == "off":
        if "isotropic_mag" in args.supplied:
            args.global_anisomag = prompt_yes("Refine one anisotropic magnification matrix for all exposure groups?")
        else:
            optics = choose_option("Also refine magnification?", [
                ("no", ""), ("anisotropic", "One matrix for all exposure groups"),
                ("isotropic", "Experimental · writes new stacks"),
                ("both", "Includes experimental isotropic scaling")], "no",
                aliases={"n": "no", "y": "anisotropic", "yes": "anisotropic"})
            args.global_anisomag = optics in ("anisotropic", "both")
            if optics in ("isotropic", "both"):
                args.isotropic_mag = "micrograph"
    if args.isotropic_mag != "off":
        print("Experimental isotropic magnification writes new stacks at the original box and pixel size.")
        if "isotropic_mag" not in args.supplied and not _detector_requested(args):
            models = [("micrograph", "One scale per micrograph"), ("particle", "One scale per particle")]
            if "isotropic_prior_percent" not in args.supplied:
                models.append(("defocus", "Linear trend with micrograph mean defocus"))
            if set(XY_FIELDS[:2]) <= fields and "isotropic_prior_percent" not in args.supplied:
                models.append(("position", "Detector trend centered separately on each micrograph"))
                models.append(("detector", "One detector field, optional defocus and acquisition groups"))
            if set(XY_FIELDS[:2]) <= fields:
                models.append(("combined", "One scale per micrograph plus a shared quadratic detector field"))
            args.isotropic_mag = choose_option("Isotropic magnification model", models, args.isotropic_mag)
        _isotropic_search_defaults(args)
        if args.isotropic_mag == "particle":
            print("Particle scale can absorb real structural differences. Check for variation between states.")
        elif args.isotropic_mag == "combined":
            print("Check whether molecular states cluster by micrograph or detector position.")
        elif args.isotropic_mag == "detector":
            if "detector_defocus" not in args.supplied:
                args.detector_defocus = prompt_yes("Include micrograph mean defocus in the scale model?")
            if "acquisition_groups" not in args.supplied and not args.acquisition_csv:
                choices = [("leginon", "Grid square from the recorded filename"),
                           ("epu", "Explicit GridSquare ID in the path")]
                if not args.acquisition_movies:
                    choices = [("none", "No group offsets"), *choices,
                               ("exposure", "Existing CryoSPARC CTF exposure groups"),
                               ("csv", "Group by micrograph UID, including SerialEM")]
                args.acquisition_groups = choose_option("Acquisition groups", choices, choices[0][0])
            if args.acquisition_groups == "csv" and not args.acquisition_csv:
                label = "Group CSV (micrograph_uid,group)"
                while True:
                    path = Path(_read_answer(label)).expanduser()
                    if path.is_file():
                        args.acquisition_csv = Path(_accept_answer(label, str(path)))
                        break
                    _reject_answer()
                    print("Enter a readable CSV path.")
            if args.acquisition_groups in ("leginon", "epu") and "acquisition_movies" not in args.supplied:
                prompt_setting(args, "acquisition_movies", "Movie job for original paths (JUID or JUID:GROUP)",
                               blank="use particle paths")
        prompt_setting(args, "isotropic_max_percent", "Maximum scale change (± %)", check=lambda v: v <= 10)
        if args.isotropic_mag in ("particle", "micrograph", "combined"):
            label = "Micrograph scale restraint" if args.isotropic_mag == "combined" else "Scale restraint"
            prompt_setting(args, "isotropic_prior_percent", label + " (auto, width in %, or 0 for none)")
    if args.defocus == "particle":
        has_xy = set(XY_FIELDS) <= fields
        has_filament = (FILAMENT_FIELD in fields and (TRACK_FIELD in fields or has_xy)
                        and np.any(particles[FILAMENT_FIELD] > 0))
        spatial = [("none", "")]
        if has_xy:
            spatial.append(("xy", "Smooth defocus across nearby picks"))
        if has_filament:
            spatial.append(("filament", "Smooth height along each filament"))
            if has_xy:
                spatial.append(("auto", "Use filament traces where available and XY elsewhere"))
        if "spatial_prior" not in args.supplied and len(spatial) > 1:
            args.spatial_prior = choose_option("Spatial prior for particle defocus", spatial, args.spatial_prior)
        if args.spatial_prior in {"filament", "auto"} and args.filament_init == "robust":
            limit = (f"capped at ±{args.defocus_max_range_A:g} Å" if args.defocus_max_range_A else "without a hard cap")
            print(f"Outlying segments can also start at a neighbor prediction, {limit}. "
                  "Choose standard in advanced spatial settings to disable this.")
        if ("subparticle_prior_A" not in args.supplied and set(SUBPARTICLE_FIELDS) <= fields
                and _has_guided_siblings(particles)):
            prompt_setting(args, "subparticle_prior_A",
                           "Defocus restraint between symmetry copies (auto, off or width in Å)")
    if args.astigmatism == "particle":
        prompt_setting(args, "astigmatism_prior_A", "Particle astigmatism restraint (width in Å, auto or 0 for none)")
    if "dry_run" not in args.supplied:
        args.dry_run = choose_option("Run type", (("publish", "Create a CryoSPARC External job"),
                                                  ("dry-run", "Fit and write a local report")), "publish") == "dry-run"
    if prompt_yes("Change advanced fit or output settings?"):
        if args.isotropic_mag != "off":
            prompt_setting(args, "isotropic_step_percent", "Scale search step (%)",
                           check=lambda v: v >= args.isotropic_max_percent / 50)
            if "isotropic_stack_precision" not in args.supplied and not args.dry_run:
                args.isotropic_stack_precision = choose_option(
                    "Stack precision", [("float16", "MRC mode 12"), ("float32", "MRC mode 2, twice the disk space")],
                    args.isotropic_stack_precision)
            if "isotropic_padding" not in args.supplied and not args.dry_run:
                args.isotropic_padding = choose_option(
                    "Particle edge padding", [("matched", "Noise matched to each particle's background"),
                                              ("zero", "Use zeros outside the box")], args.isotropic_padding)
            if "isotropic_limit" not in args.supplied:
                args.isotropic_limit = choose_option(
                    "At the magnification search limit", [("apply", "Apply the bounded estimate"),
                                                          ("keep-input", "Leave scale unchanged")], args.isotropic_limit)
        if args.global_anisomag:
            prompt_setting(args, "anisomag_micrographs", "Micrographs for anisotropic magnification (0 uses all)")
            prompt_setting(args, "anisomag_max_percent", "Maximum principal log stretch in percent")
        prompt_setting(args, "ewald_sign", "Ewald curvature sign for estimation (−1, 0 flat, +1)",
                       check=lambda value: value in (-1, 0, 1))
        if prompt_yes("Adjust search limits or the Fourier frequency band?"):
            if args.defocus != "fixed":
                prompt_setting(args, "defocus_step_A", "Coarse defocus search step in Å",
                               check=lambda value: value <= args.defocus_range_A)
            if args.astigmatism != "fixed":
                prompt_setting(args, "astigmatism_range_A", "Maximum astigmatism component change in Å")
            prompt_setting(args, "min_fit_resolution_A", "Low-frequency resolution cutoff in Å",
                           check=lambda value: args.max_fit_resolution_A is None or value > args.max_fit_resolution_A)
            prompt_setting(args, "max_fit_resolution_A", "High-frequency resolution cutoff in Å", blank="half-map FSC 0.5",
                           check=lambda value: value < args.min_fit_resolution_A)
        if args.spatial_prior != "none" and prompt_yes("Adjust spatial prior settings?"):
            if args.spatial_prior in {"xy", "auto"}:
                prompt_setting(args, "spatial_prior_A", "XY neighbor defocus tolerance in Å")
            if args.spatial_prior in {"filament", "auto"}:
                if "filament_init" not in args.supplied:
                    args.filament_init = choose_option("Filament starting defocus", (
                        ("robust", "Also try a neighbor estimate for outliers"),
                        ("standard", "Use the incoming estimate only")), args.filament_init)
                prompt_setting(args, "filament_bend_A", "Filament midpoint bend tolerance in Å at the chosen neighbor span")
            prompt_setting(args, "neighbor_distance_A", "Maximum neighbor distance in Å")
        if prompt_yes("Configure contaminant handling for CTF estimation?"):
            if "fourier_outlier_power" not in args.supplied and prompt_yes("Mask isolated Fourier power spikes?"):
                args.fourier_outlier_power = 25.0
                prompt_setting(args, "fourier_outlier_power", "Power threshold relative to the shell background",
                               check=lambda value: value > 1)
            if "exclude_band_A" not in args.supplied:
                bands = []
                label = "Exclude a ring (two spacings in Å, e.g. 3.64 3.70)"
                while True:
                    reply = _read_answer(label, "done")
                    if reply.lower() == "done":
                        _accept_answer(label, "done")
                        break
                    try:
                        a, b = map(positive, reply.split())
                        if a == b:
                            raise ValueError("Enter two distinct spacings")
                    except (ValueError, argparse.ArgumentTypeError) as exc:
                        _reject_answer()
                        print(f"Invalid ring limits. {exc}")
                        continue
                    bands.append((a, b))
                    _accept_answer(label, reply)
                args.exclude_band_A = bands
            if "particle" in (args.defocus, args.astigmatism) and "retry_compact_outliers" not in args.supplied:
                args.retry_compact_outliers = prompt_yes("Retry poor particle fits with temporary compact-object noise replacement?")
        prompt_setting(args, "max_micrographs", "Sample at most this many complete micrographs", blank="all")
        if args.max_micrographs is not None or (
                not args.dry_run and args.isotropic_mag != "off" and args.isotropic_padding == "matched"):
            prompt_setting(args, "seed", "Random seed for sampling, padding and diagnostics")
        if (args.max_micrographs is not None or "micrograph" in (args.defocus, args.astigmatism)
                or args.isotropic_mag == "combined"):
            prompt_setting(args, "min_micrograph_particles", "Minimum particles per eligible micrograph")
        if prompt_yes("Change the compute device or batch size?"):
            if cs is not None and "device" not in args.supplied:
                try:
                    devices = registered_ctf_gpus(cs)
                except _CryoSPARCUnreachable as exc:
                    print(f"{exc}. Automatic GPU selection will retry at launch.")
                    devices = None
                except (OSError, ValueError, RuntimeError) as exc:
                    print(f"Could not list local CryoSPARC GPUs. {exc}")
                    devices = {}
                choices = []
                if devices != {} or args.fallback_gpu is not None:
                    choices.append(("cuda", "Automatically select an idle CryoSPARC GPU"))
                for index, card in sorted((devices or {}).items()):
                    if args.fallback_gpu is None or index == args.fallback_gpu:
                        choices.append((f"cuda:{index}", _gpu_description(card)))
                if args.fallback_gpu is None:
                    choices.append(("cpu", ""))
                args.device = choose_option("Compute device", choices, choices[0][0])
            else:
                prompt_setting(args, "device", "Device (cuda, cuda:CryoSPARC GPU ID, or cpu)")
            prompt_setting(args, "batch_size", "Image projection batch size")
        if not args.dry_run:
            prompt_setting(args, "impact_micrographs", "Micrographs for complementary-shell impact estimates (0 disables)")
            if set(XY_FIELDS[:2]) <= fields:
                prompt_setting(args, "micrograph_plots", "Micrographs to plot with CTF changes (0 disables)")
                if args.micrograph_plots:
                    prompt_setting(args, "micrographs", "Optional exposure output for backgrounds", blank="particle paths")
            prompt_setting(args, "report", "Additional local CSV report", blank="none")
    if args.dry_run and args.report is None:
        job_uid = args.particles.split(":", 1)[0]
        base = Path(f"ctf_{args.project}_{job_uid}_dry_run.csv")
        args.report = base
        index = 2
        while args.report.exists():
            args.report = base.with_stem(f"{base.stem}_{index}")
            index += 1
        prompt_setting(args, "report", "Local dry-run CSV report")


def project_path(directory, value):
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str) and value.startswith(">"):
        value = value[1:]
    if not value:
        raise ValueError("An input image or half-map has an empty file path")
    return directory / str(value)


def choose_reference_mask(args, job, group, slots):
    if args.no_mask or args.mask_slot is not None:
        return
    priority = {"mask_refine": 0, "mask_fsc": 1}
    candidates = sorted((name for name in slots if "mask" in name.lower().split("_")),
                        key=lambda name: (priority.get(name, 2), name))
    if not candidates:
        return
    descriptors = job.load_output(group, slots=candidates)
    if len(descriptors) != 1:
        raise ValueError(f"{job.uid}:{group} must describe exactly one pair of half-maps")
    fields = set(descriptors.fields())
    choices = [(name, str(descriptors[f"{name}/path"][0])) for name in candidates
               if f"{name}/path" in fields and descriptors[f"{name}/path"][0]]
    if not choices:
        return
    first = choices[0][0]
    default = first if first in priority or len(choices) == 1 else "none"
    choice = choose_option("Mask for reference half-maps", [*choices, ("none", "Use unmasked reference half-maps")], default)
    args.mask_slot = None if choice == "none" else choice
    args.no_mask = choice == "none"


def volume_geometry(job, group, slots, directory, use_mask, mask_slot=None):
    import numpy as np

    names = ["map_half_A", "map_half_B"]
    slot = mask_slot or "mask_refine"
    if use_mask and mask_slot is not None and slot not in slots:
        raise ValueError(f"{job.uid}:{group} has no mask slot {slot!r}")
    include_mask = use_mask and slot in slots
    volume = job.load_output(group, slots=names + ([slot] if include_mask else []))
    if len(volume) != 1:
        raise ValueError(f"{job.uid}:{group} must describe exactly one pair of half-maps")
    paths = [project_path(directory, volume[f"{name}/path"][0]) for name in names]
    pixel_sizes = np.array([volume[f"{name}/psize_A"][0] for name in names])
    if not np.isfinite(pixel_sizes).all() or np.any(pixel_sizes <= 0) or not np.isclose(*pixel_sizes):
        raise ValueError(f"Half-maps must have the same positive pixel size, found {pixel_sizes}")
    try:
        same_map = paths[0].samefile(paths[1])
    except FileNotFoundError:
        same_map = paths[0].resolve() == paths[1].resolve()
    if same_map:
        raise ValueError("Both half-map slots refer to the same file")
    mask = None
    if include_mask:
        try:
            path = volume[f"{slot}/path"][0]
        except (KeyError, ValueError):
            path = None
        if path:
            mask = project_path(directory, path)
            try:
                mask_pixel = float(volume[f"{slot}/psize_A"][0])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{job.uid}:{group} slot {slot!r} must provide a mask pixel size") from exc
            if not np.isclose(mask_pixel, pixel_sizes[0]):
                raise ValueError(f"The {slot} mask pixel size differs from the half-maps")
        elif mask_slot is not None:
            raise ValueError(f"{job.uid}:{group} has an empty {slot}/path")
    return paths, float(pixel_sizes[0]), mask


def micrograph_rows(micrograph_ids):
    import numpy as np

    order = np.argsort(micrograph_ids, kind="stable")
    sorted_ids = micrograph_ids[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1, len(order)]
    return {int(sorted_ids[start]): order[start:stop] for start, stop in zip(boundaries[:-1], boundaries[1:])}


def micrograph_xy(columns):
    import numpy as np

    if not all(field in columns for field in XY_FIELDS):
        return None
    x, y, shape, pixel = (columns[name] for name in XY_FIELDS)
    fractional = np.column_stack((x, y)).astype(float)
    valid = (np.isfinite(fractional).all(axis=1) & (fractional >= 0).all(axis=1)
             & (fractional <= 1).all(axis=1) & (np.asarray(shape) > 0).all(axis=1)
             & np.isfinite(pixel) & (pixel > 0))
    positions = np.full_like(fractional, np.nan)
    positions[valid] = fractional[valid] * shape[valid, ::-1] * pixel[valid, None]
    return positions


def log_ctf_figure(job, figure):
    # Figure.get_suptitle was added in Matplotlib 3.8.
    title = figure._suptitle.get_text() if figure._suptitle is not None else ""
    job.log_plot(figure, text=title, formats=["png"],
                 savefig_kw={"bbox_inches": "tight", "pad_inches": 0.1})


def log_micrograph_overlays(args, job, particles, derived, groups, directory, report, exposure_source=None):
    """Display changes to the saved CTF at sampled extraction coordinates."""
    import numpy as np
    fields = set(particles.fields())
    if not set(XY_FIELDS[:2]) <= fields:
        job.log("Micrograph CTF plots need fractional particle pick coordinates, which are absent from this input.")
        return

    rng = np.random.default_rng(args.seed)
    keys = np.fromiter(groups, dtype=np.uint64)
    selected = rng.choice(keys, size=min(args.micrograph_plots, len(keys)), replace=False)
    overrides = {}
    if exposure_source is not None:
        exposure_job, group, _ = exposure_source
        exposures = exposure_job.load_output(group, slots=["micrograph_blob"])
        ids = np.asarray(exposures["uid"])
        if ids.dtype.kind not in "iu":
            raise ValueError("Micrograph exposure UIDs must be integers")
        matches = np.flatnonzero(np.isin(ids, selected))
        for index in matches:
            key = int(ids[index])
            if key in overrides:
                raise ValueError(f"The selected exposure output has multiple rows for micrograph {key}")
            path = exposures["micrograph_blob/path"][index]
            if path:
                overrides[key] = project_path(directory, path)
        job.log(f"Matched {len(overrides)} of {len(selected)} sampled micrograph backgrounds from "
                f"{exposure_job.uid}:{group} by exposure UID.")

    examples = []
    scopes = {int(row["micrograph_uid"]): (row["defocus_scope"], row["astigmatism_scope"]) for row in report}
    global_optics = getattr(args, "global_anisomag", False) or getattr(args, "isotropic_mag", "off") != "off"
    def overlay_scope(scope):
        if global_optics:
            return "Magnification conversion" if scope == "fixed" else f"Magnification + {scope} fit"
        return scope
    for key in selected:
        rows = groups[int(key)]
        source = particles.take(rows)
        saved = derived.take(rows)
        shifts = defocus_cartesian(saved) - defocus_cartesian(source)
        defocus_scope, astigmatism_scope = map(overlay_scope, scopes[int(key)])
        if defocus_scope == "fixed":
            shifts[:, 0] = 0
        if astigmatism_scope == "fixed":
            shifts[:, 1:] = 0
        x, y = (np.asarray(source[name]) for name in XY_FIELDS[:2])
        valid = (np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1))
        if not np.any(valid):
            job.log(f"Micrograph {int(key)} has no valid fractional pick coordinates for a CTF overlay.")
            continue
        path = overrides.get(int(key))
        if path is None and "location/micrograph_path" in fields:
            paths = np.unique(source["location/micrograph_path"][valid])
            paths = [p for p in paths if p]
            if len(paths) == 1:
                path = project_path(directory, paths[0])
        shape, pixel = None, None
        if XY_FIELDS[2] in fields:
            shapes = np.unique(source[XY_FIELDS[2]][valid], axis=0)
            if shapes.shape == (1, 2) and np.all(shapes > 0):
                shape = tuple(map(int, shapes[0]))
        if XY_FIELDS[3] in fields:
            sizes = np.unique(source[XY_FIELDS[3]][valid])
            if len(sizes) == 1 and np.isfinite(sizes[0]) and sizes[0] > 0:
                pixel = float(sizes[0])
        examples.append(MicrographOverlay(int(key), x[valid], y[valid], shifts[valid],
                                          shape=shape, pixel_size_A=pixel, image_path=path,
                                          defocus_scope=defocus_scope, astigmatism_scope=astigmatism_scope))
    if not examples:
        return
    figures = micrograph_ctf_figures(examples, defocus_scope=overlay_scope(args.defocus),
                                     astigmatism_scope=overlay_scope(args.astigmatism))
    for figure, caption in figures:
        try:
            log_ctf_figure(job, figure)
            job.log(caption)
        finally:
            figure.clear()


def spatial_graph(columns, baseline, mode, radius):
    """Build within-half XY edges and remove the incoming CTF plane from their target."""
    import numpy as np
    from scipy.spatial import cKDTree

    split = columns["alignments3D/split"]
    xy = micrograph_xy(columns)
    xy_valid = np.isfinite(xy).all(axis=1) if xy is not None else np.zeros(len(split), dtype=bool)
    filament = columns.get(FILAMENT_FIELD)
    in_filament = (filament > 0) if filament is not None else np.zeros(len(split), dtype=bool)
    target = baseline[:, 0].copy()
    edge_weights = {}

    def add_edges(i, neighbors, distances):
        for j, distance in zip(neighbors, distances):
            if i == j or not np.isfinite(distance) or distance > radius:
                continue
            key = (min(int(i), int(j)), max(int(i), int(j)))
            edge_weights[key] = math.exp(-2.0 * (float(distance) / radius) ** 2)

    for half in (0, 1):
        in_half = split == half
        rows = np.flatnonzero(in_half & xy_valid & (~in_filament if mode == "auto" else True))
        if mode in {"xy", "auto"} and len(rows) >= 2:
            positions = xy[rows]
            distances, neighbors = cKDTree(positions).query(positions, k=min(5, len(rows)), distance_upper_bound=radius)
            for i, d, js in zip(rows, distances, neighbors):
                keep = js < len(rows)
                add_edges(i, rows[js[keep]], d[keep])
            if len(rows) >= 6:
                centered = (positions - positions.mean(axis=0)) / radius
                design = np.column_stack((np.ones(len(centered)), centered))
                coeff, _, rank, _ = np.linalg.lstsq(design, target[rows], rcond=None)
                if rank == 3:
                    target[rows] -= centered @ coeff[1:]

    if not edge_weights:
        return None, target
    pairs = np.array(list(edge_weights), dtype=np.int64)
    return (pairs[:, 0], pairs[:, 1], np.array(list(edge_weights.values()))), target


def defocus_cartesian(columns):
    import numpy as np

    first, second, angle = (np.asarray(columns[field], dtype=np.float64) for field in CTF_FIELDS)
    difference = (first - second) / 2
    if not np.isfinite(angle).all():
        angle = np.where((difference == 0) & ~np.isfinite(angle), 0., angle)
    return np.column_stack(((first + second) / 2, difference * np.cos(2 * angle), difference * np.sin(2 * angle)))


def defocus_polar(values):
    import numpy as np

    mean, cosine, sine = values.T
    amplitude = np.hypot(cosine, sine)
    return np.column_stack((mean + amplitude, mean - amplitude, np.arctan2(sine, cosine) / 2))


def validate_defocus_metadata(particles, job=None):
    """Validate signed tensors and identify exactly isotropic rows with an undefined axis."""
    import numpy as np

    first, second = (np.asarray(particles[field]) for field in CTF_FIELDS[:2])
    affected = np.zeros(len(particles["uid"]), dtype=bool)
    isotropic_angles = None
    field_counts = []
    for field in CTF_FIELDS:
        values = np.asarray(particles[field])
        if values.shape != affected.shape:
            raise ValueError(f"{field} requires one scalar per particle, got {values.shape}")
        invalid = ~np.isfinite(values)
        if field == CTF_FIELDS[2] and invalid.any():
            isotropic_angles = invalid & np.isfinite(first) & (first == second)
            invalid &= ~isotropic_angles
        if invalid.any():
            field_counts.append(f"{field} ({np.count_nonzero(invalid):,})")
            affected |= invalid
    if field_counts:
        examples = np.flatnonzero(affected)[:5]
        ids = np.asarray(particles["uid"])[examples]
        micros = np.asarray(particles["location/micrograph_uid"])[examples]
        examples_text = ", ".join(f"{int(uid)} (micrograph {int(mic)})" for uid, mic in zip(ids, micros))
        raise ValueError(f"Nonfinite input CTF values in {affected.sum():,} of {len(affected):,} particles "
                         f"across {', '.join(field_counts)}. Affected particle UIDs include {examples_text}. "
                         "Check these input rows before refinement.")
    if isotropic_angles is not None:
        count = np.count_nonzero(isotropic_angles)
        print_progress(f"Set {count:,} undefined defocus angle{'s' if count != 1 else ''} to zero. "
                       "Equal finite principal defoci make the CTF independent of angle.", job)
    signed = np.count_nonzero((first < 0) | (second < 0))
    zeros = np.count_nonzero((first == 0) | (second == 0))
    if signed or zeros:
        message = (f"Using stored signed defoci. The particle counts are {signed:,} with a negative "
                   f"principal defocus and {zeros:,} with a zero principal defocus.")
        if zeros:
            message += " Check the source if your import uses zero for missing CTF estimates."
        print_progress(message, job)
    return isotropic_angles


class ParticleStackReader:
    """Copy particle batches out of a small, read-only LRU of MRC mappings."""

    def __init__(self, directory, *, max_open_files=8, max_mapped_bytes=256 * 1024**2):
        if max_open_files < 1 or max_mapped_bytes < 1:
            raise ValueError("Particle stack cache limits must be positive")
        self.directory = directory
        self.max_open_files = max_open_files
        self.max_mapped_bytes = max_mapped_bytes
        self._files = OrderedDict()
        self._mapped_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        with ExitStack() as close:
            for handle, _ in self._files.values():
                close.callback(handle.close)
            self._files.clear()
            self._mapped_bytes = 0

    def _evict(self):
        _, (handle, size) = self._files.popitem(last=False)
        self._mapped_bytes -= size
        handle.close()

    @contextmanager
    def _stack(self, path):
        import mrcfile

        filename = project_path(self.directory, path)
        if filename in self._files:
            self._files.move_to_end(filename)
            yield self._files[filename][0].data
            return
        if len(self._files) == self.max_open_files:
            self._evict()
        with ExitStack() as close:
            handle = close.enter_context(mrcfile.mmap(filename, mode="r"))
            data = handle.data
            if data is None:
                raise ValueError(f"{path}: no readable particle stack")
            validate_real_mrc(handle, filename)
            size = data.nbytes
            if size <= self.max_mapped_bytes:
                while self._mapped_bytes + size > self.max_mapped_bytes:
                    self._evict()
                self._files[filename] = handle, size
                self._mapped_bytes += size
                close.pop_all()
            yield data

    def read(self, columns, *, preserve_float16=False):
        import numpy as np

        shapes, paths, indices = (columns[f"blob/{name}"] for name in ("shape", "path", "idx"))
        if (not len(shapes) or shapes.shape != (len(shapes), 2) or not np.all(shapes == shapes[0])
                or shapes[0, 0] != shapes[0, 1] or shapes[0, 0] < 4):
            raise ValueError("Particle images within each micrograph must have one square box size")
        if paths.shape != (len(shapes),) or indices.shape != paths.shape or indices.dtype.kind not in "iu":
            raise ValueError("Each particle image requires one stack path and integer stack index")
        shape = tuple(map(int, shapes[0]))
        single_stack = bool(np.all(paths == paths[0]))
        images = None
        if single_stack:
            batches = ((paths[0], slice(None), indices),)
        else:
            groups = {}
            for row, path in enumerate(paths):
                groups.setdefault(path, []).append(row)
            batches = ((path, rows, indices[rows]) for path, rows in groups.items())
        for path, rows, stack_indices in batches:
            with self._stack(path) as data:
                if data.ndim == 2:
                    data = data[None]
                if data.ndim != 3 or data.shape[1:] != shape:
                    raise ValueError(f"{path}: particle stack shape {data.shape} differs from blob/shape")
                if int(stack_indices.min()) < 0 or int(stack_indices.max()) >= len(data):
                    raise ValueError(f"{path}: blob/idx is outside the particle stack")
                if images is None:
                    native_half = preserve_float16 and single_stack and data.dtype == np.dtype("float16")
                    dtype = np.float16 if native_half else np.float32
                    images = np.empty((len(shapes), *shape), dtype=dtype)
                first = int(stack_indices[0])
                if (int(stack_indices[-1]) - first == len(stack_indices) - 1
                        and np.all(stack_indices[1:] > stack_indices[:-1])):
                    images[rows] = data[first:first + len(stack_indices)]
                else:
                    images[rows] = data[stack_indices]
        # The model checks the internal half buffer after transfer to CUDA.
        if images.dtype != np.float16 and not np.isfinite(images).all():
            raise ValueError("A selected particle image contains nonfinite pixels")
        return images


def validate_real_mrc(mrc, path):
    if mrc.data.dtype.kind not in "ifu":
        raise ValueError(f"Expected real-space MRC pixels at {path}, got {mrc.data.dtype}.")
    axes = tuple(int(getattr(mrc.header, field)) for field in ("mapc", "mapr", "maps"))
    if axes not in ((1, 2, 3), (0, 0, 0)):
        raise ValueError(f"Expected X/Y/Z MRC axis order at {path}, got {axes}.")


def read_images(directory, columns, *, stack_reader=None):
    if stack_reader is not None:
        return stack_reader.read(columns)
    with ParticleStackReader(directory, max_open_files=1) as reader:
        return reader.read(columns)


def particle_batches(columns, batch_size):
    for start in range(0, len(columns["uid"]), batch_size):
        rows = slice(start, start + batch_size)
        yield {field: values[rows] for field, values in columns.items()}


def half_image_transfer(model):
    return (getattr(model, "supports_half_image_transfer", False)
            and getattr(getattr(model, "device", None), "type", None) == "cuda")


def prepare_data(model, columns, directory, batch_size, *, stack_reader=None, image_batches=None):
    import torch

    count = len(columns["uid"])
    if not (columns["blob/shape"] == columns["blob/shape"][0]).all():
        raise ValueError("Multiple particle box sizes occur on the same micrograph")
    pixel = columns["blob/psize_A"]
    if not (pixel == pixel[0]).all():
        raise ValueError("Multiple particle pixel sizes occur on the same micrograph")
    parts = []
    # Normalize all batches against the same micrograph spectrum. Accumulate
    # only shell totals during projection, so each image is read and FFTed once.
    pool = {} if count > batch_size else None
    if image_batches is not None:
        while image_batches:
            batch, images = image_batches.popleft()
            parts.append(model.prepare(images, batch, noise_pool=pool))
    else:
        preserve_float16 = half_image_transfer(model)
        with nullcontext(stack_reader) if stack_reader is not None else ParticleStackReader(directory) as reader:
            for batch in particle_batches(columns, batch_size):
                parts.append(model.prepare(reader.read(batch, preserve_float16=preserve_float16), batch, noise_pool=pool))
    if len(parts) == 1 and pool is None:
        return parts[0]
    names = ["phase", "basis", "cross", "power", "image_power"]
    for name in ("rejected_fourier_count", "supported_fourier_count", "radial_noise"):
        if getattr(parts[0], name, None) is not None:
            names.append(name)
    joined = {name: torch.cat([getattr(part, name) for part in parts]) for name in names}
    if pool is not None:
        radial_noise = _floored_shell_noise(pool["power"] / pool["count"].clamp_min(1.), pool["training_shells"])
        per_frequency = radial_noise.index_select(0, parts[0].shell_index)
        for name in ("cross", "power", "image_power"):
            joined[name].div_(per_frequency)
        if model.keep_noise_calibration:
            joined["radial_noise"] = radial_noise.expand(count, -1)
    return FitData(**joined,
                   validation=parts[0].validation, shell_index=parts[0].shell_index)


def micrograph_columns(arrays, rows):
    # micrograph_rows returns unique, ascending row indices for each group.
    selector = slice(int(rows[0]), int(rows[-1]) + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
    return {field: array[selector] for field, array in arrays.items()}


def prepare_micrograph_inputs(micrographs, arrays, batch_size, reader, executor, *, preserve_float16=False,
                              max_prefetch_bytes=192 * 1024**2):
    """Yield per-micrograph columns and one bounded read-ahead buffer on CUDA runs."""
    groups = ((key, rows, micrograph_columns(arrays, rows)) for key, rows in micrographs.items())
    if executor is None:
        for key, rows, columns in groups:
            yield key, rows, columns, None
        return

    def read_batches(columns):
        return deque((batch, reader.read(batch, preserve_float16=preserve_float16))
                     for batch in particle_batches(columns, batch_size))

    def submit(group):
        if group is None:
            return None
        columns = group[2]
        height, width = map(int, columns["blob/shape"][0])
        # Budget using float32 so mixed paths and fallback formats fit too.
        if len(columns["uid"]) * height * width * 4 > max_prefetch_bytes:
            return None
        return executor.submit(read_batches, columns)

    current = next(groups, None)
    pending = submit(current)
    while current is not None:
        following = next(groups, None)
        buffers = pending.result() if pending is not None else None
        # A synchronous fallback uses the reader on the consumer thread. Only
        # submit another read once that fallback has finished.
        pending = submit(following) if buffers is not None else None
        yield (*current, buffers)
        if buffers is None:
            pending = submit(following)
        current = following


def write_report(path, report):
    path = path.expanduser()
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", prefix=f".{path.name}.", dir=path.parent,
                                         newline="", encoding="utf-8", delete=False) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def verify_publish(particles, saved, derived):
    import numpy as np

    if len(saved) != len(particles) or set(saved.fields()) != set(particles.fields()).union(derived.fields()):
        raise RuntimeError("Saved particles have unexpected row count or fields")
    if not np.array_equal(saved["uid"], particles["uid"]):
        raise RuntimeError("Saved particle UIDs differ from the input selection or are out of order")
    modified_fields = set(derived.fields())
    for name in saved.fields():
        reference = derived if name in modified_fields else particles
        expected = np.asarray(reference[name])
        actual = np.asarray(saved[name])
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise RuntimeError(f"Saved particle field {name} changed shape or dtype")
        # NumPy's NaN-aware comparison may copy both arrays. Bound its working
        # set even for million-row fields with many per-particle coefficients.
        row_bytes = max(1, expected.nbytes // max(1, len(expected)))
        rows_per_chunk = max(1, (1024**2) // row_bytes)
        components = ((actual.real, expected.real), (actual.imag, expected.imag)) if expected.dtype.kind == "c" else (
            (actual, expected),)
        for values, target in components:
            for start in range(0, len(target), rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                if not np.array_equal(values[rows], target[rows], equal_nan=target.dtype.kind == "f"):
                    raise RuntimeError(f"Saved particle field {name} did not match the expected data")


def finite_mean(values):
    import numpy as np

    valid = np.asarray(values)[np.isfinite(values)]
    return float(valid.mean()) if len(valid) else math.nan


def upload_impact_table(job, shifts, within, arrays, model, scopes, repeatability):
    import numpy as np

    nyquist = 2 * float(np.max(arrays["blob/psize_A"]))
    targets = sorted({max(nyquist, model.max_resolution_A), nyquist, *(d for d in (2.5, 2.2, 1.8) if d >= nyquist)},
                     reverse=True)
    frequency = 1 / np.asarray(targets)
    voltage = arrays["ctf/accel_kv"]
    active = [scope != "fixed" for scope in scopes]
    curves = transfer_curves(shifts, voltage, frequency, defocus_active=active[0], astigmatism_active=active[1])
    centered = {} if within is None else transfer_curves(within, voltage, frequency,
        defocus_active=scopes[0] == "particle", astigmatism_active=scopes[1] == "particle")
    table = []
    for key, curve in curves.items():
        evidence = (repeatability or {}).get(key, {})
        moment = evidence.get("phase_moment_A4")
        ci = evidence.get("phase_moment_CI95_A4")
        for i, d in enumerate(targets):
            scale = 180 * frequency[i]**2
            table.append(dict(parameter=key, resolution_A=d, in_fit_band=model.max_resolution_A <= d <= model.min_resolution_A,
                signed_amplitude=curve[i], modeled_coherent_power_loss=1-curve[i]**2,
                within_micrograph_power_loss=1-centered[key][i]**2 if key in centered else "",
                repeatable_angular_rms_phase_deg="" if moment is None else scale*np.sqrt(max(0.,moment)),
                repeatable_phase_ci_low_deg="" if ci is None else scale*np.sqrt(max(0.,ci[0])),
                repeatable_phase_ci_high_deg="" if ci is None else scale*np.sqrt(max(0.,ci[1])),
                split_micrographs=(repeatability or {}).get("micrographs", 0)))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ctf_resolution_impact.csv"
        write_report(path, table)
        job.upload(path.name, path)


def report_row(micrograph, value, updated, shifts, invalid, edges, siblings, scores):
    import numpy as np

    old_astig = defocus_polar(np.mean(value, axis=0, keepdims=True))[0]
    new_astig = defocus_polar(np.mean(updated, axis=0, keepdims=True))[0]
    astig_change = 2 * np.linalg.norm(shifts[:, 1:], axis=1)
    pairs, linked = sibling_counts(siblings)
    row = {
        "micrograph_uid": micrograph,
        "particles": len(value),
        "neighbors": 0 if edges is None else len(edges[0]),
        "particles_with_spatial_neighbor": 0 if edges is None else len(np.union1d(edges[0], edges[1])),
        "symmetry_sibling_pairs": pairs,
        "particles_with_symmetry_sibling": linked,
        "nonphysical_fits": int(np.count_nonzero(invalid)),
        "defocus_before_A": np.median(value[:, 0]),
        "defocus_after_A": np.median(updated[:, 0]),
        "defocus_delta_median_A": np.median(shifts[:, 0]),
        "defocus_delta_std_A": np.std(shifts[:, 0]),
        "astigmatism_before_A": old_astig[0] - old_astig[1],
        "astigmatism_after_A": new_astig[0] - new_astig[1],
        "astigmatism_peak_to_peak_change_median_A": np.median(astig_change),
        "astigmatism_peak_to_peak_change_p90_A": np.percentile(astig_change, 90),
        "astigmatism_angle_before_deg": math.degrees(old_astig[2]),
        "astigmatism_angle_after_deg": math.degrees(new_astig[2]),
    }
    row.update({name: finite_mean(score) for name, score in scores.items()})
    return row


# Isotropic magnification models. Scale coordinates are 100 * log(diameter ratio).


def _center_isotropic(values, weights, bound):
    """Subtract one offset so the weighted geometric mean is one after clipping."""
    import numpy as np

    out = np.zeros(len(values), dtype=float)
    used = weights > 0
    if not used.any():
        return out
    x = np.asarray(values[used], dtype=float)
    w = weights[used]
    shift = float(np.average(x, weights=w))
    if np.max(np.abs(x - shift)) > bound:
        lo, hi = float(x.min() - bound), float(x.max() + bound)
        for _ in range(55):
            shift = .5 * (lo + hi)
            if np.sum(w * np.clip(x - shift, -bound, bound)) > 0:
                lo = shift
            else:
                hi = shift
    out[used] = np.clip(x - shift, -bound, bound)
    out[np.abs(out) < 1e-12] = 0.
    return out


def _isotropic_support(scores):
    """A missing image, flat profile or wholly nonpositive contrast supplies no scale."""
    import numpy as np

    high = np.max(scores, axis=1)
    low = np.min(scores, axis=1)
    return np.isfinite(high) & np.isfinite(low) & (high > 0) & (high > low + 1e-10)


def _isotropic_peaks(grid, scores):
    """Refine sampled maxima with a local parabola, including one-sided edge fits."""
    import numpy as np

    n, steps = scores.shape
    h = grid[1] - grid[0]
    peak = np.empty(n)
    stiffness = np.empty(n)
    for start in range(0, n, 32768):
        section = slice(start, start + 32768)
        s = scores[section]
        if not np.isfinite(s).all():
            s = np.where(np.isfinite(s).all(axis=1)[:, None], s, 0.)
        i = np.arange(len(s))
        k = np.argmax(s, axis=1)
        j = np.clip(k, 1, steps - 2)
        a, b, c = (s[i, j + d].astype(float) for d in (-1, 0, 1))
        curvature = (b - a) + (b - c)
        dx = np.divide(.5 * (c - a), curvature, out=(k - j).astype(float), where=curvature > 0)
        peak[section] = grid[j] + h * np.clip(dx, -1., 1.)
        # At a monotone boundary local curvature can vanish even though
        # the direction is well supported. Use the one-sided drop as a floor.
        stiffness[section] = np.maximum(curvature, np.maximum(a, c) - b) / h**2
    return np.clip(peak, grid[0], grid[-1]), np.maximum(stiffness, 0.)


def _isotropic_pool(scores, inverse, group_count, *, live=None):
    """Sum usable particle correlations without sorting or expanding the profile matrix."""
    import numpy as np

    if live is None:
        live = _isotropic_support(scores)
    counts = np.bincount(inverse[live], minlength=group_count)
    pooled = np.empty((group_count, scores.shape[1]), dtype=float)
    for j, column in enumerate(scores.T):
        pooled[:, j] = np.bincount(inverse, weights=np.where(live, column, 0.), minlength=group_count)
    return pooled, counts


def _isotropic_shrink(grid, raw, stiffness, weights, folds, prior, diagnostics):
    """Empirical Gaussian shrinkage from two disjoint internal training fits.

    If a and b are independent noisy measurements of a latent log scale, their
    covariance estimates the latent variance and E[(a-b)^2]/4 estimates the
    noise variance of the pooled fit. Local curvature adjusts relative precision.
    The split estimates are bounded and may share systematic errors, so these
    are screening statistics rather than absolute optical uncertainties.
    """
    import math
    import numpy as np

    live = weights > 0
    supported = stiffness[live & (stiffness > 0)]
    typical = float(np.median(supported)) if supported.size else 1.
    relative = np.clip(stiffness / typical, .05, 20.)
    noise2 = signal2 = None
    if folds is not None:
        a, b, paired = folds
        paired = live & paired
        diagnostics["split_units"] = int(paired.sum())
        if paired.sum() >= 2:
            a, b = a[paired], b[paired]
            a = a - a.mean()
            b = b - b.mean()
            covariance = float(np.mean(a * b))
            denom = np.sqrt(np.mean(a*a) * np.mean(b*b))
            if denom > 0:
                diagnostics["split_peak_correlation"] = float(np.clip(covariance / denom, -1., 1.))
            signal2 = max(0., covariance)
            noise2 = float(np.mean(.25 * (a - b)**2 * relative[paired]))
            diagnostics["split_noise_percent"] = math.sqrt(noise2)
            diagnostics["split_signal_percent"] = math.sqrt(signal2)
    if prior == 0:
        return raw
    if noise2 is None:
        if prior == "auto":
            diagnostics["reason"] = "Too few independently supported training profiles to estimate scale variation."
            return np.zeros_like(raw)
        # A single trial step is a conservative fallback for a requested
        # manual width if the two training halves have too little support.
        noise2 = float((grid[1] - grid[0])**2)
        diagnostics["noise_fallback_percent"] = math.sqrt(noise2)
    width = math.sqrt(signal2) if prior == "auto" else prior
    diagnostics["effective_prior_percent"] = width
    if width <= 0:
        diagnostics["reason"] = "The training splits showed no positive covariance of relative scale."
        return np.zeros_like(raw)
    # Remove the common map-scale offset before any precision-dependent
    # shrinkage, so weak and strong images cannot turn that offset into a trend.
    centered = _center_isotropic(raw, weights, grid[-1])
    return centered * (width / np.hypot(width, np.sqrt(noise2 / relative)))**2


def _scale_curve_at(grid, y, at):
    """Cubic Hermite interpolation with one-sided edge slopes. Exact for a parabola."""
    import numpy as np

    h, bound = grid[1] - grid[0], grid[-1]
    middle = len(grid) // 2
    v = np.clip(at, -bound, bound)
    j = np.clip(np.floor(v / h).astype(np.intp) + middle, 0, len(grid) - 2)
    i = np.arange(len(y))
    b, c = y[i, j].astype(float), y[i, j + 1].astype(float)
    a = y[i, np.maximum(j - 1, 0)].astype(float)
    d = y[i, np.minimum(j + 2, len(grid) - 1)].astype(float)
    r = c - b
    db = np.where(j > 0, .5 * (c - a), 1.5 * r - .5 * (d - c))
    dc = np.where(j < len(grid) - 2, .5 * (d - b), 1.5 * r - .5 * (b - a))
    q, w = 3*r - 2*db - dc, db + dc - 2*r
    t = (v - grid[j]) / h
    gain = b - y[:, middle] + t * (db + t * (q + t*w))
    slope = np.where(np.abs(at) <= bound, (db + t * (2*q + 3*t*w)) / h, 0.)
    return gain, slope, -(2*q + 6*t*w) / h**2


def _isotropic_field(grid, profiles, design, weights, diagnostics):
    """Fit a low-dimensional scale field directly to the pooled correlation objective."""
    import numpy as np
    from scipy.optimize import minimize

    scale = np.sqrt(np.average(design**2, axis=0, weights=weights))
    useful = scale > 1e-12
    diagnostics["coefficients"] = [0.] * design.shape[1]
    if not useful.any():
        diagnostics["reason"] = "No variation in the requested magnification predictors."
        return np.zeros(design.shape[1])
    # Whiten just the small design Gram matrix. Drop collinear directions,
    # including those from nearly one-dimensional particle distributions.
    X = design[:, useful] / scale[useful]
    gram = X.T @ (weights[:, None] * X) / weights.sum()
    eig, axes = np.linalg.eigh(gram)
    keep = eig > eig.max() * 1e-9
    transform = axes[:, keep] / np.sqrt(eig[keep])
    X = X @ transform
    diagnostics["design_rank"] = X.shape[1]
    # Fit, then discard, a common map-scale offset. Otherwise variation in
    # image contrast can convert a shared mismatch into a spurious slope.
    X = np.column_stack((np.ones(len(X)), X))
    bound = grid[-1]
    def objective(params):
        total, derivative = 0., np.zeros_like(params)
        for start in range(0, len(X), 32768):
            block = slice(start, start + 32768)
            x = X[block]
            gain, slope, _ = _scale_curve_at(grid, profiles[block], x @ params)
            total += gain.sum()
            derivative += x.T @ slope
        factor = -1e6 / weights.sum()
        return total * factor, derivative * factor

    fit = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                   bounds=[(-bound, bound)] * X.shape[1], options={"maxiter": 35, "ftol": 1e-12})
    coeff = np.zeros(len(scale))
    if np.isfinite(fit.fun) and fit.fun < 0:
        coeff[useful] = (transform @ fit.x[1:]) / scale[useful]
        diagnostics["map_offset_percent"] = float(fit.x[0])
    diagnostics["coefficients"] = coeff.tolist()
    return coeff


def _combined_pool(scores, inverse, usable, minimum):
    """Reject exposures whose usable curves cancel to a flat sum, including roundoff."""
    import numpy as np

    pooled, count = _isotropic_pool(scores, inverse, int(inverse.max()) + 1, live=usable)
    eps = np.finfo(scores.dtype).eps if scores.dtype.kind == "f" else 0.
    ripple = 2. * eps * np.max(np.abs(pooled), axis=1)
    supported = (count >= minimum) & _isotropic_support(pooled) & (np.ptp(pooled, axis=1) > ripple)
    return pooled, count, supported


def _combined_scale_solution(grid, scores, inverse, design, usable, minimum):
    """Jointly maximize training correlations over G offsets and shared slopes.

    The dense part is N by 5 (6 with defocus). Gathering offsets and reducing
    gradients by group avoids forming an N by G design.
    """
    import numpy as np
    from scipy.optimize import minimize

    pooled, count, supported = _combined_pool(scores, inverse, usable, minimum)
    offsets, stiffness = np.zeros(len(count)), np.zeros(len(count))
    coeff = np.zeros(design.shape[1])
    if not supported.any():
        return offsets, stiffness, coeff, supported, 0, 0, True
    use = usable & supported[inverse]
    groups, group = np.unique(inverse[use], return_inverse=True)
    group = group.ravel()
    profiles = scores[use]
    size = count[groups]
    x = design[use]
    # Center again for this split's informative rows. Translate the intercepts
    # back to the same coordinate convention for both splits after fitting.
    means = np.stack([np.bincount(group, weights=v) / size for v in x.T], axis=1)
    x -= means[group]
    eig, axes = np.linalg.eigh((x.T @ x) / len(x))
    keep = eig > max(eig[-1] * 1e-9, 1e-14)
    rank = int(keep.sum())
    # Start at the separate micrograph maxima, then move all parameters together.
    start, strength = _isotropic_peaks(grid, pooled[groups])
    if not rank:
        offsets[groups], stiffness[groups] = start, strength
        return offsets, stiffness, coeff, supported, 0, 0, True
    # Scale the intercepts and whiten the detector basis to give similar
    # curvature per optimizer coordinate, even for very unequal particle counts.
    transform = axes[:, keep] / np.sqrt(eig[keep] * len(size))
    x = x @ transform
    scaling = np.sqrt(size.mean() / size)
    bound = grid[-1]
    limits = np.r_[bound / scaling, np.full(rank, bound * np.sqrt(len(size)))]
    initial = np.r_[start / scaling, np.zeros(rank)]
    penalty = max(float(np.median(strength / size)), 1e-10)
    factor = -1. / (penalty * size.mean())

    def objective(params, *, curvature=False):
        intercept = params[:-rank] * scaling
        total, derivative = 0., np.zeros_like(params)
        for first in range(0, len(x), 65536):
            block = slice(first, first + 65536)
            g, z = group[block], x[block]
            at = intercept[g] + np.einsum("ij,j->i", z, params[-rank:])
            gain, slope, local = _scale_curve_at(grid, profiles[block], at)
            if curvature:
                derivative[:-rank] += np.bincount(g, weights=local, minlength=len(size))
                continue
            # Do not extrapolate correlation beyond the search. A quadratic
            # cost outside the sampled interval pulls saturated trials back.
            excess = at - np.clip(at, -bound, bound)
            total += (gain - .5 * penalty * excess**2).sum()
            slope -= penalty * excess
            derivative[:-rank] += np.bincount(g, weights=slope, minlength=len(size))
            derivative[-rank:] += np.einsum("ij,i->j", z, slope)
        if curvature:
            return np.maximum(derivative[:-rank], 0.)
        derivative[:-rank] *= scaling
        return total * factor, derivative * factor

    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   bounds=np.column_stack((-limits, limits)), options={"maxiter": 45, "ftol": 1e-11, "gtol": 1e-7})
    params = initial
    if np.isfinite(fit.fun) and np.isfinite(fit.x).all() and fit.fun <= objective(initial)[0]:
        params = fit.x
    coeff = transform @ params[-rank:]
    offsets[groups] = scaling * params[:-rank] - means @ coeff
    stiffness[groups] = objective(params, curvature=True)
    return offsets, stiffness, coeff, supported, rank, int(fit.nit), bool(fit.success)


def _combined_isotropic(grid, scores, ids, xy, prior, minimum, folds, info):
    """Fit one scale per micrograph and a shared detector field in log percent."""
    import numpy as np

    xy = np.asarray(xy, dtype=float)
    if xy.shape != (len(ids), 2):
        raise ValueError("Combined scale fitting requires fractional particle X and Y coordinates")
    valid = np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy <= 1)).all(axis=1)
    _, inverse = np.unique(ids, return_inverse=True)
    inverse = inverse.ravel()
    size = np.bincount(inverse, weights=valid.astype(float))
    good = valid & _isotropic_support(scores)
    info.update(coefficient_names=["x", "y", "xx", "xy", "yy"], coefficients=[0.] * 5, design_rank=0,
                supported_particles=0, invalid_xy=int((~valid).sum()),
                applied_particles=0, detector_split_correlation=None,
                detector_rms_percent=0., micrograph_rms_percent=0.)
    u, v = np.where(valid[:, None], xy, .5).T - .5
    design = np.column_stack((u, v, u*u, u*v, v*v))
    # A micrograph intercept represents the mean across its actual pick
    # positions. No detector constant can trade against those offsets.
    for column in design.T:
        mean = np.bincount(inverse, weights=column) / size.clip(min=1)
        column -= mean[inverse]
    raw, stiffness, coeff, supported, rank, nit, success = _combined_scale_solution(
        grid, scores, inverse, design, good, minimum)
    if not supported.any():
        info["reason"] = "No micrograph has enough valid positions and an informative pooled scale profile."
        return np.zeros(len(ids)), info
    live = valid & supported[inverse]
    good &= live
    weights = size * supported
    info.update(supported_units=int(supported.sum()), design_rank=rank, coefficients=coeff.tolist(),
                supported_particles=int(good.sum()), applied_particles=int(live.sum()),
                iterations=nit, converged=success, map_offset_percent=float(np.average(raw, weights=weights)))
    field = design @ coeff
    paired = supported.copy()
    offsets, fields = [], []
    if folds is not None:
        for fold in folds:
            fold = np.asarray(fold)
            est, _, slopes, ok, _, _, _ = _combined_scale_solution(
                grid, fold, inverse, design, good & _isotropic_support(fold), minimum)
            paired &= ok
            offsets.append(est)
            fields.append(design @ slopes)
        rows = live & paired[inverse]
        if rows.any():
            a, b = (z[rows] for z in fields)
            info["detector_split_rms_difference_percent"] = float(np.sqrt(np.mean((a-b)**2)))
            if min(a.std(), b.std()) > 1e-10:
                info["detector_split_correlation"] = float(np.corrcoef(a, b)[0, 1])
    restrained = _isotropic_shrink(grid, raw, stiffness, weights,
                                  (*offsets, paired) if folds is not None else None, prior, info)
    if "reason" in info:
        info["micrograph_restraint_note"] = info.pop("reason")
    fitted = _center_isotropic(restrained[inverse] + field, live.astype(float), grid[-1])
    applied = fitted[live]
    # Recompute the actual components after clipping and centering.
    avg = np.bincount(inverse, weights=fitted) / size.clip(min=1)
    shared = avg[inverse[live]]
    info.update(raw_at_bound_fraction=float(np.mean(np.abs(raw[inverse[live]] + field[live]) >= grid[-1] - 1e-8)),
                at_bound_fraction=float(np.mean(np.abs(applied) >= grid[-1] - 1e-8)),
                rms_percent=float(np.sqrt(np.mean(fitted**2))),
                micrograph_rms_percent=float(np.sqrt(np.sum(shared**2) / len(ids))),
                detector_rms_percent=float(np.sqrt(np.sum((applied - shared)**2) / len(ids))))
    return fitted, info


def detector_path_group(value, source):
    """Return a recorded square label, or None when the path has no square."""
    import re

    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    path = str(value).strip().removeprefix(">").replace("\\", "/")
    folder, _, name = path.rpartition("/")
    # Motion correction may prepend one or more padded CryoSPARC UIDs.
    name = re.sub(r"^(?:[0-9]{15,21}_)+", "", name)
    if source == "leginon":
        match = re.match(r"(.+?_[0-9]+sq)(?=[_.-]|$)", name, re.I)
        return match[1] if match else None
    if source != "epu":
        raise ValueError("Select leginon or epu for acquisition groups from filenames")
    # A FoilHole or Data ID is not a square ID. Retain session context when present.
    path = folder + "/" + name
    hits = list(re.finditer(r"(?<![a-z0-9])GridSquare_([0-9]+)(?![a-z0-9])", path, re.I))
    if not hits:
        return None
    if len({m[1] for m in hits}) != 1:
        raise ValueError("Conflicting GridSquare IDs in one EPU path. Use a micrograph UID CSV.")
    prefix = path[:hits[0].start()].rstrip("/._-")
    prefix = re.sub(r"(?i)(?:^|[/_])FoilHole_[^/]*$", "", prefix)
    prefix = re.sub(r"(?i)(?:^|/)Images-Disc[0-9]+$", "", prefix)
    return (prefix + "/" if prefix else "") + "GridSquare_" + hits[0][1]


def _detector_group_csv(path):
    """Read UIDs as decimal text, preserving all 64 bits and rejecting duplicates."""
    import csv
    from pathlib import Path

    if path is None:
        raise ValueError("Acquisition groups require a CSV with micrograph_uid,group columns")
    labels = {}
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = [k.strip() for k in next(reader, [])]
        if any(header.count(k) != 1 for k in ("micrograph_uid", "group")):
            raise ValueError("Expected one micrograph_uid and one group column in the acquisition CSV")
        idx, col = header.index("micrograph_uid"), header.index("group")
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Wrong column count on acquisition CSV line {reader.line_num}")
            raw, label = row[idx].strip(), row[col].strip()
            if not raw.isascii() or not raw.isdecimal() or not 0 < int(raw) < 2**64:
                raise ValueError(f"Expected an exact positive uint64 micrograph_uid on CSV line {reader.line_num}")
            key = int(raw)
            if key in labels:
                raise ValueError(f"Duplicate micrograph_uid {key} on CSV line {reader.line_num}")
            if not label or not label.isprintable():
                raise ValueError(f"Expected a nonempty printable group on CSV line {reader.line_num}")
            labels[key] = label
    return labels


def detector_acquisition_groups(particles, micrographs, source, group_csv=None):
    """Assign one group per micrograph. Missing square labels get the common field only."""
    import numpy as np

    if source not in ("none", "leginon", "epu", "exposure", "csv"):
        raise ValueError(f"Unknown detector acquisition group source {source!r}")
    labels = dict.fromkeys(map(int, micrographs))
    extra = 0
    if source == "csv":
        table = _detector_group_csv(group_csv)
        missing = labels.keys() - table.keys()
        if missing:
            raise ValueError(f"Acquisition CSV is missing {len(missing):,} selected micrographs "
                             f"(example UID {min(missing)})")
        extra = len(table) - len(labels)
        labels = {key: table[key] for key in labels}
    elif source != "none":
        field = "ctf/exp_group_id" if source == "exposure" else "location/micrograph_path"
        fields = particles.fields() if hasattr(particles, "fields") else particles.keys()
        if field not in fields:
            raise ValueError(f"{source} grouping requires {field}. Supply a micrograph UID CSV instead.")
        data = np.asarray(particles[field])
        if data.ndim != 1 or (source == "exposure" and data.dtype.kind not in "iu"):
            raise ValueError(f"Expected one {'integer ' if source == 'exposure' else ''}{field} per particle")
        for key, rows in micrographs.items():
            value = data[rows[0]]
            if not np.all(data[rows] == value):
                raise ValueError(f"Conflicting {field} values on micrograph {key}")
            labels[int(key)] = str(int(value)) if source == "exposure" else detector_path_group(value, source)
    assigned = {k: v for k, v in labels.items() if v is not None}
    distinct = sorted(set(assigned.values()))
    if source != "none" and len(distinct) < 2:
        raise ValueError(f"{source} grouping found {len(distinct)} distinct groups on "
                         f"{len(assigned):,}/{len(labels):,} micrographs. Use a micrograph UID CSV "
                         "or disable acquisition offsets.")
    if assigned and len(distinct) == len(assigned):
        raise ValueError("Each matched micrograph has its own group. Use combined for per-micrograph offsets.")
    n = sum(len(rows) for rows in micrographs.values())
    used = sum(len(micrographs[key]) for key in assigned)
    info = dict(source=source, groups=len(distinct), assigned_micrographs=len(assigned),
                unassigned_micrographs=len(labels)-len(assigned), assigned_particles=used,
                unassigned_particles=n-used, examples=distinct[:3], extra_csv_rows=extra)
    return labels, info


def _movie_group_paths(movies, micrographs, directory, source):
    """Match movie paths to picks by exact UID. Import symlinks may retain EPU directories."""
    import os
    import numpy as np

    ids = np.asarray(movies["uid"])
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids <= 0):
        raise ValueError("Movie UIDs must be positive integers")
    if np.shape(movies["movie_blob/path"]) != ids.shape:
        raise ValueError("Expected one movie path per movie UID")
    lookup = {}
    for key, path in zip(ids, movies["movie_blob/path"]):
        if int(key) in lookup:
            raise ValueError(f"Duplicate movie UID {key}")
        lookup[int(key)] = path
    result = np.empty(sum(map(len, micrographs.values())), dtype=object)
    for key, rows in micrographs.items():
        if key not in lookup:
            raise ValueError(f"Movie output does not cover micrograph UID {key}. Use a UID-to-group CSV.")
        value = lookup[key]
        if source == "epu" and value and detector_path_group(value, source) is None:
            # Read the link itself. Archived movie data may be offline.
            path = project_path(directory, value)
            if path.is_symlink():
                target = os.readlink(path)
                value = str(Path(os.path.normpath(path.parent / target)))
        result[rows] = value
    return {"location/micrograph_path": result}


def prepare_detector_groups(args, particles, micrographs, directory, *, movies=None, job=None):
    data = particles if movies is None else _movie_group_paths(movies, micrographs, directory, args.acquisition_groups)
    labels, summary = detector_acquisition_groups(data, micrographs, args.acquisition_groups, args.acquisition_csv)
    if args.acquisition_groups != "none":
        counts = Counter(label for label in labels.values() if label is not None)
        if sum(n >= 2 for n in counts.values()) < 2:
            raise ValueError("Acquisition offsets need at least two groups with two or more micrographs each. "
                             "Check group IDs, increase the sample or disable acquisition offsets.")
        print_progress(f"Acquisition groups ({args.acquisition_groups}) — {summary['groups']:,} groups on "
                       f"{summary['assigned_micrographs']:,}/{len(labels):,} micrographs. "
                       f"{summary['unassigned_particles']:,} particles without a group use the common field only.", job)
        print_progress("Example groups — " + ", ".join(summary["examples"]), job)
    if args.acquisition_movies:
        summary["movie_source"] = args.acquisition_movies
    return labels, summary


def _detector_isotropic(grid, scores, ids, xy, defocus_A, labels, include_defocus, folds, info):
    """One globally centered field. Intercepts differ only by explicit acquisition group."""
    import numpy as np

    xy = np.asarray(xy, dtype=float)
    if xy.shape != (len(ids), 2):
        raise ValueError("Shared detector fitting requires X and Y coordinates")
    valid = np.isfinite(xy).all(1) & ((xy >= 0) & (xy <= 1)).all(1)
    if not valid.any():
        raise ValueError("No valid fractional detector coordinates")
    keys, inverse, size = np.unique(ids, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    u, v = np.where(valid[:, None], xy, .5).T - .5
    terms = [u, v, u*u, u*v, v*v]
    names = ["x", "y", "xx", "xy", "yy"]
    if include_defocus:
        df = np.asarray(defocus_A, dtype=float)
        if df.shape != ids.shape or not np.isfinite(df).all():
            raise ValueError("Detector defocus trend requires finite incoming defoci")
        terms.append((np.bincount(inverse, weights=df) / size / 1e4)[inverse])
        names.append("mean_defocus_um")
    X = np.column_stack(terms)
    center = X[valid].mean(axis=0)
    X -= center
    labels = {} if labels is None else labels
    levels = sorted({labels.get(int(key)) for key in keys if labels.get(int(key)) is not None})
    codes = {name: index for index, name in enumerate(levels)}
    group = np.array([codes.get(labels.get(int(key)), -1) for key in keys])
    mapped = group[inverse]
    # Fit only groups with signal from at least two distinct exposures. Unknown
    # or unsupported groups get zero offset, never a shared 'missing' group.
    def solve(s):
        usable = valid & _isotropic_support(s)
        observed = np.bincount(inverse[usable], minlength=len(keys)) > 0
        usable_levels = np.bincount(group[observed & (group >= 0)], minlength=len(levels)) >= 2
        fit_groups = np.flatnonzero(usable_levels)
        grouped = len(fit_groups) >= 2
        use = usable & np.isin(mapped, fit_groups) if grouped else usable
        offsets = np.zeros(len(levels))
        supported = np.zeros(len(levels), dtype=bool)
        if not use.any():
            return np.zeros(X.shape[1]), offsets, supported, 0, 0, False, 0., 0
        idx = np.searchsorted(fit_groups, mapped[use]) if grouped else np.zeros(use.sum(), dtype=int)
        raw, _, beta, active, rank, nit, success = _combined_scale_solution(
            grid, s[use], idx, X[use], np.ones(len(idx), dtype=bool), 1)
        weights = np.bincount(idx) * active
        nuisance = float(np.average(raw, weights=weights)) if weights.sum() else 0.
        if grouped and active.sum() >= 2:
            supported[fit_groups[active]] = True
            offsets[supported] = raw[active] - nuisance
        return beta, offsets, supported, rank, nit, success, nuisance, int(weights.sum())

    beta, offsets, supported, rank, nit, success, nuisance, nfit = solve(scores)
    detector = X[:, :5] @ beta[:5]
    focus = X[:, 5] * beta[5] if include_defocus else np.zeros(len(ids))
    by_group = np.r_[offsets, 0.][mapped]
    prediction = detector + focus + by_group
    centered = prediction - prediction[valid].mean()
    pct = _center_isotropic(prediction, valid.astype(float), grid[-1])
    info.update(detector_defocus=bool(include_defocus), coefficient_names=names, coefficients=beta.tolist(),
                feature_means=center.tolist(), design_rank=rank, iterations=nit, converged=success,
                map_offset_percent=nuisance, supported_units=int(nfit), supported_particles=int(nfit),
                applied_particles=int(valid.sum()), invalid_xy=int((~valid).sum()),
                acquisition_groups=len(levels), groups_fitted=int(supported.sum()),
                group_offsets_percent=dict(zip(levels, offsets.tolist())),
                group_supported=dict(zip(levels, supported.tolist())),
                detector_rms_percent=float(detector[valid].std()), defocus_rms_percent=float(focus[valid].std()),
                group_rms_percent=float(by_group[valid].std()), detector_split_correlation=None,
                rms_percent=float(pct.std()), raw_at_bound_fraction=float((abs(centered[valid]) >= grid[-1]-1e-8).mean()),
                at_bound_fraction=float((abs(pct[valid]) >= grid[-1]-1e-8).mean()))
    if not nfit:
        info["reason"] = "No informative detector scale profiles. Retained unit scales."
    if folds is not None:
        a, b = (solve(s) for s in folds)
        aa, bb = (X[valid, :5] @ z[0][:5] for z in (a, b))
        if min(aa.std(), bb.std()) > 1e-10:
            info["detector_split_correlation"] = float(np.corrcoef(aa, bb)[0, 1])
        info["detector_split_rms_difference_percent"] = float(np.sqrt(np.mean((aa-bb)**2)))
        if include_defocus:
            info["defocus_slopes_split"] = [float(z[0][5]) for z in (a, b)]
        common = a[2] & b[2]
        info["group_split_percent"] = {k: [float(a[1][i]), float(b[1][i])]
                                       for i, k in enumerate(levels) if common[i]}
    return pct, info


def _scale_limit_policy(grid, values, eligible, policy, *, raw=None):
    """Freeze censored estimates at unit scale, also after re-centering the retained rows."""
    import numpy as np

    if policy not in ("apply", "keep-input"):
        raise ValueError("Unknown scale limit policy")
    bound = grid[-1]
    allowed = np.asarray(eligible, dtype=bool)
    hit = allowed & (np.abs(values) >= bound - 1e-8)
    if raw is not None:
        hit |= allowed & (np.abs(raw) >= bound - 1e-8)
    if policy == "apply" or not hit.any():
        return values, hit
    retained = allowed & ~hit
    result = np.zeros_like(values)
    while retained.any():
        x = values[retained]
        x = x - x.mean()
        boundary = np.abs(x) >= bound - 1e-8
        if not boundary.any():
            result[retained] = x
            break
        rows = np.flatnonzero(retained)[boundary]
        hit[rows] = True
        retained[rows] = False
    return result, hit


def fit_isotropic_profiles(grid, training, micrograph_ids, defocus_A, xy, mode, prior_percent,
                           *, min_particles=2, training_folds=None, acquisition_labels=None,
                           detector_defocus=False, limit_policy="apply", limit_mask=None):
    """Return relative 100*log(m) by input row plus compact JSON-safe diagnostics.

    The grid is symmetric and uniformly spaced, with zero at its middle. The
    two optional fold profiles use disjoint subsets of the training frequencies.
    The outer assessment profiles are never passed into this function.
    """
    import numpy as np

    grid = np.asarray(grid, dtype=float)
    scores = np.asarray(training)
    ids = np.asarray(micrograph_ids)
    if (grid.ndim != 1 or len(grid) < 3 or len(grid) % 2 != 1 or not np.isfinite(grid).all()
            or grid[-1] <= 0 or np.any(np.diff(grid) <= 0)
            or not np.allclose(grid, np.linspace(-grid[-1], grid[-1], len(grid)),
                                               atol=1e-9, rtol=1e-6)):
        raise ValueError("Isotropic scale needs a symmetric uniform grid with a central zero")
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or scores.shape != (len(ids), len(grid)) or scores.dtype.kind not in "fiu"):
        raise ValueError("Isotropic profiles require one curve and an integer micrograph UID per particle")
    if mode not in ("defocus", "position", "micrograph", "particle", "combined", "detector"):
        raise ValueError("Unknown isotropic magnification mode")
    if limit_policy not in ("apply", "keep-input"):
        raise ValueError("Unknown scale limit policy")
    if limit_mask is not None:
        if not isinstance(limit_mask, np.ndarray) or limit_mask.dtype.kind != "b" or limit_mask.shape != ids.shape:
            raise ValueError("Expected a boolean limit mask with one entry per particle")
        limit_mask.fill(False)
    if not isinstance(min_particles, (int, np.integer)) or min_particles < 1:
        raise ValueError("Isotropic magnification requires a positive minimum particle count")
    if prior_percent != "auto":
        prior_percent = float(prior_percent)
        if not np.isfinite(prior_percent) or prior_percent < 0:
            raise ValueError("Isotropic scale prior width must be nonnegative or auto")
    if training_folds is not None:
        if len(training_folds) != 2 or any(np.shape(f) != scores.shape for f in training_folds):
            raise ValueError("Isotropic training folds must have shape (2, particles, trials)")
    good = _isotropic_support(scores)
    diagnostics = dict(mode=mode, supported_particles=int(good.sum()), supported_units=0,
                       prior_percent=prior_percent, effective_prior_percent=None, split_peak_correlation=None,
                       split_noise_percent=None, raw_at_bound_fraction=0., at_bound_fraction=0.,
                       rms_percent=0., coefficients=[], coefficient_names=[])
    diagnostics.update(limit_policy=limit_policy, limit_hits=0, limit_kept_input=0)
    def finish(values, eligible, peaks=None):
        applied, hit = _scale_limit_policy(grid, values, eligible, limit_policy, raw=peaks)
        if limit_mask is not None:
            limit_mask[:] = hit
        diagnostics["limit_hits"] = int(hit.sum())
        if limit_policy == "keep-input" and hit.any():
            diagnostics.update(limit_kept_input=int(hit.sum()), at_bound_fraction=0.,
                               rms_percent=float(np.sqrt(np.mean(applied**2))))
            if mode == "combined":
                # Use the same denominator as the plot, including the rows restored to unit scale.
                sizes = np.bincount(idx, weights=eligible)
                means = np.bincount(idx, weights=applied) / sizes.clip(min=1)
                shared = means[idx[eligible]]
                diagnostics.update(micrograph_rms_percent=float(np.linalg.norm(shared) / np.sqrt(len(ids))),
                                   detector_rms_percent=float(np.linalg.norm(applied[eligible] - shared) /
                                                              np.sqrt(len(ids))))
        return applied, diagnostics
    if mode in ("combined", "detector"):
        if mode == "detector":
            fitted, diagnostics = _detector_isotropic(grid, scores, ids, xy, defocus_A, acquisition_labels,
                                                       detector_defocus, training_folds, diagnostics)
        else:
            fitted, diagnostics = _combined_isotropic(grid, scores, ids, xy, prior_percent, min_particles,
                                                      training_folds, diagnostics)
        valid = np.isfinite(xy).all(1) & ((np.asarray(xy) >= 0) & (np.asarray(xy) <= 1)).all(1)
        if mode == "combined" and limit_policy == "keep-input":
            idx = np.unique(ids, return_inverse=True)[1].ravel()
            valid &= _combined_pool(scores, idx, valid & good, min_particles)[2][idx]
        return finish(fitted, valid)
    result = np.zeros(len(ids))
    if not good.any():
        diagnostics["reason"] = "No informative isotropic scale profiles."
        return result, diagnostics

    inverse = None
    if mode == "particle":
        unit_scores = scores
        weights = good.astype(float)
    else:
        _, inverse, sizes = np.unique(ids, return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        if mode == "position":
            xy = np.asarray(xy, dtype=float)
            if xy.shape != (len(ids), 2):
                raise ValueError("Detector scale fitting requires fractional particle X and Y coordinates")
            valid_xy = np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy <= 1)).all(axis=1)
            good &= valid_xy
            enough = np.bincount(inverse[good], minlength=len(sizes)) >= min_particles
            live = valid_xy & enough[inverse]
            weights = live.astype(float)
            unit_scores = scores
        else:
            unit_scores, count = _isotropic_pool(scores, inverse, len(sizes))
            weights = np.where((count >= min_particles) & _isotropic_support(unit_scores), sizes, 0.)
    live = weights > 0
    diagnostics["supported_units"] = int(live.sum())
    if live.sum() < 2:
        diagnostics["reason"] = "Relative scale requires at least two supported units."
        return result, diagnostics

    if mode in ("particle", "micrograph"):
        raw, stiffness = _isotropic_peaks(grid, unit_scores)
        paired = live.copy()
        peaks = []
        if training_folds is not None:
            for fold in training_folds:
                sub = np.asarray(fold)
                if mode == "micrograph":
                    sub, count = _isotropic_pool(sub, inverse, len(weights))
                    paired &= count >= min_particles
                paired &= _isotropic_support(sub)
                peaks.append(_isotropic_peaks(grid, sub)[0])
        diagnostics["raw_at_bound_fraction"] = float(np.mean(np.abs(raw[live]) >= grid[-1] - 1e-8))
        shifts = _isotropic_shrink(grid, raw, stiffness, weights, (*peaks, paired) if peaks else None,
                                   prior_percent, diagnostics)
    else:
        if mode == "defocus":
            df = np.asarray(defocus_A, dtype=float)
            if df.shape != ids.shape or not np.isfinite(df).all():
                raise ValueError("The defocus model needs one finite mean defocus per particle")
            focus = np.bincount(inverse, weights=df) / sizes / 1e4
            design = (focus - np.average(focus, weights=weights))[:, None]
            diagnostics["coefficient_names"] = ["percent_per_um"]
            profiles = unit_scores[live]
            rows = live
        else:
            u, v = np.where(valid_xy[:, None], xy, .5).T - .5
            design = np.column_stack((u, v, u*u, u*v, v*v))
            population = np.bincount(inverse[live], minlength=len(sizes)).clip(min=1)
            for column in design.T:
                means = np.bincount(inverse[live], weights=column[live], minlength=len(sizes)) / population
                column -= means[inverse]
            diagnostics["coefficient_names"] = ["x", "y", "xx", "xy", "yy"]
            rows = live & good
            profiles = unit_scores[rows]
        # Apply the fitted field to supported groups, even to individual
        # blank images whose positions did not contribute to the fit.
        coeff = _isotropic_field(grid, profiles, design[rows], weights[rows], diagnostics)
        shifts = design @ coeff
        diagnostics["raw_at_bound_fraction"] = float(np.mean(np.abs(shifts[live]) >= grid[-1] - 1e-8))
    fitted = _center_isotropic(shifts, weights, grid[-1])
    result = fitted[inverse] if mode in ("micrograph", "defocus") else fitted
    diagnostics["rms_percent"] = float(np.sqrt(np.mean(result**2)))
    diagnostics["at_bound_fraction"] = float(np.mean(np.abs(fitted[live]) >= grid[-1] - 1e-8))
    if mode in ("micrograph", "defocus"):
        return finish(result, live[inverse], raw[inverse] if mode == "micrograph" else None)
    return finish(result, live, raw if mode == "particle" else None)


def _edge_noise_stats(image):
    """Estimate background location, scale and two lag-one correlations from the rim."""
    import numpy as np

    n = image.shape[0]
    width = max(1, min(16, n // 16))
    # Sample complete scan lines so neighboring pairs stay adjacent. Limit
    # median work for large stacks. The center never contributes to the fit.
    stride = max(1, (n * width + 4095) // 4096)
    rim = np.stack((image[:width:stride], image[::-1][:width:stride],
                    image.T[:width:stride], image.T[::-1][:width:stride])).astype(np.float64)
    median = np.median(rim)
    scale = 1.4826 * np.median(np.abs(rim - median))
    if scale == 0:
        return float(median), 0., 0., 0.
    # Reject isolated large contaminants, including their incident pairs.
    good = np.abs(rim - median) <= 4. * scale
    clean = rim[good]
    mean = clean.mean()
    sigma = clean.std()
    if sigma == 0:
        return float(mean), 0., 0., 0.
    z = np.where(good, (rim - mean) / sigma, 0.)
    counts = (good[..., 1:] & good[..., :-1]).reshape(2, -1).sum(axis=1)
    cross = (z[..., 1:] * z[..., :-1]).reshape(2, -1).sum(axis=1)
    # Avoid fitting random fluctuations on white backgrounds or tiny boxes.
    rho = np.where((counts >= 32) & (np.abs(cross) > 2 * np.sqrt(counts)),
                   cross / np.maximum(1, counts), 0.).clip(-.8, .8)
    return float(mean), float(sigma), float(rho[0]), float(rho[1])


def _extend_isotropic_box(image, target, pad, uid, seed):
    """Continue a separable Gaussian background into the missing sinc samples."""
    import numpy as np
    from scipy.signal import lfilter

    mean, sigma, rho_x, rho_y = _edge_noise_stats(image)
    if sigma == 0.:
        target.fill(mean)
        target[pad:-pad, pad:-pad] = image
        return
    target[pad:-pad, pad:-pad] = image
    # Use both words of a CryoSPARC UID. Stack order and batch size must
    # never determine the random sequence assigned to a particle.
    rng = np.random.default_rng([uid & 0xffffffff, uid >> 32, seed])

    def sides(view, along, across):
        # Draw pairs of strips in order from the original boundary outward.
        # Each line starts with stationary variance along its long axis.
        z = rng.standard_normal((2, pad, view.shape[1]), dtype=np.float32)
        if along:
            gain = np.float32(math.sqrt(1 - along**2))
            z[..., 0] /= gain
            z = lfilter(np.array([gain], np.float32), np.array([1., -along], np.float32), z)
        z *= np.float32(sigma * math.sqrt(1 - across**2))
        if across:
            # Condition only on the adjacent edge, limiting bright outliers.
            # Independent innovations preserve variance as the edge influence decays.
            edge = np.stack((view[pad], view[-pad-1])) - np.float32(mean)
            z[:, 0] += np.float32(across) * np.clip(edge, -4*sigma, 4*sigma)
            for k in range(1, pad):
                z[:, k] += np.float32(across) * z[:, k-1]
        z += np.float32(mean)
        view[:pad] = z[0, ::-1]
        view[-pad:] = z[1]

    sides(target[:, pad:-pad], rho_x, rho_y)
    sides(target.T, rho_y, rho_x)  # includes the corners


def _isotropic_padding_inputs(x, m, padding, uids, seed):
    import numpy as np

    if padding not in ("matched", "zero"):
        raise ValueError("Isotropic padding must be matched or zero")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Use a nonnegative integer padding seed")
    ids = np.arange(len(x), dtype=np.uint64) if uids is None else np.asarray(uids)
    if ids.shape != (len(x),) or ids.dtype.kind not in "iu" or (ids < 0).any():
        raise ValueError("Expected one unsigned particle UID per image for noise padding")
    widths = np.zeros(len(x), dtype=np.intp)
    if padding == "matched":
        # The most distant tap lies up to 20 pixels beyond the outer
        # sample center. A separate width per UID keeps draws batch invariant.
        if (m > 2.).any():
            raise ValueError("Matched padding requires magnifications at most 2")
        widths[m != 1] = 20 + np.ceil(np.maximum(0., m[m != 1] - 1.) * (x.shape[-1] // 2)).astype(np.intp)
    return ids, widths


def _isotropic_torch(images, magnifications, device, *, padding=DEFAULT_ISOTROPIC_PADDING, uids=None, seed=0):
    """Apply the same centered Kaiser-sinc operator as the CPU path on both axes."""
    import numpy as np
    import torch

    n = images.shape[-1]
    magnifications = np.asarray(magnifications, dtype=np.float64)
    ids, widths = _isotropic_padding_inputs(images, magnifications, padding, uids, seed)
    pad = int(widths.max(initial=0))
    if pad:
        source = np.zeros((len(images), n + 2*pad, n + 2*pad), np.float32)
        for i, width in enumerate(widths):
            if width:
                box = slice(pad-width, pad+n+width)
                _extend_isotropic_box(images[i], source[i, box, box], width, int(ids[i]), int(seed))
            else:
                source[i, pad:pad+n, pad:pad+n] = images[i]
    else:
        source = images
    with torch.no_grad():
        x = torch.as_tensor(source, dtype=torch.float32, device=device)
        row = torch.arange(n, device=device)
        taps = torch.arange(-19, 21, device=device)
        # Form the small displacement before rounding to float32. Adding a
        # fractional displacement to a large pixel coordinate loses precision.
        dm = torch.as_tensor(magnifications - 1., dtype=x.dtype, device=device)[:, None]
        delta = dm * (row - n // 2)
        base = delta.floor()
        col = (row + base.long())[:, :, None] + taps + pad
        d = (delta - base)[:, :, None] - taps
        w = torch.special.i0(9 * (1 - (d / 20).square()).clamp_min_(0).sqrt_())
        w *= torch.sinc(d / (1 + dm.clamp_min(0))[:, :, None])
        w /= w.sum(dim=2, keepdim=True)
        w.masked_fill_((col < 0) | (col >= x.shape[-1]), 0)
        kernel = x.new_zeros((len(images), n, x.shape[-1])).scatter_add_(2, col.clamp_(0, x.shape[-1]-1), w)
        y = torch.bmm(kernel, torch.bmm(x, kernel.transpose(1, 2)))
        return y.cpu().numpy()


def resample_isotropic(images, magnifications, device="cpu", *, padding=DEFAULT_ISOTROPIC_PADDING, uids=None, seed=0):
    """Undo image enlargement m by sampling x[N//2 + m * (u - N//2)].

    A 40-tap Kaiser-windowed sinc (beta 9) narrows the passband on reduction.
    The default fills off-box taps with background noise before filtering.
    Supply particle UIDs for reproducible draws across batches. Without UIDs
    this low-level helper uses row indices. Zero extension is also available.
    The input and output have the same nominal pixel size and box dimensions.
    """
    import numpy as np

    x = np.asarray(images, dtype=np.float32)
    m = np.asarray(magnifications, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != x.shape[2] or x.shape[1] < 4:
        raise ValueError("Expected a batch of square particle images")
    if m.shape != (len(x),) or not np.isfinite(m).all() or (m <= 0).any():
        raise ValueError("Expected one finite positive magnification per particle")
    if not np.isfinite(x).all():
        raise ValueError("Input particle pixels must be finite")
    ids, widths = _isotropic_padding_inputs(x, m, padding, uids, seed)
    changed = m != 1
    if not changed.any():
        return x.copy()
    if str(device).split(":")[0] == "cuda":
        out = _isotropic_torch(x, m, device, padding=padding, uids=ids, seed=seed)
        out[~changed] = x[~changed]
        return out

    from scipy.sparse import csr_matrix

    out = x.copy()
    n = x.shape[-1]
    row = np.arange(n)
    last = None
    for i in np.flatnonzero(changed):
        pad = int(widths[i])
        extended = n + 2*pad
        if m[i] != last:
            position = n // 2 + m[i] * (row - n // 2)
            col = np.floor(position).astype(np.int64)[:, None] + np.arange(-19, 21)
            d = position[:, None] - col
            w = np.i0(9 * np.sqrt(np.maximum(0, 1 - (d / 20) ** 2)))
            w *= np.sinc(d / max(1., m[i]))
            w /= w.sum(axis=1, keepdims=True)
            col += pad
            valid = (col >= 0) & (col < extended)
            rows = np.broadcast_to(row[:, None], col.shape)
            kernel = csr_matrix((w[valid].astype(np.float32), (rows[valid], col[valid])), shape=(n, extended))
            last = m[i]
        if pad:
            source = np.empty((extended, extended), np.float32)
            _extend_isotropic_box(x[i], source, pad, int(ids[i]), int(seed))
        else:
            source = x[i]
        out[i] = (kernel @ (kernel @ source).T).T
    return out


def _isotropic_output_dir(directory, uid):
    if not isinstance(uid, str) or not uid.startswith("J") or not uid[1:].isdigit():
        raise ValueError("Invalid External job UID for stack output")
    job_dir = Path(directory).resolve() / uid
    if not job_dir.is_dir():
        raise ValueError(f"Expected an accessible External job directory at {job_dir}")
    return job_dir


def check_isotropic_storage(particles, directory, job, precision):
    """Check the minimum space and staging permissions before loading any reference."""
    import shutil
    import mrcfile
    import numpy as np

    job_dir = _isotropic_output_dir(directory, job.uid)
    if (job_dir / "isotropic_particles").exists():
        raise FileExistsError(f"Corrected stacks already exist in {job_dir}")
    shapes = np.asarray(particles["blob/shape"])
    if (shapes.shape != (len(particles), 2) or shapes.dtype.kind not in "iu" or (shapes < 4).any()
            or (shapes[:, 0] != shapes[:, 1]).any()):
        raise ValueError("Isotropic magnification requires square particle boxes")
    dtype = np.dtype(precision)
    if precision == "float16":
        try:
            if mrcfile.utils.mode_from_dtype(dtype) != 12:
                raise ValueError("Unexpected floating point mode")
        except (AttributeError, ValueError, TypeError) as exc:
            raise ValueError("Writing float16 requires an mrcfile version supporting MRC mode 12") from exc
    payload = int(np.sum(shapes[:, 0].astype(np.uint64)**2)) * dtype.itemsize
    free = shutil.disk_usage(job_dir).free
    job.log(f"New {precision} stacks require approximately {payload/1024**3:,.2f} GiB. "
            f"{free/1024**3:,.2f} GiB available.")
    if payload > free:
        raise OSError(f"Insufficient space in {job_dir} for {len(particles):,} corrected particles")
    with tempfile.TemporaryFile(dir=job_dir):
        pass


def write_isotropic_stacks(particles, derived, magnifications, directory, job, *, device="cpu",
                           batch_size=24, precision=DEFAULT_ISOTROPIC_PRECISION, stack_reader=None,
                           padding=DEFAULT_ISOTROPIC_PADDING, seed=0):
    """Write project-local MRC stacks and update a private copy of the output slots.

    The caller handles CTF frame conversion. Alignments keep their original
    units, so their shifts, including any 2D shifts, shrink by the same factor
    as the image. Source image paths, signs and pixel sizes remain untouched.
    """
    import shutil
    import mrcfile
    import numpy as np

    m = np.asarray(magnifications, dtype=np.float64)
    n = len(particles)
    if not n or m.shape != (n,) or not np.isfinite(m).all() or (m <= 0).any():
        raise ValueError("Expected one finite positive magnification per particle")
    if precision not in ("float16", "float32") or batch_size < 1:
        raise ValueError("Use float16 or float32 output and a positive batch size")
    if padding not in ("matched", "zero"):
        raise ValueError("Isotropic padding must be matched or zero")
    uids = np.asarray(particles["uid"])
    if not np.array_equal(derived["uid"], particles["uid"]):
        raise ValueError("Isotropic output must preserve input particle UID order")
    dtype = np.dtype(precision)
    source = {key: np.asarray(particles[key]) for key in ("blob/path", "blob/idx", "blob/shape")}
    shapes = source["blob/shape"]
    idx = source["blob/idx"]
    px = np.asarray(particles["blob/psize_A"])
    if (shapes.shape != (n, 2) or shapes.dtype.kind not in "iu" or (shapes < 4).any()
            or (shapes[:, 0] != shapes[:, 1]).any() or px.shape != (n,)
            or not np.isfinite(px).all() or (px <= 0).any() or idx.dtype.kind not in "iu"):
        raise ValueError("Isotropic resampling needs square particle boxes, positive pixel sizes and integer indices")
    updates = {"blob/path": np.empty(n, object), "blob/idx": np.empty_like(idx)}
    fields = set(particles.fields())
    for key in ("alignments3D/shift", "alignments2D/shift"):
        if key in fields:
            shifts = np.asarray(particles[key])
            if shifts.ndim != 2 or shifts.shape != (n, 2) or shifts.dtype.kind != "f":
                raise ValueError(f"Expected one pair of coordinates per particle in {key}")
            updates[key] = (shifts / m[:, None]).astype(shifts.dtype)
    for key in ("blob/min", "blob/max"):
        if key in fields:
            updates[key] = np.empty_like(particles[key], subok=False)
    if "blob/format" in fields:
        updates["blob/format"] = "MRC"
    for key in updates:
        if key not in derived.fields() or np.shares_memory(particles[key], derived[key]):
            raise ValueError(f"Isotropic output needs a separate writable copy of {key}")

    root = Path(directory).resolve()
    uid = job.uid
    job_dir = _isotropic_output_dir(root, uid)
    # Sequential reads even when the selected records were scrambled. Each
    # output stack has a single sampling rate, matching its MRC voxel size.
    path_ids = {}
    path_order = np.fromiter((path_ids.setdefault(p, len(path_ids)) for p in source["blob/path"]),
                             dtype=np.int64, count=n)
    order = np.lexsort((idx, path_order, px, shapes[:, 0]))
    side, step = shapes[order, 0], px[order]
    breaks = np.flatnonzero((side[1:] != side[:-1]) | (step[1:] != step[:-1])) + 1
    groups = []
    required = 0
    for rows in np.split(order, breaks):
        box = int(shapes[rows[0], 0])
        row_bytes = box * box * dtype.itemsize
        limit = min(4096, int(np.iinfo(idx.dtype).max) + 1, max(1, (128 * 1024**2) // row_bytes))
        required += len(rows) * row_bytes + 1024 * ((len(rows) + limit - 1) // limit)
        groups.append((rows, box, limit))
    free = shutil.disk_usage(job_dir).free
    if required > free:
        raise OSError(f"Insufficient space for {precision} stacks in {job_dir}: need {required:,} bytes, "
                      f"only {free:,} free")
    output_dir = job_dir / "isotropic_particles"
    # For a scale m > 1 the input extends to (N//2)/m in output pixels.
    # Report the geometric edge width separately from the sinc kernel radius.
    border = (shapes[:, 0] // 2) * np.maximum(0., 1. - 1. / m)
    fill = (f"Matched noise padding uses the particle rim, particle UID and seed {seed}."
            if padding == "matched" else "Resampling uses zero outside the source box.")
    job.log(f"{fill} {np.count_nonzero(border):,} particles shrink. "
            f"Maximum exposed border per side {border.max():.2f} pixels.")
    job.log(f"Writing {n:,} corrected particles as {precision} MRC stacks "
            f"({required / 1024**3:.2f} GiB) under {uid}/{output_dir.name}")
    poll = _ctf_status_poll(job)
    poll()
    start = last_log = time.monotonic()
    completed = stack_id = 0
    event = None
    output_dir.mkdir(exist_ok=False)
    try:
        with (nullcontext(stack_reader) if stack_reader is not None else ParticleStackReader(root)) as reader:
            for rows, box, limit in groups:
                batch = min(batch_size, max(1, (64 * 1024**2) // (4 * box * box)))
                for offset in range(0, len(rows), limit):
                    selection = rows[offset:offset + limit]
                    stack_id += 1
                    path = output_dir / f"particles_{stack_id:06d}.mrc"
                    stack = np.empty((len(selection), box, box), dtype=dtype)
                    for first in range(0, len(selection), batch):
                        poll()
                        part = selection[first:first + batch]
                        images = reader.read({key: col[part] for key, col in source.items()})
                        corrected = resample_isotropic(images, m[part], device, padding=padding,
                                                       uids=uids[part], seed=seed)
                        if not np.isfinite(corrected).all() or (dtype.itemsize == 2 and
                                (corrected.max() > 65504. or corrected.min() < -65504.)):
                            raise ValueError(f"Corrected particle pixels cannot be represented as {precision}")
                        stack[first:first + len(part)] = corrected
                    with mrcfile.new(path) as out:
                        out.set_data(stack)
                        out.set_image_stack()
                        out.voxel_size = float(px[selection[0]])
                    updates["blob/path"][selection] = path.relative_to(root).as_posix()
                    updates["blob/idx"][selection] = np.arange(len(selection))
                    if "blob/min" in updates:
                        updates["blob/min"][selection] = stack.min(axis=(1, 2))
                    if "blob/max" in updates:
                        updates["blob/max"][selection] = stack.max(axis=(1, 2))
                    del stack
                    completed += len(selection)
                    now = time.monotonic()
                    if completed == n or now - last_log >= 15 or event is None:
                        rate = completed / max(1e-6, now - start)
                        line = (f"Resampled {completed:,}/{n:,} particles, {rate:,.0f} particles/s, "
                                f"elapsed {now - start:.0f} s, ETA {(n - completed) / rate:.0f} s")
                        if event is None:
                            event = job.log(line, name="ctf_isotropic_progress")
                        else:
                            job.log(line, id=event)
                        last_log = now
        for key, values in updates.items():
            derived[key][:] = values
        if not np.array_equal(derived["blob/path"], updates["blob/path"]):
            raise ValueError("The output dataset truncated a corrected stack path")
    except BaseException:
        # This directory was created exclusively above. Never touch the input
        # images or any output from an earlier run.
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def isotropic_trial(columns, m):
    """View original detector images at scale m without changing shifts or the saved matrix.

    q_ref = m M q_detector, so both principal defoci divide by m². This keeps
    the incoming quadratic phase while evaluating the reference, Cs, aberrations
    and optional Ewald curvature at the corrected spatial frequencies.
    """
    import numpy as np

    n = len(columns[CTF_FIELDS[0]])
    m = np.broadcast_to(np.asarray(m, dtype=float), (n,))
    if not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("Isotropic magnification must be finite and positive")
    old = _deviations(columns.get("ctf/anisomag"), n)
    matrix = old * m[:, None]
    matrix[:, ::3] += (m - 1.)[:, None]
    trial = {**columns, "ctf/anisomag": matrix}
    for key in CTF_FIELDS[:2]:
        value = np.asarray(columns[key]) / m**2
        trial[key] = value.astype(columns[key].dtype, copy=False)
        if not np.isfinite(trial[key]).all():
            raise ValueError(f"Nonfinite defocus after isotropic conversion of {key}")
    return trial


@_no_grad
def isotropic_profiles(model, images, columns, grid, masks=None):
    """Score matching half-map predictions. Keep shell folds and the holdout disjoint."""
    import torch

    key = (tuple(images.shape[1:]), float(columns["blob/psize_A"][0]))
    if masks is None:
        masks = {}
    if key not in masks:
        _, _, shell, _, _, validation, training, _ = model._grid(*key)
        # Alternation follows retained training shells, skipping every held-out shell.
        first = training & (training.long().cumsum(0) % 2 == 1)
        second = training & ~first
        if not second.any().item():
            raise ValueError("Isotropic magnification requires at least two training shells. Widen the fit band.")
        masks[key] = torch.stack((first[shell], second[shell], validation)).float().T.contiguous()
    masks3 = masks[key]
    observation = None
    curves = []
    for percent in grid:
        trial = isotropic_trial(columns, math.exp(.01 * percent))
        p = model.prepare(images, trial, optical_prediction=True, reuse_observation=observation)
        x, y = p.prediction, p.observed
        if observation is None:
            observation = p
            yy = ((y.real.square() + y.imag.square()) * p.weights) @ masks3
            yy = torch.cat([yy[:, :2].sum(1, keepdim=True), yy], dim=1)
        xy = ((x.real * y.real + x.imag * y.imag) * p.weights) @ masks3
        xx = ((x.real.square() + x.imag.square()) * p.weights) @ masks3
        xy = torch.cat([xy[:, :2].sum(1, keepdim=True), xy], dim=1)
        xx = torch.cat([xx[:, :2].sum(1, keepdim=True), xx], dim=1)
        curves.append(xy / (xx.sqrt() * yy.sqrt()).clamp_min(1e-30))
    return torch.stack(curves, dim=-1).cpu().numpy()


def _scale_holdout_change(grid, scores, pct):
    """Local quadratic interpolation of the withheld curve, used for reporting only."""
    import numpy as np

    step = grid[1] - grid[0]
    center = len(grid) // 2
    j = np.clip(np.rint(pct / step).astype(int) + center, 1, len(grid) - 2)
    x = (pct - grid[j]) / step
    i = np.arange(len(pct))
    a, b, c = (scores[i, j + shift].astype(float) for shift in (-1, 0, 1))
    return b - scores[:, center] + .5 * x * ((c - a) + x * (a - 2*b + c))


def plot_isotropic_mag(grid, scores, pct, gains, defocus, xy, diagnostics, seed, micrograph_ids, minimum):
    import numpy as np

    figure = _figure((11.2, 7.4))
    figure.suptitle(f"Relative isotropic magnification · {diagnostics['mode']}", color=INK, weight="bold")
    (a, b), (c, d) = figure.subplots(2, 2)
    unit = "Particles"
    applied = pct
    curves = scores
    if diagnostics["mode"] in ("micrograph", "defocus"):
        unit = "Micrographs"
        _, index, inverse = np.unique(micrograph_ids, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        applied = pct[index]
        defocus = np.bincount(inverse, weights=defocus) / np.bincount(inverse)
        curves = np.empty((len(index), 3, len(grid)))
        for k in range(3):
            pooled, count = _isotropic_pool(scores[:, k], inverse, len(index))
            pooled[count < minimum] = 0
            curves[:, k] = pooled
    valid = _isotropic_support(curves[:, 0])
    raw = _isotropic_peaks(grid, curves[:, 0])[0]
    bins = np.linspace(grid[0], grid[-1], 44)
    a.hist(raw[valid], bins=bins, color="#b7c6d3", label="Raw peak")
    a.hist(applied, bins=bins, histtype="step", color="#087e93", linewidth=2., label="Applied")
    a.legend(frameon=False, fontsize=9)
    _format_axis(a, f"Particle RMS {diagnostics['rms_percent']:.3f}%", "Log magnification (%)", unit)
    if diagnostics["mode"] == "detector":
        beta = np.asarray(diagnostics["coefficients"])
        offsets = {k: v for k, v in diagnostics["group_offsets_percent"].items()
                   if diagnostics["group_supported"][k]}
        split = diagnostics.get("group_split_percent", {})
        if offsets:
            labels = sorted(offsets, key=offsets.get)
            x = np.arange(1, len(labels)+1)
            b.axhline(0, color=INK, lw=.8)
            for j, color in enumerate(("#ee9339", "#748bb0")):
                vals = [split.get(k, [np.nan]*2)[j] for k in labels]
                b.scatter(x, vals, s=12, color=color, label=f"Split {'AB'[j]}", alpha=.8)
            b.plot(x, [offsets[k] for k in labels], color="#087e93", label="Fit", lw=1.8)
            b.legend(frameon=False, fontsize=8)
            _format_axis(b, f"Fitted offsets · RMS {diagnostics['group_rms_percent']:.3f}%",
                         "Groups sorted by offset", "Log magnification (%)")
        else:
            ok = np.isfinite(xy).all(1) & ((xy >= 0) & (xy <= 1)).all(1)
            b.hexbin(defocus[ok]/1e4, pct[ok], gridsize=36, mincnt=1, bins="log", cmap="viridis")
            _format_axis(b, "Applied scale vs. input", "Particle defocus (µm)", "Log magnification (%)")
        x, y = np.meshgrid(np.linspace(-.5,.5,120), np.linspace(-.5,.5,120))
        field = np.stack([x,y,x*x,x*y,y*y], axis=-1) - np.asarray(diagnostics["feature_means"][:5])
        field = field @ beta[:5]
        lim = max(1e-6, float(np.max(np.abs(field))))
        image = c.imshow(field, extent=(0,1,1,0), aspect="auto", vmin=-lim, vmax=lim, cmap="RdBu_r")
        figure.colorbar(image, ax=c, label="XY contribution (%)")
        title = f"Fitted XY · RMS {diagnostics['detector_rms_percent']:.3f}%"
        if diagnostics["detector_defocus"]:
            title += f" · slope {beta[5]:+.3f}%/µm"
        _format_axis(c, title, "X fraction", "Y fraction")
    elif diagnostics["mode"] == "combined":
        xy = np.asarray(xy)
        inverse = np.unique(micrograph_ids, return_inverse=True)[1].ravel()
        ok = np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy <= 1)).all(axis=1)
        _, _, supported = _combined_pool(scores[:, 0], inverse, valid & ok, minimum)
        live = ok & supported[inverse]
        size = np.bincount(inverse[live], minlength=len(supported))
        means = np.bincount(inverse, weights=pct) / size.clip(min=1)
        b.hist(means[supported], bins=bins, color="#087e93")
        b.axvline(0, color=INK, lw=1)
        title = f"Micrograph RMS {diagnostics['micrograph_rms_percent']:.3f}%"
        if diagnostics["split_peak_correlation"] is not None:
            title += f" · split r = {diagnostics['split_peak_correlation']:.3f}"
        _format_axis(b, title, "Mean applied log magnification (%)", "Micrographs")
        title = f"Detector RMS {diagnostics['detector_rms_percent']:.3f}%"
        if diagnostics["detector_split_correlation"] is not None:
            title += f" · split r = {diagnostics['detector_split_correlation']:.3f}"
        if live.any():
            residual = pct[live] - means[inverse[live]]
            lim = max(1e-6, float(np.max(np.abs(residual))))
            points = c.hexbin(*xy[live].T, C=residual, gridsize=30, extent=(0, 1, 0, 1),
                              cmap="RdBu_r", vmin=-lim, vmax=lim)
            figure.colorbar(points, ax=c, label="Within-micrograph shift (%)")
        else:
            c.text(.5, .5, "No supported micrographs", ha="center", va="center")
        c.set(xlim=(0, 1), ylim=(1, 0))
        _format_axis(c, title, "X fraction", "Y fraction")
    else:
        sample = np.flatnonzero(valid & _isotropic_support(curves[:, 1]) & _isotropic_support(curves[:, 2]))
        if len(sample):
            if len(sample) > 50000:
                sample = np.random.default_rng(seed).choice(sample, 50000, replace=False)
            one, two = (_isotropic_peaks(grid, curves[sample, k])[0] for k in (1, 2))
            if len(sample) < 1000:
                b.scatter(one, two, s=12, color="#087e93", alpha=.65)
            else:
                b.hexbin(one, two, gridsize=42, mincnt=1, bins="log", cmap="viridis")
            b.plot(grid, grid, color="#ee9339", lw=1)
        title = f"{unit} · training peaks"
        if diagnostics["split_peak_correlation"] is not None:
            title += f" · r = {diagnostics['split_peak_correlation']:.2f}"
        _format_axis(b, title, "Shell split A (%)", "Shell split B (%)")
    if diagnostics["mode"] == "position" and xy is not None:
        lim = max(1e-6, float(np.max(np.abs(pct))))
        points = c.hexbin(*xy.T, C=pct, gridsize=30, extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-lim, vmax=lim)
        c.invert_yaxis()
        figure.colorbar(points, ax=c, label="Mean log magnification (%)")
        _format_axis(c, "Detector field", "X fraction", "Y fraction")
    elif diagnostics["mode"] not in ("combined", "detector"):
        if len(applied) < 1000:
            c.scatter(defocus / 1e4, applied, s=12, color="#087e93", alpha=.65)
        else:
            c.hexbin(defocus / 1e4, applied, gridsize=50, mincnt=1, bins="log", cmap="viridis")
        _format_axis(c, "Applied scale vs. incoming defocus", "Mean defocus (µm)", "Log magnification (%)")
    d.hist(gains * 1e3, bins=55, color="#087e93")
    d.axvline(0, color=INK, lw=1)
    _format_axis(d, f"Withheld shells · mean per micrograph {np.mean(gains):+.5f}",
                 "Estimated correlation change (×10⁻³)", "Micrographs")
    return figure


def apply_isotropic_mag(args, model, arrays, micrographs, derived, stack_reader, job):
    import numpy as np

    count = len(derived)
    detector_mode = args.isotropic_mag == "detector"
    labels, coverage = getattr(args, "_detector_groups", (None, None))
    if detector_mode and labels is None:
        labels, coverage = prepare_detector_groups(args, arrays, micrographs, args.project_dir, job=job)
    bound = args.isotropic_max_percent
    steps = max(1, math.ceil(bound / args.isotropic_step_percent))
    grid = np.linspace(-bound, bound, 2 * steps + 1)
    grid[steps] = 0.
    print_progress(f"Experimental isotropic magnification ({args.isotropic_mag}) on matching half-maps. "
                   f"{len(grid)} scales over ±{bound:g}%. Every fifth radial shell is withheld. "
                   "Both principal defoci are converted to the corrected scale, including when fixed.", job)
    if args.isotropic_mag == "particle":
        print_progress("Particle scale measures apparent size. Conformational or compositional differences "
                       "can improve the held-out score too. Check for scale differences between states.", job)
    elif args.isotropic_mag == "combined":
        print_progress("Fitting one offset per micrograph plus a common quadratic detector field. "
                       "Each micrograph's field averages to zero over its picks. Biological differences "
                       "that track exposure or position can also affect the estimates.", job)
    elif detector_mode:
        print_progress("Fitting one shared quadratic XY field. Mean defocus trend "
                       f"{'on' if args.detector_defocus else 'off'}, acquisition offsets {args.acquisition_groups}. "
                       "No independent particle, micrograph or time term.", job)
    start = last = time.monotonic()
    poll = _ctf_status_poll(job)
    masks = {}
    done, event = 0, None
    scores = np.empty((count, 4, len(grid)), dtype=np.float32)
    for rows in micrographs.values():
        for offset in range(0, len(rows), args.batch_size):
            poll()
            index = rows[offset:offset + args.batch_size]
            part = micrograph_columns(arrays, index)
            images = stack_reader.read(part, preserve_float16=half_image_transfer(model))
            scores[index] = isotropic_profiles(model, images, part, grid, masks)
            done += len(index)
            now = time.monotonic()
            if done == count or now - last >= 15.:
                line = f"Scored {done:,}/{count:,} particles at {done / max(now - start, .001):,.1f} particles/s"
                if job is None:
                    print_progress(line)
                elif event is None:
                    event = job.log(line, name="isotropic_scale_fit")
                else:
                    job.log(line, id=event)
                last = now
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scale correlations. Check image and reference values.")
    xy = np.column_stack([arrays[k] for k in XY_FIELDS[:2]]) if set(XY_FIELDS[:2]) <= arrays.keys() else None
    df = .5 * (arrays[CTF_FIELDS[0]].astype(float) + arrays[CTF_FIELDS[1]])
    limit_hits = np.zeros(count, dtype=bool)
    pct, info = fit_isotropic_profiles(grid, scores[:, 0], arrays["location/micrograph_uid"], df, xy,
                                        args.isotropic_mag, args.isotropic_prior_percent,
                                        min_particles=args.min_micrograph_particles,
                                        acquisition_labels=labels, detector_defocus=args.detector_defocus,
                                        limit_policy=args.isotropic_limit, limit_mask=limit_hits,
                                        training_folds=(scores[:, 1], scores[:, 2]))
    if detector_mode:
        info.update(acquisition_source=args.acquisition_groups, grouping=coverage)
    m = np.exp(.01 * pct)
    delta = _scale_holdout_change(grid, scores[:, 3], pct)
    if not np.isfinite(m).all() or abs(pct.mean()) > 1e-7 or np.max(np.abs(pct)) > bound + 1e-7:
        raise ValueError("Invalid relative isotropic magnification result")
    rebased = isotropic_trial(arrays, m)
    # The per-row scalar in this temporary matrix is for fitting untouched input
    # images only. The output already contains resampled pixels, so it retains M.
    for key in CTF_FIELDS[:2]:
        arrays[key] = rebased[key]
        derived[key][:] = arrays[key]
    arrays["ctf/anisomag"] = rebased["ctf/anisomag"]
    report = {}
    for key, rows in micrographs.items():
        report[key] = dict(micrograph_uid=int(key), particles=len(rows), isotropic_model=args.isotropic_mag,
                           isotropic_mean_log_percent=float(pct[rows].mean()),
                           isotropic_sd_log_percent=float(pct[rows].std()),
                           isotropic_limit_hits=int(limit_hits[rows].sum()),
                           isotropic_rebase_mean_A=float(np.mean(df[rows] * (1 / m[rows]**2 - 1))),
                           isotropic_held_out_corr_change=float(delta[rows].mean()))
        if detector_mode:
            label = labels[int(key)]
            report[key].update(acquisition_group=label or "",
                               acquisition_group_fitted=info["group_supported"].get(label, False),
                               acquisition_offset_percent=info["group_offsets_percent"].get(label, 0.))
    gains = np.array([row["isotropic_held_out_corr_change"] for row in report.values()])
    info.update(particles=count, micrographs=len(micrographs), grid_log_percent=grid.tolist(),
                geometric_mean=float(np.exp(np.log(m).mean())), held_out_corr_change=float(delta.mean()),
                micrograph_mean_change=float(gains.mean()), positive_micrograph_fraction=float(np.mean(gains > 0)),
                stack_precision=args.isotropic_stack_precision, padding=args.isotropic_padding,
                padding_seed=args.seed if args.isotropic_padding == "matched" else None,
                fit_seconds=time.monotonic() - start,
                validation="Interpolated correlation change on withheld shells before residual CTF fitting",
                convention="m > 1 means enlarged input. Sample I_in(m*x), divide shifts by m and defoci by m^2.")
    print_progress(f"Applied log-scale RMS {info['rms_percent']:.4f}%. At search limit before and after centering and restraint "
                   f"{info['raw_at_bound_fraction']:.1%} and {info['at_bound_fraction']:.1%}. "
                   f"Mean estimated change on withheld shells {delta.mean():+.6f} before residual CTF fitting.", job)
    combined = args.isotropic_mag == "combined"
    print_progress(f"Scale limit policy {args.isotropic_limit}. {info['limit_hits']:,} particles at the limit, "
                   f"{info['limit_kept_input']:,} kept at input scale.", job)
    if detector_mode:
        print_progress(f"Fitted detector RMS {info['detector_rms_percent']:.4f}%, acquisition offset RMS "
                       f"{info['group_rms_percent']:.4f}%, defocus contribution RMS {info['defocus_rms_percent']:.4f}%. "
                       f"Fitted {info['groups_fitted']}/{info['acquisition_groups']} group offsets. "
                       f"{info['invalid_xy']:,} particles with invalid positions retained input scale.", job)
        if info["groups_fitted"] < info["acquisition_groups"]:
            print_progress("Groups without enough informative micrographs use only the common model. "
                           "See acquisition_group_fitted in the micrograph report.", job)
        if info["detector_split_correlation"] is not None:
            print_progress(f"Detector field split correlation {info['detector_split_correlation']:.5f}.", job)
        if args.detector_defocus:
            sa, sb = info["defocus_slopes_split"]
            print_progress(f"Defocus slope {info['coefficients'][-1]:+.5g}% per µm. "
                           f"Training splits {sa:+.5g} and {sb:+.5g}% per µm.", job)
        if info["design_rank"] < len(info["coefficient_names"]) or not info["converged"]:
            print_progress(f"Detector fit rank {info['design_rank']}/{len(info['coefficient_names'])}, "
                           f"converged {info['converged']}. Check coordinate and defocus coverage.", job)
    if combined:
        print_progress(f"Used {info['supported_units']:,}/{len(micrographs):,} micrographs. "
                       f"Applied RMS from micrographs {info['micrograph_rms_percent']:.4f}% and "
                       f"detector position {info['detector_rms_percent']:.4f}%. "
                       f"Unusable positions {info['invalid_xy']:,}.", job)
        if info["design_rank"] < 5:
            print_progress(f"Only {info['design_rank']} of 5 detector terms were identifiable.", job)
        if not info.get("converged", True):
            print_progress("Joint fit stopped before convergence. Check the field and split agreement.", job)
        if info["detector_split_correlation"] is not None:
            print_progress(f"Detector field split correlation {info['detector_split_correlation']:.5f}. "
                           f"RMS difference {info['detector_split_rms_difference_percent']:.4f}%.", job)
        if "micrograph_restraint_note" in info:
            print_progress("Micrograph offsets held at zero. " + info["micrograph_restraint_note"], job)
    if info["split_peak_correlation"] is not None:
        label = "Micrograph offset" if combined else "Training"
        print_progress(f"{label} split correlation {info['split_peak_correlation']:.3f}. Estimated scale noise "
                       f"{info['split_noise_percent']:.3f}%. Shared systematic errors can affect both splits.", job)
    if info["effective_prior_percent"] is not None:
        label = "Micrograph offset" if combined else "Scale"
        print_progress(f"{label} restraint width {info['effective_prior_percent']:.4f}%.", job)
    if "reason" in info:
        print_progress(info["reason"], job)
    if info["coefficients"]:
        if args.isotropic_mag == "defocus":
            print_progress(f"Fitted scale slope {info['coefficients'][0]:+.5g}% per µm of mean defocus.", job)
        else:
            print_progress("Detector coefficients in log percent " + ", ".join(
                f"{label} {value:+.5g}" for label, value in zip(info["coefficient_names"], info["coefficients"])), job)
    if job is not None:
        with tempfile.TemporaryDirectory() as temp:
            summary = Path(temp) / "isotropic_magnification.json"
            summary.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
            job.upload(summary.name, summary)
            factors = summary.with_suffix(".npz")
            np.savez(factors, uid=arrays["uid"].astype(np.uint64), magnification=m,
                     log_percent=pct, held_out_corr_change=delta.astype(np.float32), limit_hit=limit_hits)
            job.upload(factors.name, factors)
        figure = plot_isotropic_mag(grid, scores, pct, gains, df, xy, info, args.seed,
                                    arrays["location/micrograph_uid"], args.min_micrograph_particles)
        try:
            log_ctf_figure(job, figure)
        finally:
            figure.clear()
    return m, report


def apply_global_anisomag(args, model, arrays, micrographs, derived, stack_reader, job):
    """Estimate common optics, then express each incoming defocus tensor in the new frame."""
    import numpy as np

    check_running = _ctf_status_poll(job)

    def log(message):
        print_progress(message, job)

    def batches(keys):
        for key in keys:
            columns = micrograph_columns(arrays, micrographs[int(key)])
            for part in particle_batches(columns, args.batch_size):
                check_running()
                images = stack_reader.read(part, preserve_float16=half_image_transfer(model))
                yield int(key), images, part

    field = "ctf/anisomag"
    common, diagnostics = fit_global_anisomag(
        model, arrays["location/micrograph_uid"], arrays.get(field), batches,
        exposure_group_ids=arrays.get("ctf/exp_group_id"), seed=args.seed,
        max_micrographs=args.anisomag_micrographs, max_percent=args.anisomag_max_percent, logger=log,
    )
    if field not in derived.fields():
        derived.add_fields([(field, "<f4", (4,))])
    common = np.asarray(common, dtype=derived[field].dtype).reshape(4)
    # Use exactly the matrix representable in the saved CTF. Keep a separate baseline for downstream diagnostics.
    rebased = {key: np.empty_like(arrays[key]) for key in CTF_FIELDS}
    for start in range(0, len(derived), 32768):
        rows = slice(start, start + 32768)
        columns = {key: arrays[key][rows] for key in (*CTF_FIELDS, field) if key in arrays}
        for key, values in rebase_defocus(columns, common).items():
            with np.errstate(over="ignore", invalid="ignore"):
                rebased[key][rows] = values
            if not np.isfinite(rebased[key][rows]).all():
                raise ValueError(f"Magnification conversion produced values outside the finite range of {key}")
    conversion_figure = None
    if job is not None:
        conversion_figure = plot_defocus_conversion(arrays, rebased, args.seed)
    for key, values in rebased.items():
        derived[key][:] = values
    derived[field][:] = common
    arrays.update(rebased)
    arrays[field] = np.asarray(derived[field])
    fit, unc = diagnostics["fit"], diagnostics["uncertainty"]
    axis = fit["axis_degrees"]
    axis_text = (f"major Fourier-stretch axis {axis:.2f}° from image x" if axis is not None
                 and unc["axis_identified"] else "axis direction unresolved by the joint interval")
    log(f"Shared principal stretch {fit['principal_stretch_percent']:.3f}%, major/minor ratio "
        f"{fit['axis_ratio']:.6f}, {axis_text}. Native matrix M = I + "
        f"{common.reshape(2, 2).tolist()}.")
    if fit["at_search_bound"]:
        log("The estimate reached --anisomag-max-percent. Its magnitude and local uncertainty depend on that bound.")
    for name, label in (("common_minus_isotropic", "isotropic"), ("common_minus_original", "incoming group-specific")):
        comparison = diagnostics["heldout"][name]
        interval = comparison["ci95"]
        limits = f"95% interval [{interval[0]:+.7f}, {interval[1]:+.7f}]" if interval else "interval unavailable"
        log(f"Held-out correlation change versus {label} optics {comparison['mean']:+.7f} "
            f"across {comparison['micrographs']} micrographs, {limits}.")
    geometry = diagnostics["calibration"]
    log(f"Fixed the common area-derived linear scale at {geometry['common_scale']:.7f} "
        f"(input range {geometry['input_scale_range']}) and polar rotation at "
        f"{geometry['common_rotation_degrees']:.5f}° (input range {geometry['input_rotation_range_degrees']}°).")
    log("Applied one native ctf/anisomag matrix to all selected particles. Each particle's incoming principal "
        "defoci and angle were converted from its own magnification frame. Subsequent CTF fits and their "
        "correlation scores describe residual corrections from that converted baseline.")
    diagnostics["published_native_delta4"] = common.tolist()
    payload = json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
    if args.report:
        report = args.report.expanduser()
        report.with_name(report.stem + "_anisomag.json").write_text(payload, encoding="utf-8")
    if job is not None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "global_anisomag.json"
            path.write_text(payload, encoding="utf-8")
            job.upload(path.name, path)
        for figure in (plot_global_anisomag(diagnostics), conversion_figure):
            try:
                log_ctf_figure(job, figure)
            finally:
                figure.clear()


def anisomag_ctf_report(micrograph, rows, particles, arrays):
    """Report analytical changes separately from image-fitted defocus and astigmatism."""
    import numpy as np

    before = defocus_cartesian({key: particles[key][rows] for key in CTF_FIELDS})
    after = defocus_cartesian({key: arrays[key][rows] for key in CTF_FIELDS})
    delta = after - before
    tensor_change = 2 * np.hypot(delta[:, 1], delta[:, 2])
    return dict(micrograph_uid=micrograph, particles=len(rows),
                anisomag_defocus_rebase_median_A=float(np.median(delta[:, 0])),
                anisomag_astigmatism_rebase_median_A=float(np.median(tensor_change)),
                anisomag_astigmatism_rebase_p90_A=float(np.percentile(tensor_change, 90)))


def _ctf_output_slots(args, fields):
    if getattr(args, "isotropic_mag", "off") == "off":
        return ["ctf"]
    prefixes = {field.split("/", 1)[0] for field in fields}
    return ["ctf", "blob", "alignments3D"] + (["alignments2D"] if "alignments2D" in prefixes else [])


def refine_particles(args, particles, micrographs, directory, geometry, job=None, plot_figures=None):
    loader = ThreadPoolExecutor(max_workers=1) if str(args.device).startswith("cuda") else nullcontext()
    retry_loader = ParticleStackReader(directory) if args.retry_compact_outliers else nullcontext()
    with ExitStack() as resources:
        stack_reader = resources.enter_context(ParticleStackReader(directory))
        executor = resources.enter_context(loader)
        retry_reader = resources.enter_context(retry_loader)
        audit = None
        if args.retry_compact_outliers and job is not None:
            folder = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            audit_path = folder / "ctf_compact_retries.csv"
            stream = resources.enter_context(audit_path.open("w", newline="", encoding="utf-8"))
            audit = csv.writer(stream)
            audit.writerow(AUDIT_FIELDS)
        result = _refine_particles(args, particles, micrographs, directory, geometry, job=job,
                                   plot_figures=plot_figures, stack_reader=stack_reader, executor=executor,
                                   retry_reader=retry_reader, retry_audit=audit)
        if audit is not None:
            stream.flush()
            job.upload(audit_path.name, audit_path)
        return result


def _refine_particles(args, particles, micrographs, directory, geometry, *, job, plot_figures, stack_reader, executor,
                      retry_reader, retry_audit):
    import numpy as np

    isotropic_angles = validate_defocus_metadata(particles, job)
    if getattr(args, "isotropic_mag", "off") == "detector" and not hasattr(args, "_detector_groups"):
        movies = job.load_input("acquisition_movies") if args.acquisition_movies else None
        args._detector_groups = prepare_detector_groups(args, particles, micrographs, directory, movies=movies, job=job)
    paths, pixel, mask = geometry
    print_progress(f"Preparing both half-maps on {args.device}", job)
    mask_message = (f"Applying {args.mask_slot or 'mask_refine'} {mask} to both half-maps for projection and FSC weighting."
                    if mask is not None else "Using unmasked half-maps for projection and FSC weighting.")
    print_progress(mask_message, job)
    model = FourierModel(paths, pixel, mask_path=mask, min_resolution_A=args.min_fit_resolution_A,
                         max_resolution_A=args.max_fit_resolution_A, device=args.device, ewald_sign=args.ewald_sign,
                         fourier_outlier_power=args.fourier_outlier_power, exclude_bands_A=args.exclude_band_A or (),
                         keep_noise_calibration=args.retry_compact_outliers)
    fields = set(particles.fields())
    sibling_mics = np.empty(0, dtype=np.uint64)
    if args.defocus == "particle" and args.subparticle_prior_A and set(SUBPARTICLE_FIELDS) <= fields:
        sibling_mics = sibling_micrographs(particles)
    use_siblings = bool(len(sibling_mics))
    calibrate_siblings = use_siblings and args.subparticle_prior_A == "auto"
    sibling_width = float(args.subparticle_prior_A) if use_siblings and not calibrate_siblings else 0.
    sibling_setting = "automatic" if calibrate_siblings else (f"{sibling_width:g} Å" if sibling_width else "off")
    summary = (f"Fit band {args.min_fit_resolution_A:g}–{model.max_resolution_A:.2f} Å. "
               f"Mean defocus {args.defocus}, astigmatism {args.astigmatism}, spatial prior {args.spatial_prior}, "
               f"symmetry-sibling prior {sibling_setting}, Ewald curvature sign {args.ewald_sign:+d}.")
    if args.defocus != "fixed":
        summary += f" Mean-defocus search ±{args.defocus_range_A:g} Å from input, coarse step {args.defocus_step_A:g} Å."
        if args.defocus_max_range_A is not None:
            summary += f" Adaptive search cap ±{args.defocus_max_range_A:g} Å."
    robust_filaments = args.spatial_prior in {"filament", "auto"} and args.filament_init == "robust"
    variable_windows = args.defocus_max_range_A is not None or robust_filaments
    if args.spatial_prior in {"filament", "auto"}:
        summary += (f" Filament bending tolerance {args.filament_bend_A:g} Å at a {args.neighbor_distance_A:g} Å span. "
                    "Each trace and half-set has an independent height and slope.")
        if robust_filaments:
            summary += (" Testing a second start for outlying sites on runs of at least five positions. "
                        "Neighbor predictions can extend the starting window up to any explicit cap.")
    if args.fourier_outlier_power:
        summary += f" Isolated Fourier power spike threshold {args.fourier_outlier_power:g}× shell background."
    if args.exclude_band_A:
        summary += " Excluded ring spacings " + ", ".join(f"{a:g}–{b:g} Å" for a, b in args.exclude_band_A) + "."
    if args.retry_compact_outliers:
        from dataclasses import replace
        summary += (" Retrying poor particle fits with temporary compact-object noise replacement. "
                    "Alternating withheld shells select the retry and assess its published offsets on original images.")
    print_progress(summary, job)
    needed = {field for field in fields if field.startswith("ctf/")}
    needed.update(REQUIRED_PARTICLE_FIELDS)
    use_scale = getattr(args, "isotropic_mag", "off") != "off"
    if use_scale:
        needed.update(fields.intersection(XY_FIELDS[:2]))
    if args.spatial_prior != "none":
        needed.update(fields.intersection((*XY_FIELDS, FILAMENT_FIELD, TRACK_FIELD)))
    sibling_fields = set(SUBPARTICLE_FIELDS)
    if use_siblings:
        needed.update(sibling_fields)
    arrays = {field: np.asarray(particles[field]) for field in needed}
    derived = particles.filter_prefixes(_ctf_output_slots(args, fields), copy=True)
    if isotropic_angles is not None:
        angle = CTF_FIELDS[2]
        derived[angle][isotropic_angles] = 0.
        arrays[angle] = np.asarray(derived[angle])
    rebase_report = {}
    if args.global_anisomag:
        apply_global_anisomag(args, model, arrays, micrographs, derived, stack_reader, job)
        original = {field: np.asarray(particles[field]) for field in CTF_FIELDS}
        rebase_report = {key: anisomag_ctf_report(key, rows, original, arrays) for key, rows in micrographs.items()}
    if use_scale:
        magnifications, scale_report = apply_isotropic_mag(args, model, arrays, micrographs, derived, stack_reader, job)
        for key, row in scale_report.items():
            rebase_report.setdefault(key, {}).update(row)

    def finish(report):
        if use_scale and job is not None:
            if np.any(magnifications != 1.):
                write_isotropic_stacks(particles, derived, magnifications, directory, job, device=args.device,
                                       batch_size=args.batch_size, precision=args.isotropic_stack_precision,
                                       stack_reader=stack_reader, padding=args.isotropic_padding, seed=args.seed)
            else:
                job.log("All fitted scales are one. Retained the original particle images and alignment shifts.")
        return derived, report

    if args.defocus == args.astigmatism == "fixed":
        return finish([dict(row, defocus_scope="fixed", astigmatism_scope="fixed")
                       for row in rebase_report.values()])

    check_running = _ctf_status_poll(job)

    def prepare_micrograph(micrograph, columns, astig_scope, prior_width, image_batches=None):
        check_running()
        value = defocus_cartesian(columns)
        data = prepare_data(model, columns, directory, args.batch_size, stack_reader=stack_reader, image_batches=image_batches)
        edges, target = None, None
        siblings = subparticle_edges(columns) if use_siblings else None
        bending = None
        if args.spatial_prior in {"filament", "auto"} and FILAMENT_FIELD in columns:
            bending = filament_curvature(columns, args.neighbor_distance_A, args.filament_bend_A)
        if args.spatial_prior in {"xy", "auto"}:
            if sibling_counts(siblings)[0]:
                edges, target = spatial_graph_for_siblings(
                    columns, value, spatial_graph, args.spatial_prior, args.neighbor_distance_A,
                )
            else:
                edges, target = spatial_graph(columns, value, args.spatial_prior, args.neighbor_distance_A)
        scopes = [args.defocus, astig_scope]
        if len(value) < args.min_micrograph_particles:
            scopes = ["fixed" if scope == "micrograph" else scope for scope in scopes]
        options = dict(defocus_scope=scopes[0], astigmatism_scope=scopes[1],
                       defocus_range_A=args.defocus_range_A, defocus_step_A=args.defocus_step_A,
                       astigmatism_range_A=args.astigmatism_range_A, astigmatism_prior_A=prior_width,
                       edges=edges, spatial_prior_A=args.spatial_prior_A, spatial_target=target, filament_curvature=bending,
                       subparticle_edges=siblings, subparticle_prior_A=sibling_width)
        if args.defocus_max_range_A is not None and scopes[0] != "fixed":
            options["defocus_max_range_A"] = args.defocus_max_range_A
        if robust_filaments and bending is not None and bending.nnz:
            options["filament_start"] = filament_initialization(columns, bending, value[:, 0], args.defocus_range_A)
        return value, data, options

    astig_scope, prior_width = args.astigmatism, args.astigmatism_prior_A
    if astig_scope == "particle" and prior_width == "auto":
        eligible = [key for key, rows in micrographs.items() if len(rows) >= max(2, args.min_micrograph_particles)]
        rng = np.random.default_rng(args.seed)
        calibration = rng.choice(np.asarray(eligible, dtype=np.uint64), min(48, len(eligible)), replace=False)
        totals = np.zeros(len(ASTIGMATISM_CANDIDATES))
        count = 0
        message = f"Selecting astigmatism regularization on {len(calibration)} micrographs using training shells only."
        print_progress(message, job)
        for key in calibration:
            columns = micrograph_columns(arrays, micrographs[int(key)])
            value, data, options = prepare_micrograph(int(key), columns, astig_scope, 75.0)
            scores, n = astigmatism_prior_scores(data, value, options)
            totals += scores
            count += n
            del data
        chosen = int(np.argmax(totals))
        astig_scope, prior_width = ASTIGMATISM_CANDIDATES[chosen]
        def label(candidate):
            scope, width = candidate
            if scope == "micrograph":
                return "shared"
            return f"{width:g} Å" if width else "unrestrained"

        gains = "no informative pairs"
        if count:
            gains = ", ".join(f"{label(candidate)} {total / count:+.8f}"
                              for candidate, total in zip(ASTIGMATISM_CANDIDATES, totals))
        message = (f"Selected {label(ASTIGMATISM_CANDIDATES[chosen])} astigmatism from {count:,} particles. "
                   f"Mean inner-validation correlation changes: {gains}.")
        print_progress(message, job)
    if calibrate_siblings:

        widths, mask_info = sibling_width_grid(mask, pixel, args.defocus_range_A)
        sample = np.random.default_rng(args.seed).choice(sibling_mics, min(len(sibling_mics), 32), replace=False)
        scores_by_exposure, counts, ids = [], [], []
        note = f"Calibrating symmetry-sibling restraint on {len(sample)} micrographs with intact families."
        print_progress(note, job)
        for key in sample:
            columns = micrograph_columns(arrays, micrographs[int(key)])
            value, data, options = prepare_micrograph(int(key), columns, astig_scope, prior_width)
            unrestrained = {}
            if args.spatial_prior in {"xy", "auto"}:
                independent_edges, independent_target = spatial_graph(columns, value, args.spatial_prior,
                                                                      args.neighbor_distance_A)
                unrestrained = dict(edges=independent_edges, spatial_target=independent_target)
            scores, n = sibling_width_scores(data, value, options, columns, widths, unrestrained_options=unrestrained)
            if n:
                scores_by_exposure.append(scores)
                counts.append(n)
                ids.append(int(key))
            del data
        chosen, scores, se = select_sibling_width(widths, scores_by_exposure)
        sibling_width = widths[chosen]
        use_siblings = sibling_width > 0.
        label = lambda width: f"{width:.2f} Å" if width else "off"
        note = (f"Automatic sibling restraint selected {label(sibling_width)} from {sum(counts):,} families "
                f"on {len(counts)} informative micrographs. "
                f"Candidate scale {mask_info['scale_A']:.2f} Å ({mask_info['source']}). "
                "Mean inner-validation correlation changes: " +
                ", ".join(f"{label(w)} {s:+.7f}" for w, s in zip(widths, scores)) + ".")
        print_progress(note, job)
        if job is not None:
            details = dict(mask=mask_info, candidate_widths_A=widths, mean_inner_gain=scores.tolist(),
                           paired_se_from_best=[float(e) if np.isfinite(e) else None for e in se],
                           selected_width_A=sibling_width, micrograph_uid=ids, family_counts=counts,
                           inner_gain_by_micrograph=np.asarray(scores_by_exposure).tolist())
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "sibling_prior_calibration.json"
                path.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
                job.upload(path.name, path)
    report = []
    compact_examples = [] if job is not None and args.retry_compact_outliers else None
    retry_grids = {}
    if job is not None:

        filament_examples = []
        eligible_impact = np.asarray([key for key, indices in micrographs.items() if len(indices) >= args.min_micrograph_particles
                                      or "particle" in (args.defocus, astig_scope)], dtype=np.uint64)
        impact_sample = set(map(int, np.random.default_rng(args.seed).choice(
            eligible_impact, size=min(len(eligible_impact), args.impact_micrographs), replace=False)))
        impact_moments = []
        diagnostic_deltas = np.empty((len(particles), 3), dtype=np.float32)
        diagnostic_windows = np.empty(len(particles), dtype=np.float32) if variable_windows else None
        within_deltas = np.empty_like(diagnostic_deltas) if "particle" in (args.defocus, astig_scope) else None
        diagnostic_uncertainty = np.empty_like(diagnostic_deltas)
        diagnostic_held_out = np.empty((len(particles), 2), dtype=np.float32)
        saved_alpha = None
        diagnostic_gain = None
        alpha_field = "alignments3D/alpha"
        if alpha_field in fields:
            alpha = np.asarray(particles[alpha_field])
            if (alpha.shape == (len(particles),) and alpha.dtype.kind in "fiu"
                    and np.any(np.isfinite(alpha) & (alpha > 0))):
                saved_alpha = alpha
                diagnostic_gain = np.empty(len(particles), dtype=np.float32)
        profile_rows = np.zeros(len(particles), dtype=bool)
        rng = np.random.default_rng(0)
        if args.defocus != "fixed":
            profile_rows[rng.choice(len(particles), size=min(9, len(particles)), replace=False)] = True
        astig_rows = np.zeros(len(particles), dtype=bool)
        if args.astigmatism == "particle":
            astig_rows[rng.choice(len(particles), size=min(3, len(particles)), replace=False)] = True
        astig_grid = np.linspace(-args.astigmatism_range_A, args.astigmatism_range_A, 25)
        astig_examples = []
        profile_grid = np.linspace(-args.defocus_range_A, args.defocus_range_A, 81)
        profiles = []
    start = time.monotonic()
    last_log = start
    event_id = None
    processed = 0
    inputs = prepare_micrograph_inputs(micrographs, arrays, args.batch_size, stack_reader, executor,
                                      preserve_float16=half_image_transfer(model))
    for index, (micrograph, rows, columns, image_batches) in enumerate(inputs, 1):
        value, data, options = prepare_micrograph(micrograph, columns, astig_scope, prior_width, image_batches)
        scopes = [options["defocus_scope"], options["astigmatism_scope"]]
        fit = None
        retry_stats = {}
        compact_accepted = 0
        if args.retry_compact_outliers:
            grid_key = (tuple(map(int, columns["blob/shape"][0])), float(columns["blob/psize_A"][0]))
            if grid_key not in retry_grids:
                grid = model._grid(*grid_key)
                retry_grids[grid_key] = (*decision_and_assessment(data), grid[0][grid[5]].cpu().numpy())
            decision, assessment, withheld_indices = retry_grids[grid_key]
            data = replace(data, assessment=assessment)
            retry_stats = dict(compact_inspected=0, compact_retried=0, compact_accepted=0, compact_replaced_pixels=0)
            if decision is None:
                retry_stats["compact_insufficient_shells"] = len(rows)
        if scopes == ["fixed", "fixed"]:
            shifts = np.zeros_like(value)
        else:
            fit = fit_ctf(data, value, **options)
            shifts = fit.deltas.copy()
            if args.retry_compact_outliers:
                shifts, stats = retry_compact_particles(model, retry_reader, data, columns, value, fit, options,
                                                       decision, batch_size=args.batch_size, examples=compact_examples,
                                                       audit=retry_audit, withheld_indices=withheld_indices)
                retry_stats.update(stats)
                compact_accepted = stats["compact_accepted"]
        updated = value + shifts
        polar = defocus_polar(updated)
        invalid = ~np.isfinite(polar).all(axis=1)
        shifts[invalid] = 0
        updated[invalid] = value[invalid]
        changed_mean = shifts[:, 0] != 0
        changed_astig = np.any(shifts[:, 1:] != 0, axis=1)
        mean_only = changed_mean & ~changed_astig
        for field in CTF_FIELDS[:2]:
            derived[field][rows[mean_only]] = columns[field][mean_only] + shifts[mean_only, 0]
        for component, field in enumerate(CTF_FIELDS):
            derived[field][rows[changed_astig]] = polar[changed_astig, component]
        if fit is None or np.any(invalid) or compact_accepted:
            zero = np.zeros_like(shifts)
            scores = {
                "train_corr_before": score_ctf(data, zero),
                "train_corr_after": score_ctf(data, shifts),
                "held_out_corr_before": score_ctf(data, zero, validation=True),
                "held_out_corr_after": score_ctf(data, shifts, validation=True),
            }
        else:
            scores = {
                "train_corr_before": fit.train_before, "train_corr_after": fit.train_after,
                "held_out_corr_before": fit.validation_before, "held_out_corr_after": fit.validation_after,
            }
        row = report_row(micrograph, value, updated, shifts, invalid, options["edges"], options["subparticle_edges"], scores)
        if rebase_report:
            row.update(rebase_report[micrograph])
        row.update(defocus_start_range_A=args.defocus_range_A if scopes[0] != "fixed" else "",
                   defocus_grid_step_A=args.defocus_step_A if scopes[0] != "fixed" else "")
        if variable_windows:
            windows = getattr(fit, "defocus_window_A", None)
            if windows is None:
                windows = np.full(len(rows), args.defocus_range_A if scopes[0] != "fixed" else 0.)
            at_limit = np.isclose(np.abs(shifts[:, 0]), windows, rtol=1e-4, atol=.05) & (windows > 0)
            cap = args.defocus_max_range_A
            row.update(defocus_cap_A=cap if cap is not None else "",
                       defocus_incoming_p95_minus_p05_A=float(np.diff(np.percentile(value[:,0], [5, 95]))[0]),
                       defocus_window_expanded=int(np.count_nonzero(windows > args.defocus_range_A)),
                       defocus_outside_start=int(np.count_nonzero(np.abs(shifts[:,0]) > args.defocus_range_A + .05)),
                       defocus_window_p50_A=float(np.median(windows)), defocus_window_p90_A=float(np.percentile(windows,90)),
                       defocus_window_max_A=float(np.max(windows)), defocus_at_window_edge=int(at_limit.sum()),
                       defocus_at_hard_cap=int(np.count_nonzero(at_limit & np.isclose(windows, cap))) if cap else 0)
        if args.retry_compact_outliers:
            retry_stats.setdefault("compact_insufficient_shells", 0)
            row.update(retry_stats)
            row["assessment_change_from_first_fit"] = (
                finite_mean(scores["held_out_corr_after"] - fit.validation_after) if fit is not None else 0.)
        if data.rejected_fourier_count is not None:
            counts = data.rejected_fourier_count.cpu().numpy()
            supported = data.supported_fourier_count.cpu().numpy()
            row.update(fourier_rejected=int(counts.sum()), fourier_supported=int(supported.sum()),
                       particles_with_fourier_exclusions=int(np.count_nonzero(counts)),
                       fourier_excluded_fraction_p90=float(np.percentile(counts / supported, 90)))
        bending = options["filament_curvature"]
        tested = getattr(fit, "filament_start_A", None)
        selected = getattr(fit, "filament_selected_rows", None)
        if robust_filaments:
            proposal = options.get("filament_start")
            tried = np.flatnonzero(tested) if tested is not None else np.empty(0, dtype=np.intp)
            chosen = tried[selected[tried]] if tried.size else tried
            row.update(filament_suspect_sites=len(proposal.neighbors) if proposal is not None else 0,
                       filament_suspect_particles=int(np.count_nonzero(proposal.correction_A)) if proposal is not None else 0,
                       filament_tested_sites=len(np.unique(proposal.site_label[tried])) if tried.size else 0,
                       filament_selected_sites=len(np.unique(proposal.site_label[chosen])) if chosen.size else 0,
                       filament_start_accepted=int(chosen.size > 0),
                       filament_max_prediction_change_A=float(np.max(np.abs(tested))) if tested is not None else 0.,
                       filament_tested_at_cap=int(np.count_nonzero(
                           at_limit[tried] & np.isclose(windows[tried], cap))) if cap else 0,
                       filament_tested_outside_start=int(np.count_nonzero(
                           np.abs(shifts[tried, 0]) > args.defocus_range_A + .05)))
        row.update(subparticle_prior_A=sibling_width, subparticle_prior_mode=sibling_setting,
                   filament_bending_constraints=0 if bending is None else bending.shape[0],
                   particles_with_filament_restraint=0 if bending is None else len(np.unique(bending.indices)),
                   defocus_scope=scopes[0], astigmatism_scope=scopes[1],
                   astigmatism_prior_A=prior_width if scopes[1] == "particle" else "", ewald_sign=args.ewald_sign)
        report.append(row)
        if job is not None:
            if diagnostic_windows is not None:
                diagnostic_windows[rows] = windows
            if micrograph in impact_sample and fit is not None:
                pair = fit_complementary_shells(data, value, options)
                if pair is not None:
                    impact_moments.append(group_moments(*pair, columns["ctf/accel_kv"], columns["alignments3D/split"]))
            if bending is not None and bending.nnz:
                collect_filament_examples(filament_examples, columns, bending, value[:, 0], updated[:, 0],
                                          filament_start_A=tested, filament_start_accepted=selected)
            diagnostic_deltas[rows] = shifts
            if within_deltas is not None:
                within_deltas[rows] = shifts - shifts.mean(axis=0)
            uncertainty, gain = conditional_fit_diagnostics(data, shifts)
            if diagnostic_gain is not None:
                diagnostic_gain[rows] = gain
            if scopes[0] == "fixed":
                uncertainty[:, 0] = np.nan
            if scopes[1] == "fixed":
                uncertainty[:, 1:] = np.nan
            diagnostic_uncertainty[rows] = uncertainty
            diagnostic_held_out[rows, 0] = scores["held_out_corr_before"]
            diagnostic_held_out[rows, 1] = scores["held_out_corr_after"]
            examples = np.flatnonzero(profile_rows[rows])
            if len(examples) and scopes[0] != "fixed":
                extent = np.max(windows[examples]) if variable_windows else args.defocus_range_A
                offsets = np.unique(np.r_[profile_grid, np.linspace(-extent, extent, 81), shifts[examples, 0]])
                training, validation = sample_defocus_profiles(data, shifts, examples, offsets)
                for k, example in enumerate(examples):
                    keep = np.abs(offsets) <= windows[example] if variable_windows else slice(None)
                    profiles.append({"uid": int(columns["uid"][example]), "fitted_A": shifts[example, 0],
                                     "offsets_A": offsets[keep], "training": training[k, keep], "validation": validation[k, keep],
                                     "sigma_A": uncertainty[example, 0]})
            for example in np.flatnonzero(astig_rows[rows]):
                training, validation = astigmatism_score_surface(data, shifts, example, astig_grid)
                astig_examples.append({"uid": int(columns["uid"][example]), "fitted_A": shifts[example, 1:],
                                       "offsets_A": astig_grid, "training": training, "validation": validation})
        processed += len(rows)
        now = time.monotonic()
        if index in (1, len(micrographs)) or now - last_log > 15:
            total = len(micrographs)
            rate = processed / max(now - start, 1e-9)
            message = (f"Micrographs {index:,}/{total:,}, particles {processed:,}/{len(particles):,} "
                       f"({100 * processed / len(particles):.1f}%), {rate:,.0f} particles/s, "
                       f"elapsed {now - start:.0f} s, ETA {(len(particles) - processed) / rate:.0f} s")
            if job is None:
                print_progress(message)
            else:
                if event_id is None:
                    event_id = job.log(message, name="ctf_progress")
                else:
                    job.log(message, id=event_id)
            last_log = now
        del data
    if job is not None:
        plot_range = args.defocus_max_range_A or args.defocus_range_A
        if robust_filaments:
            plot_range = max(plot_range, float(np.max(diagnostic_windows, initial=0.)))
        figures = plot_figures(
            diagnostic_deltas, diagnostic_held_out[:, 0], diagnostic_held_out[:, 1],
            diagnostic_uncertainty, profiles, defocus_scope=args.defocus,
            astigmatism_scope=astig_scope, defocus_range_A=plot_range,
            defocus_windows_A=diagnostic_windows,
            astigmatism_range_A=args.astigmatism_range_A, astigmatism_examples=astig_examples,
            saved_alpha=saved_alpha, profiled_gain=diagnostic_gain,
        )
        repeatability = summarize_groups(impact_moments, (args.defocus, astig_scope), args.seed)
        figures.append(impact_figure(diagnostic_deltas, arrays["ctf/accel_kv"], arrays["blob/psize_A"],
                                     args.min_fit_resolution_A, model.max_resolution_A, args.defocus, astig_scope,
                                     split_summary=repeatability, within_deltas=within_deltas))
        upload_impact_table(job, diagnostic_deltas, within_deltas, arrays, model, (args.defocus, astig_scope), repeatability)
        if args.defocus_max_range_A is not None:
            figures.append(adaptive_window_figure(diagnostic_windows, diagnostic_deltas[:, 0], report,
                                                  args.defocus_range_A, args.defocus_max_range_A))
        if args.spatial_prior in {"filament", "auto"}:
            count = sum(r["filament_bending_constraints"] for r in report)
            total = sum(r["particles_with_filament_restraint"] for r in report)
            job.log(f"Applied {count:,} filament bending restraints to {total:,} of {len(particles):,} particles.")
            if robust_filaments:
                suspect = sum(r["filament_suspect_sites"] for r in report)
                tested_sites = sum(r["filament_tested_sites"] for r in report)
                selected_count = sum(r["filament_selected_sites"] for r in report)
                beyond = sum(r["filament_tested_outside_start"] for r in report)
                job.log(f"Flagged {suspect:,} filament sites and tested {tested_sites:,} with two or more nearby "
                        f"positions passing the training signal check. {selected_count:,} tested sites belonged "
                        f"to groups where the second start improved the penalized training fit. {beyond:,} tested particles finished "
                        "outside the initial defocus range.")
                capped = sum(r["filament_tested_at_cap"] for r in report)
                if capped:
                    job.log(f"{capped:,} tested filament particles reached the ±{args.defocus_max_range_A:g} Å "
                            "cap. Remaining defocus errors can pull neighboring segments away from the trace.")
                if tested_sites and impact_moments:
                    job.log("Both shell fits use the same incoming filament geometry. Agreement can reflect the "
                            "restraint even when an individual segment has little image signal.")
            filament_plot = filament_curvature_figure(filament_examples)
            if filament_plot is not None:
                figures.append(filament_plot)
        if args.defocus == "particle" and sibling_fields <= fields:
            sibling_columns = {**arrays, **{field: np.asarray(particles[field]) for field in sibling_fields - arrays.keys()}}
            figure, caption = sibling_defocus_figure(sibling_columns, derived)
            if figure is None:
                job.log(caption)
            else:
                figures.append((figure, caption))
        if args.retry_compact_outliers or args.fourier_outlier_power or args.exclude_band_A:
            extra, message = contaminant_figures(report, compact_examples)
            figures.extend(extra)
            job.log(message)
        for figure, caption in figures:
            try:
                log_ctf_figure(job, figure)
                job.log(caption)
            finally:
                figure.clear()
    return finish(report)


def cs_field(model, name, default=None):
    """Read a field from either an SDK model or the equivalent API object."""
    return model.get(name, default) if isinstance(model, dict) else getattr(model, name, default)


def cryosparc_worker_gpu_info(worker_bin):
    """Read CryoSPARC's CUDA ordinal-to-PCI mapping from the local worker."""
    import os
    import subprocess

    if not worker_bin:
        raise ValueError("CryoSPARC did not report the local worker executable for GPU inspection")
    env = os.environ.copy()
    # Query the registration order independently of the launcher's CUDA mask.
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("CUDA_DEVICE_ORDER", None)
    try:
        probe = subprocess.run([worker_bin, "info", "--format", "json", "--gpu"],
                               capture_output=True, text=True, timeout=15, check=True, env=env)
        rows = json.loads(probe.stdout)["gpu_info"]
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not read CryoSPARC worker GPU PCI identities: {exc}") from exc
    if not isinstance(rows, list) or any(not isinstance(row, dict) or type(row.get("id")) is not int for row in rows):
        raise ValueError("CryoSPARC worker returned invalid GPU information")
    by_index = {row["id"]: row for row in rows}
    if len(by_index) != len(rows):
        raise ValueError("CryoSPARC worker returned duplicate GPU IDs")
    return by_index


class _CryoSPARCUnreachable(RuntimeError):
    """A read or status notification could not reach the CryoSPARC service."""


class _GPUAllocationListUnavailable(_CryoSPARCUnreachable):
    """An incomplete scan can establish that a slot is busy."""

    def __init__(self, message, occupied):
        super().__init__(message)
        self.occupied = frozenset(occupied)


def _cryosparc_request(operation, method, *args, **kwargs):
    """Identify transport failures separately from permissions and malformed server responses."""
    import errno
    import warnings

    try:
        with warnings.catch_warnings():
            # The SDK immediately retries the same request three times. Report only
            # the final failure, including when the request itself forwards stderr.
            warnings.filterwarnings("ignore", message=r"\*{3} API client .*failed due to .*\(attempt ",
                                    category=UserWarning, module=r"cryosparc\.api$")
            return method(*args, **kwargs)
    except Exception as exc:
        network = isinstance(exc, (ConnectionError, TimeoutError)) or (
            isinstance(exc, OSError) and exc.errno in {
                errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.ETIMEDOUT,
            })
        if not network:
            try:
                from httpx import NetworkError, ProxyError, RemoteProtocolError, TimeoutException
            except ImportError:
                pass
            else:
                network = isinstance(exc, (NetworkError, ProxyError, RemoteProtocolError, TimeoutException))
        if network:
            raise _CryoSPARCUnreachable(f"Could not {operation}: {exc}") from exc
        raise RuntimeError(f"Could not {operation}: {exc}") from exc


def _local_gpu_hostnames():
    import socket

    names = {name.lower().rstrip(".") for name in (socket.gethostname(), socket.getfqdn()) if name}
    return names | {name.split(".", 1)[0] for name in names}


def registered_ctf_gpus(cs):
    """Return registered local slots matched to visible physical devices, independent of occupancy."""
    hosts = _local_gpu_hostnames()
    targets = _cryosparc_request("read CryoSPARC worker GPUs", cs.get_targets)
    nodes = [target for target in targets if str(cs_field(target, "hostname") or "").lower().rstrip(".") in hosts
             and cs_field(cs_field(target, "config"), "type") == "node"]
    if len(nodes) != 1:
        raise ValueError("GPU selection requires exactly one CryoSPARC worker matching this hostname")
    config = cs_field(nodes[0], "config")
    # config.gpus also describes GPUs excluded from scheduling. Only GPU
    # resource slots represent devices that this CryoSPARC worker may use.
    slots = cs_field(cs_field(config, "resource_slots"), "GPU")
    if not isinstance(slots, (list, tuple)) or any(type(index) is not int or index < 0 for index in slots):
        raise ValueError("CryoSPARC did not report valid GPU resource slots for this worker")
    if not slots:
        return {}
    metadata = cryosparc_worker_gpu_info(cs_field(nodes[0], "worker_bin_path"))
    devices = {index: metadata.get(index, {}) for index in sorted(set(slots))}
    if any(not row.get("bus_id") for row in devices.values()):
        raise ValueError("Could not identify every registered CryoSPARC GPU by PCI address")
    # Registration stores a model per ordinal. The current worker probe can give
    # a valid PCI address for the wrong card after hardware or CUDA ordering changes.
    registered = {cs_field(row, "id"): cs_field(row, "name") for row in cs_field(config, "gpus") or ()}
    for index, row in devices.items():
        name = registered.get(index)
        if name and _gpu_model(name) != _gpu_model(row.get("name")):
            raise ValueError(f"CryoSPARC GPU {index} is registered as {name}, but the worker now reports "
                             f"{row.get('name') or 'an unknown model'}. Check the worker GPU registration.")
    return match_cryosparc_gpus(devices)


def _allocated_ctf_gpus(cs):
    """Return all allocated slots, or report the occupied slots seen before a connection failure."""
    hosts = _local_gpu_hostnames()
    busy = set()
    after, limit = None, 100
    active = ["launched", "started", "running", "waiting"]
    while True:
        try:
            jobs = _cryosparc_request("read CryoSPARC GPU allocations", cs.api.jobs.find,
                                          after=after, limit=limit, status=active)
        except _CryoSPARCUnreachable as exc:
            raise _GPUAllocationListUnavailable(str(exc), busy) from exc
        for job in jobs:
            allocation = cs_field(job, "resources_allocated")
            worker = cs_field(allocation, "hostname") or cs_field(cs_field(allocation, "target"), "hostname")
            if str(worker or "").lower().rstrip(".") in hosts:
                assigned = cs_field(cs_field(allocation, "slots"), "GPU")
                if not isinstance(assigned, (list, tuple)) or any(type(index) is not int for index in assigned):
                    raise ValueError("CryoSPARC did not report valid allocated GPU slots for a local job")
                busy.update(assigned)
        if len(jobs) < limit:
            return busy
        next_page = cs_field(jobs[-1], "id")
        if not next_page or next_page == after:
            raise RuntimeError("Could not read all active CryoSPARC GPU allocations")
        after = next_page


@dataclass(frozen=True)
class LocalGPU:
    index: int
    uuid: str
    pci_bus_id: str
    name: str
    free_mib: int | None


def _gpu_uuid(value):
    import re

    value = str(value).strip().lower()
    if value.startswith("gpu-"):
        value = value[4:]
    if not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value):
        raise ValueError(f"Unrecognized NVIDIA GPU UUID: {value}")
    return "GPU-" + value


def _nvidia_smi_rows(query):
    import subprocess

    try:
        result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not inspect local NVIDIA GPUs with nvidia-smi: {exc}") from exc
    if result.stdout.strip() == "No running processes found":
        return []
    return [tuple(value.strip() for value in row) for row in csv.reader(result.stdout.splitlines()) if row]


def local_gpu_inventory():
    """Get physical identities from NVML; its indices are not CUDA ordinals."""
    devices = []
    try:
        for index, uuid, pci, name, free in _nvidia_smi_rows("--query-gpu=index,uuid,pci.bus_id,name,memory.free"):
            memory = None if free in {"N/A", "[N/A]", "[Not Supported]"} else int(free)
            devices.append(LocalGPU(int(index), _gpu_uuid(uuid), pci, name, memory))
    except ValueError as exc:
        raise RuntimeError(f"Could not read NVIDIA GPU inventory: {exc}") from exc
    if len({device.uuid for device in devices}) != len(devices):
        raise RuntimeError("Duplicate UUIDs in NVIDIA GPU inventory")
    return devices


def nvidia_compute_gpus():
    """Identify every GPU with a compute process, including other users' processes."""
    try:
        return {_gpu_uuid(uuid) for uuid, _pid in _nvidia_smi_rows("--query-compute-apps=gpu_uuid,pid")}
    except ValueError as exc:
        raise RuntimeError(f"Could not read NVIDIA GPU compute processes: {exc}") from exc


# Resolve CUDA ordinals in a fresh process because the driver latches device
# visibility and order when initialized. The probe creates no CUDA context.
_CUDA_GPU_UUID_QUERY = """
import ctypes
import uuid

cuda = ctypes.CDLL('libcuda.so.1')

def check(status):
    if status:
        raise RuntimeError(f'CUDA driver error {status}')

status = cuda.cuInit(0)
if status == 100:  # CUDA_ERROR_NO_DEVICE
    raise SystemExit(0)
check(status)
count = ctypes.c_int()
check(cuda.cuDeviceGetCount(ctypes.byref(count)))
get_uuid = getattr(cuda, 'cuDeviceGetUuid_v2', None) or cuda.cuDeviceGetUuid
for ordinal in range(count.value):
    device = ctypes.c_int()
    check(cuda.cuDeviceGet(ctypes.byref(device), ordinal))
    raw = (ctypes.c_ubyte * 16)()
    check(get_uuid(ctypes.byref(raw), device))
    print('GPU-' + str(uuid.UUID(bytes=bytes(raw))))
"""


def cuda_gpu_uuids():
    """Resolve the actual CUDA order and visibility set inherited by this process."""
    import subprocess

    try:
        result = subprocess.run([sys.executable, "-c", _CUDA_GPU_UUID_QUERY],
                                capture_output=True, text=True, check=True, timeout=10)
        return [_gpu_uuid(line) for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Could not resolve CUDA device ordinals with the NVIDIA driver") from exc


def _pci_gpu_address(value):
    import re

    match = re.fullmatch(r"([0-9a-f]+):([0-9a-f]+):([0-9a-f]+)(?:\.([0-9a-f]+))?",
                         str(value).strip().lower())
    return tuple(int(part, 16) for part in match.groups() if part is not None) if match else None


def _gpu_model(name):
    # Older drivers omit the NVIDIA prefix from the same card's model name.
    return " ".join(str(name or "").casefold().split()).removeprefix("nvidia ")


def match_cryosparc_gpus(scheduler_devices):
    """Match registered CryoSPARC IDs to NVIDIA UUIDs, preserving inherited visibility."""
    import os

    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not scheduler_devices or (mask is not None and mask.strip() in {"", "-1"}):
        return {}
    devices = local_gpu_inventory()
    by_uuid = {device.uuid: device for device in devices}
    by_pci = {}
    for device in devices:
        address = _pci_gpu_address(device.pci_bus_id)
        if address is not None:
            if address in by_pci:
                raise RuntimeError(f"Duplicate PCI address in NVIDIA GPU inventory: {device.pci_bus_id}")
            by_pci[address] = device
    visible = set(cuda_gpu_uuids())
    matched = {}
    for index, metadata in scheduler_devices.items():
        uuid = metadata.get("uuid")
        bus = metadata.get("bus_id")
        address = _pci_gpu_address(bus)
        if bus and address is None:
            raise RuntimeError(f"Invalid PCI address for CryoSPARC GPU {index}: {bus}")
        if uuid:
            device = by_uuid.get(_gpu_uuid(uuid))
            if device is not None and address is not None:
                observed = _pci_gpu_address(device.pci_bus_id)
                if observed is None or observed[:len(address)] != address:
                    raise RuntimeError(f"Conflicting UUID and PCI address for CryoSPARC GPU {index}")
        elif address is not None:
            # CryoSPARC's worker info can omit the PCI function and use fewer domain digits.
            candidates = [gpu for pci, gpu in by_pci.items() if pci[:len(address)] == address]
            if len(candidates) > 1:
                raise RuntimeError(f"Ambiguous PCI address for CryoSPARC GPU {index}: {bus}")
            device = candidates[0] if candidates else None
        else:
            raise RuntimeError(f"No UUID or PCI address for CryoSPARC GPU {index}")
        if device is None or device.uuid not in visible:
            continue
        name = metadata.get("name")
        if name and _gpu_model(name) != _gpu_model(device.name):
            raise RuntimeError(f"CryoSPARC GPU {index} is registered as {metadata['name']}, but CUDA resolves to {device.name}")
        if any(other.uuid == device.uuid for other in matched.values()):
            raise RuntimeError(f"Multiple CryoSPARC GPU IDs resolve to NVIDIA device {device.uuid}")
        matched[index] = device
    return matched


@dataclass
class _ManualGPUFallback:
    slot: int
    uuid: str
    pinned_request: bool
    reserved: bool = False
    incomplete: bool = False

    def check_identity(self, devices):
        gpu = devices.get(self.slot)
        if gpu is None or gpu.uuid != self.uuid:
            raise ValueError(f"CryoSPARC GPU {self.slot} no longer matches the selected GPU {self.uuid}. "
                             "Select the GPU again.")


def ctf_gpu_snapshot(cs, *, fallback=None):
    """Return visible registered local GPU slots and the ones already occupied."""
    devices = registered_ctf_gpus(cs)
    if fallback is not None and fallback.pinned_request:
        fallback.check_identity(devices)
    if not devices:
        return {}, set()
    try:
        allocated = _allocated_ctf_gpus(cs)
    except _CryoSPARCUnreachable as exc:
        if fallback is None:
            raise
        fallback.check_identity(devices)
        # Manual approval is for a single physical GPU. A reservation seen on any
        # previous page or poll remains binding until a complete query clears it.
        fallback.incomplete = True
        fallback.reserved = fallback.reserved or fallback.slot in getattr(exc, "occupied", ())
        devices = {fallback.slot: devices[fallback.slot]}
        allocated = {fallback.slot} if fallback.reserved else set()
    else:
        if fallback is not None:
            fallback.incomplete = False
            fallback.reserved = fallback.slot in allocated
    compute = nvidia_compute_gpus()
    occupied = {index for index, device in devices.items() if index in allocated or device.uuid in compute}
    return devices, occupied


def select_ctf_gpu(request, devices, occupied):
    """Resolve cuda or cuda:<CryoSPARC slot> to an idle physical GPU."""
    import re

    if request == "cuda":
        if not devices:
            raise ValueError("No locally registered CryoSPARC GPUs are visible to CUDA.")
        idle = devices.keys() - occupied
        if not idle:
            return None
        index = min(idle, key=lambda slot: (-(devices[slot].free_mib or 0), slot))
    else:
        match = re.fullmatch(r"cuda:([0-9]+)", str(request))
        if not match:
            raise ValueError(f"Invalid GPU selection {request!r}. Use cuda or cuda:<CryoSPARC GPU ID>.")
        index = int(match[1])
        if index not in devices:
            eligible = ", ".join(map(str, sorted(devices))) or "none"
            raise ValueError(f"CryoSPARC GPU ID {index} is unavailable on this host. Eligible IDs: {eligible}.")
        if index in occupied:
            return None
    return index, devices[index]


def _gpu_description(card):
    return f"{card.name}, PCI {card.pci_bus_id} (nvidia-smi {card.index})"


def configure_ctf_gpu(args, cs):
    """Choose any manual fallback while the launcher still has access to the terminal."""
    if args.device == "cpu":
        return
    while True:
        try:
            devices = registered_ctf_gpus(cs)
            break
        except _CryoSPARCUnreachable as exc:
            print_progress(f"{exc}. Retrying in 10 seconds. Your setup is retained.")
            time.sleep(10)
    select_ctf_gpu(args.device, devices, set())
    if args.fallback_gpu is not None:
        _, card = select_ctf_gpu(f"cuda:{args.fallback_gpu}", devices, set())
        args.gpu_fallback_uuid = card.uuid
        return
    if not args.interactive:
        return

    guide = _GUIDE.get()
    reserved = guide.reserved_gpu_slots if guide is not None else set()
    try:
        allocated = _allocated_ctf_gpus(cs)
    except _CryoSPARCUnreachable as exc:
        reserved.update(getattr(exc, "occupied", ()))
    else:
        reserved.clear()
        reserved.update(allocated)
        return

    print("CryoSPARC's GPU allocation list is unavailable. A reserved GPU can look idle in nvidia-smi.")
    try:
        compute = nvidia_compute_gpus()
    except (OSError, RuntimeError) as exc:
        print(f"Could not check local GPU activity. {exc}")
        compute = None
    choices = [("wait", "Wait for CryoSPARC to confirm availability")]
    for slot, card in sorted(devices.items()):
        key = f"cuda:{slot}"
        if args.device not in ("cuda", key):
            continue
        description = _gpu_description(card)
        if slot in reserved:
            print(f"  {key}   {description}   Reserved by CryoSPARC")
        elif compute is None:
            print(f"  {key}   {description}   Local activity unknown")
        elif card.uuid in compute:
            print(f"  {key}   {description}   In use")
        else:
            choices.append((key, f"{description}   No local compute process"))
    selected = choose_option("Wait or select a fallback GPU", choices, "wait")
    if selected != "wait":
        args.device = selected
        args.fallback_gpu = int(selected.split(":")[1])
        args.gpu_fallback_uuid = devices[args.fallback_gpu].uuid


def check_runtime_dependencies(args, *, check_fit_settings=True):
    """Check imports and the requested compute device in the worker's Python environment."""
    import os
    import shlex

    if check_fit_settings and not args.dry_run and os.name != "posix":
        raise RuntimeError("Starting a detached External job requires a POSIX host (Linux or macOS).")
    python = shlex.quote(sys.executable)
    dependencies = [("numpy", "numpy"), ("torch", "torch"), ("scipy.sparse.linalg", "scipy"),
                    ("mrcfile", "mrcfile"), ("cryosparc.tools", "cryosparc-tools")]
    if check_fit_settings and not args.dry_run:
        dependencies.append(("matplotlib.backends.backend_agg", "matplotlib"))
    for module, package in dependencies:
        try:
            imported = import_module(module)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            message = (f"Could not import {module} with {sys.executable} ({exc}).\n"
                       f"Install {package} in this environment with\n  {python} -m pip install {package}")
            if package == "torch" and str(args.device).startswith("cuda"):
                message += ("\nFor a CUDA-specific wheel, choose the build compatible with your driver at "
                            "https://pytorch.org/get-started/locally/ and use its index URL with the command above.")
            raise RuntimeError(message) from exc
        if module == "torch":
            torch = imported

    if not check_fit_settings:
        return
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid PyTorch device {args.device!r}: {exc}") from exc
    if device.type == "cuda":
        # CUDA discovery here would initialize Torch against every device on the host.
        # Inspect only the installed build until a registered, idle GPU has been assigned.
        if torch.version.cuda is None:
            raise RuntimeError(f"PyTorch in {sys.executable} was built without CUDA. Select --device cpu or "
                               "install a CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/.")
    elif str(device) != "cpu":
        raise ValueError("Select cpu, cuda, or cuda:<CryoSPARC GPU ID>.")


@contextmanager
def ctf_compute_settings(cs, args, job=None):
    """Bind the fitting process to one idle registered GPU before Torch queries any CUDA device."""
    import os

    if args.device == "cpu":
        yield args
        return
    with acquire_ctf_gpu(cs, args.device, job, fallback_slot=getattr(args, "fallback_gpu", None),
                         fallback_uuid=getattr(args, "gpu_fallback_uuid", None)) as (index, gpu):
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        try:
            import torch
            if torch.cuda.is_initialized():
                raise RuntimeError(f"CUDA was initialized before CryoSPARC GPU selection. Launch {Path(__file__).name} "
                                   "in a fresh Python process to apply the GPU assignment.")
            selected = f"CryoSPARC GPU {index}, {gpu.name}, PCI {gpu.pci_bus_id} (nvidia-smi {gpu.index}, {gpu.uuid})"
            print_progress(f"Selected {selected}. PyTorch will use cuda:0.", job)
            try:
                if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                    raise RuntimeError("PyTorch could not see exactly one CUDA device after applying its UUID mask")
                # A real kernel checks the wheel's compiled architectures as well as the driver.
                torch.ones(1, device="cuda:0").add_(1).item()
            except (RuntimeError, OSError, AssertionError) as exc:
                raise RuntimeError(f"PyTorch {torch.__version__} in {sys.executable} could not execute on {selected}. "
                                   f"Check the driver and the PyTorch CUDA build. {exc}") from exc
            settings = copy(args)
            settings.device = "cuda:0"
            yield settings
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous


def connect_cryosparc(instance_info):
    from cryosparc.tools import CryoSPARC

    settings = {} if instance_info is None else json.loads(instance_info.expanduser().read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Instance info must be a JSON object")
    try:
        cs = CryoSPARC(**settings)
    except TypeError as exc:
        raise ValueError(f"Invalid CryoSPARC connection settings. {exc}") from exc
    if not cs.test_connection():
        raise RuntimeError("Could not connect to CryoSPARC")
    return cs


def select_inputs(args, cs):
    if args.interactive and args.project is None:
        args.project = choose_option("Project", ((project.uid, project.title) for project in cs.find_projects()))
    project = cs.find_project(args.project)
    if args.interactive and args.workspace is None:
        args.workspace = choose_option("Workspace", ((workspace.uid, workspace.title) for workspace in project.find_workspaces()))
    project.find_workspace(args.workspace)
    if args.interactive:
        particle = guided_source(project, args.particles, "Aligned particles", PARTICLE_OUTPUT)
        volume = guided_source(project, args.volume, "Reference half-maps", VOLUME_OUTPUT, default_job=particle[0])
        args.particles = f"{particle[0].uid}:{particle[1]}"
        args.volume = f"{volume[0].uid}:{volume[1]}"
    else:
        particle = source_group(project, args.particles, *PARTICLE_OUTPUT)
        volume = source_group(project, args.volume or particle[0].uid, *VOLUME_OUTPUT)
    return project, particle, volume


def _configure_inputs(args, cs, guide):
    project, particle, volume = select_inputs(args, cs)
    directory = (args.project_dir or Path(project.model.project_dir)).expanduser()
    if not directory.is_dir():
        raise ValueError(f"Project directory is inaccessible: {directory}; check --project-dir")
    if not args.interactive:
        return project, particle, volume, directory, None
    particle_job, particle_group, particle_slots = particle
    volume_job, volume_group, volume_slots = volume
    choose_reference_mask(args, volume_job, volume_group, volume_slots)
    key = (args.project, particle_job.uid, particle_group)
    # An explicit dry run reuses the same rows in the foreground fitter. Otherwise
    # fetch only the metadata that determines which priors to offer in the chooser.
    full_dataset = args.dry_run
    if guide.particle_source != key:
        guide.particles = guide.particle_source = guide.has_siblings = None
        print_progress(f"Reading particle metadata from {particle_job.uid}:{particle_group}")
        if full_dataset:
            guide.particles = particle_job.load_output(particle_group)
        else:
            slots = ["location"]
            if "filament" in particle_slots:
                slots.append("filament")
            if "sym_expand" in particle_slots:
                slots.extend(("sym_expand", "alignments3D"))
            guide.particles = particle_job.load_output(particle_group, slots=slots)
        guide.particle_source = key
    if not len(guide.particles):
        raise ValueError(f"{particle_job.uid}:{particle_group} contains no particles")
    guided_fit(args, guide.particles, volume_slots, cs=cs)
    validate_args(args)
    return project, particle, volume, directory, guide.particles if full_dataset else None


def select_refinement_rows(args, particles, job=None):
    import numpy as np

    fields = set(particles.fields())
    missing = sorted(set(REQUIRED_PARTICLE_FIELDS) - fields)
    if missing or not len(particles):
        raise ValueError(f"Input particles must be nonempty with required fields; missing: {', '.join(missing)}")
    if args.subparticle_prior_A not in ("auto", 0.) and not set(SUBPARTICLE_FIELDS) <= fields:
        raise ValueError("The requested sibling restraint requires sym_expand/src_uid and sym_expand/idx")
    if args.spatial_prior == "xy" and not set(XY_FIELDS) <= fields:
        raise ValueError("The XY spatial prior requires micrograph shape, pixel size and fractional X/Y positions")
    if getattr(args, "isotropic_mag", "off") in ("position", "combined", "detector") and not set(XY_FIELDS[:2]) <= fields:
        raise ValueError("Position-dependent magnification requires fractional X/Y pick coordinates")
    if args.spatial_prior == "filament" and (FILAMENT_FIELD not in fields or (
        TRACK_FIELD not in fields and not set(XY_FIELDS) <= fields
    )):
        raise ValueError("The filament prior requires filament UID and track position or valid micrograph coordinates")
    micrograph_ids = np.asarray(particles["location/micrograph_uid"])
    if micrograph_ids.dtype.kind not in "iu" or np.any(micrograph_ids <= 0):
        raise ValueError("Every input particle must have a positive integer micrograph UID")
    if not np.isin(particles["alignments3D/split"], (0, 1)).all():
        raise ValueError("CryoSPARC alignments3D/split must contain only 0 for half A and 1 for half B")
    if len(np.unique(particles["uid"])) != len(particles):
        raise ValueError("Input particle UIDs are duplicated")
    micrographs = micrograph_rows(micrograph_ids)
    if args.max_micrographs is not None:
        available = np.array([id_ for id_, rows in micrographs.items()
                              if len(rows) >= args.min_micrograph_particles], dtype=np.uint64)
        if not len(available):
            raise ValueError("No micrograph meets --min-micrograph-particles for sampling")
        rng = np.random.default_rng(args.seed)
        selected = rng.choice(available, size=min(args.max_micrographs, len(available)), replace=False)
        rows = np.sort(np.concatenate([micrographs[int(id_)] for id_ in selected]))
        particles = particles.take(rows)
        micrographs = micrograph_rows(micrograph_ids[rows])
    print_progress(f"Selected {len(particles):,} particles on {len(micrographs):,} micrographs", job)
    return particles, micrographs


def plot_exposure_source(args, project):
    if args.micrograph_plots and args.micrographs:
        return source_group(project, args.micrographs, "micrographs", "exposure", {"micrograph_blob"})
    return None


def execute_ctf_job(args, project, job):
    """Fit the connected particles and check their CTF slot before CryoSPARC finalizes passthrough."""
    import numpy as np

    directory = args.project_dir
    job.log(f"Loading aligned particles from {args.particles} and reference half-maps from {args.volume}.")
    particles, micrographs = select_refinement_rows(args, job.load_input("input_particles"), job)
    if getattr(args, "isotropic_mag", "off") != "off":
        check_isotropic_storage(particles, directory, job, args.isotropic_stack_precision)
        if args.isotropic_mag == "particle" and set(SUBPARTICLE_FIELDS) <= set(particles.fields()):
            job.log("Particle scales are fitted separately for symmetry copies. To share one scale per source "
                    "image, fit before expansion or select a micrograph model.")
    volume_job, volume_group, volume_slots = source_group(project, args.volume, *VOLUME_OUTPUT)
    geometry = volume_geometry(volume_job, volume_group, volume_slots, directory, not args.no_mask, args.mask_slot)
    exposure_source = plot_exposure_source(args, project)
    derived, report = refine_particles(args, particles, micrographs, directory, geometry,
                                       job=job, plot_figures=diagnostic_figures)
    with tempfile.TemporaryDirectory() as temporary_directory:
        report_path = Path(temporary_directory) / REPORT_NAME
        write_report(report_path, report)
        job.upload(REPORT_NAME, report_path)
    if args.report is not None:
        write_report(args.report, report)
    if "held_out_corr_after" in report[0]:
        improvements = np.array([row["held_out_corr_after"] - row["held_out_corr_before"] for row in report])
        counts = np.array([row["particles"] for row in report])
        valid = np.isfinite(improvements)
        held_out = np.average(improvements[valid], weights=counts[valid]) if np.any(valid) else math.nan
        job.log(f"Mean held-out Fourier correlation change {held_out:+.5f}. Micrograph report: {REPORT_NAME}")
    _retry_ctf_read("check External job status", _check_ctf_job_running, job)
    job.save_output("particles", derived)
    if args.micrograph_plots:
        log_micrograph_overlays(args, job, particles, derived, micrographs, directory, report, exposure_source)
    saved_ctf = _retry_ctf_read("reload saved particle values", lambda: project.find_job(job.uid).load_output(
        "particles", slots=_ctf_output_slots(args, derived.fields())))
    verify_publish(derived, saved_ctf, derived)
    return particles, derived


def run(args):
    check_runtime_dependencies(args, check_fit_settings=not args.interactive)
    cs = connect_cryosparc(args.instance_info)
    if args.interactive:
        print("\nCryoSPARC CTF refinement\nType b or back at any prompt to go back.")
        guide = _GuidedAnswers()
        token = _GUIDE.set(guide)
        original = args
        try:
            while True:
                # Rebuild settings from the flags on Back so abandoned branches leave no state.
                args = copy(original)
                try:
                    configured = _configure_inputs(args, cs, guide)
                    check_runtime_dependencies(args)
                    configure_ctf_gpu(args, cs)
                    break
                except _GoBack:
                    continue
        finally:
            _GUIDE.reset(token)
        del guide
    else:
        configured = _configure_inputs(args, cs, None)
        if not args.dry_run or args.fallback_gpu is not None:
            configure_ctf_gpu(args, cs)
    project, particle, volume, directory, particles = configured
    del configured
    particle_job, particle_group, particle_slots = particle
    volume_job, volume_group, volume_slots = volume
    geometry = volume_geometry(volume_job, volume_group, volume_slots, directory, not args.no_mask, args.mask_slot)
    movie_source = source_group(project, args.acquisition_movies, *MOVIE_OUTPUT) if args.acquisition_movies else None
    if movie_source:
        args.acquisition_movies = f"{movie_source[0].uid}:{movie_source[1]}"
    if args.dry_run:
        if particles is None:
            particles = particle_job.load_output(particle_group)
        particles, micrographs = select_refinement_rows(args, particles)
        if movie_source:
            movies = movie_source[0].load_output(movie_source[1], slots=["movie_blob"])
            args._detector_groups = prepare_detector_groups(args, particles, micrographs, directory, movies=movies)
        with ctf_compute_settings(cs, args) as fit_args:
            _, report = refine_particles(fit_args, particles, micrographs, directory, geometry)
        write_report(args.report, report)
        print_progress(f"Wrote {args.report}")
        return

    del particles
    args.project_dir = directory.resolve()
    args.particles = f"{particle_job.uid}:{particle_group}"
    args.volume = f"{volume_job.uid}:{volume_group}"
    exposure_source = plot_exposure_source(args, project)
    if exposure_source is not None:
        args.micrographs = f"{exposure_source[0].uid}:{exposure_source[1]}"

    title = f"CTF refinement from {particle_job.uid}"
    if args.isotropic_mag != "off":
        title += f" · isotropic magnification ({args.isotropic_mag})"
    job = project.create_external_job(workspace_uid=args.workspace, title=title)
    endpoint = f"{args.project}/{args.workspace}/{job.uid}"
    try:
        job.add_input(type="particle", name="input_particles", min=1, max=1,
                      slots=[{"name": name, "dtype": dtype} for name, dtype in particle_slots.items()])
        reference_slots = ["map_half_A", "map_half_B"]
        if geometry[2] is not None:
            reference_slots.append(args.mask_slot or "mask_refine")
        job.add_input(type="volume", name="input_volume", min=1, max=1,
                      slots=[{"name": name, "dtype": "blob"} for name in reference_slots])
        job.connect("input_particles", particle_job.uid, particle_group)
        job.connect("input_volume", volume_job.uid, volume_group)
        if movie_source:
            movie_job, movie_group, slots = movie_source
            job.add_input(type="exposure", name="acquisition_movies", min=1, max=1,
                          slots=[{"name": "movie_blob", "dtype": slots["movie_blob"]}])
            job.connect("acquisition_movies", movie_job.uid, movie_group)
        if exposure_source is not None:
            exposure_job, group, slots = exposure_source
            job.add_input(type="exposure", name="plot_micrographs", min=1, max=1,
                          slots=[{"name": "micrograph_blob", "dtype": slots["micrograph_blob"]}])
            job.connect("plot_micrographs", exposure_job.uid, group)
        job.add_output(type="particle", name="particles", slots=_ctf_output_slots(args, particle_slots),
                       passthrough="input_particles")
        launch_ctf_worker(args, project.uid, job.uid)
    except BaseException as exc:
        try:
            job.refresh()
            if job.status not in ("failed", "completed", "killed", "aborted"):
                job.stop(error=f"Could not start CTF refinement: {str(exc) or type(exc).__name__}")
        except Exception as cleanup_error:
            raise RuntimeError(f"{endpoint} could not start: {exc}. Could not mark the job failed: {cleanup_error}") from exc
        raise
    try:
        print_progress(f"{endpoint} started. Follow the External job log in CryoSPARC. You can close this terminal.")
    except OSError:
        pass


def _check_ctf_job_running(job):
    status = job.refresh().status
    if status != "running":
        raise RuntimeError(f"CryoSPARC job {job.uid} is {status}; CTF refinement stopped")


def _retry_ctf_read(operation, method, *args, **kwargs):
    """A detached worker can wait for its master to return without restarting the fit."""
    while True:
        try:
            return _cryosparc_request(operation, method, *args, **kwargs)
        except _CryoSPARCUnreachable:
            time.sleep(10)


def _finish_ctf_job(job, *, expected="running", error=None):
    """Read the server state before retrying a terminal update whose reply was lost."""
    while True:
        status = _retry_ctf_read("read External job status", job.refresh).status
        if status != expected:
            return status
        try:
            _cryosparc_request("finalize External job", job.stop, **({"error": error} if error else {}))
            return "failed" if error else "completed"
        except _CryoSPARCUnreachable:
            time.sleep(10)


def _ctf_status_poll(job):
    """Check for a GUI stop between batches while limiting server requests."""
    next_check = 0.

    def check():
        nonlocal next_check
        if job is not None:
            now = time.monotonic()
            if now >= next_check:
                _retry_ctf_read("check External job status", _check_ctf_job_running, job)
                next_check = now + 15.

    return check


@contextmanager
def _ctf_job_run(job):
    """Finalize our run only while it remains active in CryoSPARC."""
    import traceback

    job.start("running")
    try:
        yield
        status = _finish_ctf_job(job)
        if status != "completed":
            raise RuntimeError(f"CryoSPARC job {job.uid} is {status}; CTF refinement stopped")
    except BaseException:
        _finish_ctf_job(job, error=traceback.format_exc())
        raise


_CTF_GPU_LOCK_DIR = Path("/tmp")


@contextmanager
def _ctf_gpu_lock(gpu_uuid):
    """Hold an advisory lock shared by CTF processes on this host."""
    import fcntl
    import hashlib
    import os
    import stat

    # /tmp is common across users even when their TMPDIRs differ. A fixed file
    # must stay in place so every process locks the same inode. Never truncate it.
    key = hashlib.sha256(gpu_uuid.lower().encode("ascii")).hexdigest()
    path = _CTF_GPU_LOCK_DIR / f"cryosparc-refine-ctf-{key}.lock"
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        # Publish the file only after chmod, including when the creating user's
        # umask is 077. Concurrent creators all end up opening the same file.
        with tempfile.NamedTemporaryFile(dir=_CTF_GPU_LOCK_DIR) as new:
            os.fchmod(new.fileno(), 0o444)
            try:
                os.link(new.name, path)
            except FileExistsError:
                pass
        descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o444:
            raise RuntimeError(f"Expected a read-only regular CTF GPU lock file at {path}")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            acquired = False
        else:
            acquired = True
        yield acquired
    finally:
        os.close(descriptor)


@contextmanager
def acquire_ctf_gpu(cs, request, job=None, *, fallback_slot=None, fallback_uuid=None):
    """Wait for a free CryoSPARC GPU and hold its physical UUID for the fit."""
    from functools import partial

    fallback = None
    snapshot = ctf_gpu_snapshot
    if fallback_slot is not None or fallback_uuid is not None:
        if (type(fallback_slot) is not int or fallback_slot < 0 or not fallback_uuid
                or request not in ("cuda", f"cuda:{fallback_slot}")):
            raise ValueError("GPU fallback requires a selected CryoSPARC slot and matching physical GPU UUID.")
        fallback = _ManualGPUFallback(fallback_slot, _gpu_uuid(fallback_uuid), request != "cuda")
        snapshot = partial(ctf_gpu_snapshot, fallback=fallback)
    next_notice = 0.
    last_reason = None
    while True:
        reason = "busy"
        selected = None
        with ExitStack() as claim:
            try:
                if job is not None:
                    _cryosparc_request("check the External job status", _check_ctf_job_running, job)
                devices, occupied = snapshot(cs)
                unavailable = set(occupied)
                while candidate := select_ctf_gpu(request, devices, unavailable):
                    gpu_id, gpu = candidate
                    if claim.enter_context(_ctf_gpu_lock(gpu.uuid)):
                        # Other programs and the CryoSPARC scheduler do not use this file lock.
                        current, busy = snapshot(cs)
                        available = current.get(gpu_id)
                        if available is not None and available.uuid == gpu.uuid and gpu_id not in busy:
                            if job is not None:
                                _cryosparc_request("check the External job status", _check_ctf_job_running, job)
                            if fallback is not None and fallback.incomplete:
                                message = (f"Using manually selected CryoSPARC GPU {gpu_id} ({available.name}, "
                                           f"PCI {available.pci_bus_id}). The allocation list is unavailable. "
                                           "NVIDIA reports no active compute process. A CryoSPARC assignment "
                                           "awaiting its first CUDA process may be invisible.")
                                _cryosparc_request("log manual GPU selection", print_progress, message, job)
                            selected = gpu_id, available
                            break
                        unavailable.update(busy)
                    if fallback is not None and fallback.incomplete:
                        unavailable.update(devices.keys() - {fallback.slot})
                    claim.close()
                    unavailable.add(gpu_id)
            except _CryoSPARCUnreachable as exc:
                reason = "connection"
                notice = f"{exc}. Waiting for a complete CryoSPARC GPU allocation check. Retrying in 10 seconds."
            # Exceptions in the fit itself must propagate. Only acquisition is retryable.
            if selected is not None:
                yield selected
                return
        if reason == "busy" and fallback is not None and fallback.incomplete:
            reason = "manual_busy"
            busy_reason = "has a known reservation" if fallback.reserved else "is in use"
            notice = (f"CryoSPARC GPU allocations are unavailable. Selected fallback GPU {fallback.slot} "
                      f"{busy_reason}. Checking every 10 seconds.")
        elif reason == "busy":
            target = "an idle CryoSPARC GPU" if request == "cuda" else f"CryoSPARC GPU {request.split(':')[1]} to be idle"
            notice = f"Waiting for {target}. Checking every 10 seconds."
        now = time.monotonic()
        if reason != last_reason or now >= next_notice:
            try:
                _cryosparc_request("log GPU availability", print_progress, notice, job)
            except _CryoSPARCUnreachable:
                # A master outage can also prevent logging. Poll the job and allocations
                # again before claiming any GPU, and retry the notice if still waiting.
                pass
            else:
                next_notice = now + 60.
                last_reason = reason
        time.sleep(10)


def _worker_settings(args):
    """Serialize only CLI options used by the fit, including paths resolved at launch."""
    skip = {"help", "interactive", "dry_run", "project_uid", "workspace_uid"}
    settings = {}
    for action in build_parser()._actions:
        if action.dest not in skip:
            value = getattr(args, action.dest)
            settings[action.dest] = str(value.expanduser().absolute()) if isinstance(value, Path) else value
    if args.fallback_gpu is not None:
        settings["gpu_fallback_uuid"] = args.gpu_fallback_uuid
    return settings


def launch_ctf_worker(args, project_uid, job_uid):
    """Return the independent process PID after its External job enters the running state."""
    import os
    import selectors
    import subprocess

    config = dict(settings=_worker_settings(args), supplied=sorted(args.supplied),
                  project_uid=project_uid, job_uid=job_uid)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as handoff:
        json.dump(config, handoff, allow_nan=False)
        handoff.seek(0)
        read_fd, write_fd = os.pipe()
        process = None
        with os.fdopen(read_fd, "rb") as reader:
            try:
                try:
                    process = subprocess.Popen(
                        [sys.executable, "-u", str(Path(__file__).resolve()), "--_ctf-worker",
                         str(handoff.fileno()), str(write_fd)],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        start_new_session=True, close_fds=True, pass_fds=(handoff.fileno(), write_fd),
                    )
                finally:
                    os.close(write_fd)
                # The worker writes one short message then closes its end. EOF before a message
                # also wakes the launcher if Python fails before it can initialize the worker.
                with selectors.DefaultSelector() as selector:
                    selector.register(reader, selectors.EVENT_READ)
                    if not selector.select(90):
                        raise RuntimeError(f"Timed out waiting for the worker for {project_uid}/{job_uid} to start")
                message = reader.readline(8192)
                if not message:
                    raise RuntimeError(f"Worker for {project_uid}/{job_uid} exited before acknowledging startup")
                reply = json.loads(message)
                if reply.get("error"):
                    raise RuntimeError(f"Worker for {project_uid}/{job_uid} could not start: {reply['error']}")
                if reply.get("running") != job_uid or reply.get("pid") != process.pid:
                    raise RuntimeError(f"Invalid worker acknowledgement for {project_uid}/{job_uid}")
            except BaseException:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
    return process.pid


@contextmanager
def _worker_output(job):
    """Deliver Python and native stdout/stderr to the External job, draining final partial lines."""
    import logging
    import os
    import threading

    errors = []
    read_fd, write_fd = os.pipe()

    def forward():
        with os.fdopen(read_fd, encoding="utf-8", errors="replace") as source:
            while line := source.readline(8192):
                line = line.rstrip("\r\n")
                if line.strip() and not errors:
                    try:
                        _cryosparc_request("forward worker output", job.log, line)
                    except Exception as exc:
                        # Keep draining the pipe even when the log sink fails so
                        # native writers can finish and release their resources.
                        errors.append(exc)

    thread = threading.Thread(target=forward, daemon=True, name="CTF-job-log")
    thread.start()
    try:
        with ExitStack() as restore:
            # A host can enable HTTPX request logging to stderr. Forwarding that
            # POST would generate another POST log indefinitely. Keep HTTP logs
            # from all other threads, including the actual fitting thread.
            loggers = [logging.getLogger(), *list(logging.Logger.manager.loggerDict.values())]
            handlers = {h for logger in loggers if isinstance(logger, logging.Logger) for h in logger.handlers}
            def other_threads(record):
                return record.thread != thread.ident
            for handler in handlers:
                if getattr(handler, "stream", None) in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
                    handler.addFilter(other_threads)
                    restore.callback(handler.removeFilter, other_threads)
            for descriptor, stream in ((1, sys.stdout), (2, sys.stderr)):
                stream.flush()
                original = os.dup(descriptor)
                restore.callback(os.close, original)
                restore.callback(os.dup2, original, descriptor)
                os.dup2(write_fd, descriptor)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
    finally:
        os.close(write_fd)
        thread.join()
    if errors:
        raise RuntimeError(f"Could not forward worker output to the External job: {errors[0]}") from errors[0]


def _run_ctf_worker(settings_fd, acknowledgement_fd):
    import io
    import os
    import signal
    import traceback
    from contextlib import redirect_stderr, redirect_stdout

    def terminate(signum, frame):
        raise RuntimeError(f"CTF worker interrupted by signal {signum}")

    with os.fdopen(acknowledgement_fd, "w", encoding="ascii") as ack:
        try:
            with os.fdopen(settings_fd, encoding="utf-8") as handoff:
                config = json.load(handoff)
            args = argparse.Namespace(**config["settings"], supplied=frozenset(config["supplied"]),
                                      interactive=False, dry_run=False)
            for name in ("instance_info", "project_dir", "report", "acquisition_csv"):
                value = getattr(args, name)
                if value is not None:
                    setattr(args, name, Path(value))
            project_uid, job_uid = config["project_uid"], config["job_uid"]
            if args.project != project_uid:
                raise ValueError("CTF worker project differs from the job handoff")
            validate_args(args)
            # Retain connection diagnostics until the External job is available.
            startup = io.StringIO()
            with redirect_stdout(startup), redirect_stderr(startup):
                cs = connect_cryosparc(args.instance_info)
                project = cs.find_project(project_uid)
                job = project.find_external_job(job_uid)
            if job.status not in ("building", "ready"):
                raise RuntimeError(f"External job {project_uid}/{job_uid} is already {job.status}")
            signal.signal(signal.SIGTERM, terminate)
            with _ctf_job_run(job):
                try:
                    with _worker_output(job):
                        if startup.getvalue().strip():
                            job.log(startup.getvalue().strip())
                        pid = os.getpid()
                        job.log(f"CTF worker started on {os.uname().nodename} (PID {pid}).")
                        ack.write(json.dumps(dict(running=job_uid, pid=pid)) + "\n")
                        ack.close()
                        with ctf_compute_settings(cs, args, job) as fit_args:
                            particles, derived = execute_ctf_job(fit_args, project, job)
                except (KeyboardInterrupt, SystemExit) as exc:
                    raise RuntimeError(f"CTF refinement interrupted in {project_uid}/{job_uid}") from exc
            # CryoSPARC finalizes passthrough when the External job completes.
            try:
                with _worker_output(job):
                    saved = _retry_ctf_read("reload finalized particles",
                                            lambda: project.find_job(job_uid).load_output("particles"))
                    verify_publish(particles, saved, derived)
            except (Exception, KeyboardInterrupt, SystemExit):
                failure = f"Final particle verification failed for {project_uid}/{job_uid}:particles.\n{traceback.format_exc()}"
                try:
                    job.log(failure)
                finally:
                    _finish_ctf_job(job, expected="completed", error=failure)
                return 1
            job.log(f"Verified {project_uid}/{args.workspace}/{job_uid}:particles and wrote {REPORT_NAME}.")
        except Exception as exc:
            if not ack.closed:
                try:
                    ack.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"[:500]}, ensure_ascii=True) + "\n")
                    ack.flush()
                except BrokenPipeError:
                    pass
            return 1
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv and argv[0] == "--_ctf-worker":
            if len(argv) != 3:
                raise ValueError("Incomplete detached CTF worker handoff")
            return _run_ctf_worker(int(argv[1]), int(argv[2]))
        args = parse_args(argv)
        run(args)
    except (EOFError, KeyboardInterrupt):
        print("CTF refinement interrupted.", file=sys.stderr)
        return 130
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"CTF refinement failed: {exc}", file=sys.stderr)
        return 1
    return 0


# Symmetry-expanded particles


PARENT_FIELD = "sym_expand/src_uid"
OPERATOR_FIELD = "sym_expand/idx"
MICROGRAPH_FIELD = "location/micrograph_uid"
SPLIT_FIELD = "alignments3D/split"
SUBPARTICLE_FIELDS = (PARENT_FIELD, OPERATOR_FIELD)
_EXPLICIT_FAMILY_LIMIT = 16


def _ordered_families(columns):
    import numpy as np

    required = (PARENT_FIELD, OPERATOR_FIELD, SPLIT_FIELD)
    try:
        parent, operator, split = (np.asarray(columns[field]) for field in required)
    except KeyError as exc:
        raise ValueError(f"Symmetry-expanded particle grouping requires {exc.args[0]}") from exc
    for field, value in zip(required, (parent, operator, split)):
        if value.shape != parent.shape or value.ndim != 1 or value.dtype.kind not in "iu":
            raise ValueError(f"{field} must contain a scalar integer per particle")
    if np.any(parent < 0) or not np.isin(split, (0, 1)).all():
        raise ValueError("Expansion parents must be nonnegative and half-set labels must be 0 or 1")
    # Signed helical repeat indices are valid labels. Operator order only
    # supports membership validation, and never sets a correction precision.
    order = np.lexsort((operator, split, parent))
    order = order[parent[order] != 0]
    if not order.size:
        return order, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    left, right = order[:-1], order[1:]
    same_parent = parent[left] == parent[right]
    if MICROGRAPH_FIELD in (columns.fields() if hasattr(columns, "fields") else columns):
        micrograph = np.asarray(columns[MICROGRAPH_FIELD])
        if micrograph.shape != parent.shape or micrograph.dtype.kind not in "iu" or np.any(micrograph < 0):
            raise ValueError(f"{MICROGRAPH_FIELD} must contain a scalar nonnegative integer per particle")
        if np.any(same_parent & (micrograph[left] != micrograph[right])):
            raise ValueError("Copies from one symmetry-expansion parent have different micrograph UIDs")
    siblings = same_parent & (split[left] == split[right])
    if np.any(siblings & (operator[left] == operator[right])):
        raise ValueError("Copies from one symmetry-expansion parent have duplicate operator indices within a half set")
    starts = np.r_[0, np.flatnonzero(~siblings) + 1]
    return order, starts, np.diff(np.r_[starts, order.size])


def _sibling_rows(columns):
    import numpy as np

    order, starts, _ = _ordered_families(columns)
    return np.split(order, starts[1:]) if order.size else []


def sibling_micrographs(columns):
    """Micrograph UIDs containing at least one valid within-half sibling pair."""
    import numpy as np

    order, starts, sizes = _ordered_families(columns)
    micrograph = np.asarray(columns[MICROGRAPH_FIELD])
    return np.unique(micrograph[order[starts[sizes >= 2]]]).astype(np.uint64, copy=False)


def sibling_family_rows(columns):
    """Particle row indices for each eligible family, ordered by operator within the half-set."""
    order, starts, sizes = _ordered_families(columns)
    return [order[start:start+size] for start, size in zip(starts, sizes) if size >= 2]


@dataclass(frozen=True)
class SiblingGroups:
    """Normalized complete graphs stored as contiguous lists of participating rows."""
    rows: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    family: np.ndarray
    row_count: int

    def centered(self, correction):
        import numpy as np

        values = correction[self.rows]
        means = np.add.reduceat(values, self.starts) / self.sizes
        return values - means[self.family]


def sibling_counts(graph):
    """Number of implied distinct pairs and number of linked particles."""
    import numpy as np

    if graph is None:
        return 0, 0
    if isinstance(graph, SiblingGroups):
        sizes = graph.sizes.astype(np.int64, copy=False)
        return int(np.sum(sizes * (sizes - 1) // 2)), len(graph.rows)
    return len(graph[0]), len(np.union1d(graph[0], graph[1]))


def subparticle_edges(columns):
    """Build within-half all-pairs restraints with total weight one per linked row.

    Small families use ordinary weighted edges. Larger families are encoded by
    membership alone, with the same normalized complete-graph precision.
    """
    import numpy as np

    order, starts, sizes = _ordered_families(columns)
    linked = sizes > 1
    if not linked.any():
        empty = np.empty(0, dtype=np.intp)
        return empty, empty.copy(), np.empty(0)
    if sizes.max() > _EXPLICIT_FAMILY_LIMIT:
        rows = order[np.repeat(linked, sizes)]
        sizes = sizes[linked]
        starts = np.r_[0, np.cumsum(sizes[:-1])]
        family = np.repeat(np.arange(len(sizes)), sizes)
        return SiblingGroups(rows, starts, sizes, family, len(columns[PARENT_FIELD]))
    edge_left, edge_right, weight = [], [], []
    for size in np.unique(sizes[linked]):
        left, right = np.triu_indices(size, k=1)
        offsets = starts[sizes == size, None]
        edge_left.append(order[offsets + left].ravel())
        edge_right.append(order[offsets + right].ravel())
        weight.append(np.full(offsets.size * left.size, 1.0 / (size - 1)))
    left, right = np.concatenate(edge_left), np.concatenate(edge_right)
    return np.minimum(left, right), np.maximum(left, right), np.concatenate(weight)


def spatial_baseline(columns, defocus, *, groups=None):
    """Use parent-level heights in spatial priors alongside the sibling restraint."""
    import numpy as np

    baseline = np.array(defocus, copy=True)
    if groups is None:
        groups = _sibling_rows(columns)
    for siblings in groups:
        if len(siblings) > 1:
            baseline[siblings, 0] = np.mean(baseline[siblings, 0])
    return baseline


def spatial_graph_for_siblings(columns, defocus, build_graph, mode, radius):
    """Build a spatial graph on distinct parents, then distribute its edge weights.

    A parent edge is shared across its two sets of siblings with uniform
    incident weight at each endpoint. This agrees with a parent-mean penalty
    when siblings have equal corrections, while avoiding a dense bipartite
    graph for large expansions. Unequal sibling corrections are also mildly
    penalized by the distributed edges.
    """
    import numpy as np

    filament = columns.get("filament/filament_uid") if mode in {"auto", "filament"} else None
    groups = []
    assigned = np.zeros(len(defocus), dtype=bool)
    for siblings in _sibling_rows(columns):
        if len(siblings) < 2:
            continue
        parts = (siblings,) if filament is None else (siblings[filament[siblings] == field]
                                                      for field in np.unique(filament[siblings]))
        for part in parts:
            if len(part) > 1:
                groups.append(part)
                assigned[part] = True
    if not groups:
        return build_graph(columns, defocus, mode, radius)
    groups.extend(np.array([row], dtype=np.intp) for row in np.flatnonzero(~assigned))
    groups.sort(key=lambda group: group.min())
    representative = np.array([group[0] for group in groups])
    collapsed = {name: values[representative] for name, values in columns.items()}
    collapsed_baseline = spatial_baseline(columns, defocus, groups=groups)[representative]
    xy_fields = ("location/center_x_frac", "location/center_y_frac")
    if all(field in columns for field in xy_fields):
        xy = np.column_stack([columns[field] for field in xy_fields])
        valid_xy = (np.isfinite(xy) & (xy >= 0) & (xy <= 1)).all(axis=1)
        centers = np.full((len(groups), 2), np.nan)
        for index, group in enumerate(groups):
            valid = group[valid_xy[group]]
            if len(valid):
                centers[index] = xy[valid].mean(axis=0)
        collapsed.update(dict(zip(xy_fields, centers.T)))
    track_field = "filament/position_A"
    if track_field in columns:
        track = columns[track_field]
        collapsed[track_field] = np.array([
            track[group][np.isfinite(track[group])].mean() if np.isfinite(track[group]).any() else np.nan
            for group in groups
        ], dtype=float)

    edges, parent_target = build_graph(collapsed, collapsed_baseline, mode, radius)
    target = np.empty(len(defocus), dtype=float)
    for group, value in zip(groups, parent_target):
        target[group] = value
    if edges is None:
        return None, target

    left_rows, right_rows, weights = [], [], []
    for parent_left, parent_right, weight in zip(*edges):
        left, right = groups[parent_left], groups[parent_right]
        # Intersect each side's equal-width partitions on an integer grid.
        # At most len(left) + len(right) - 1 intersections have positive weight.
        span = len(left) * len(right)
        boundaries = np.union1d(np.arange(0, span + 1, len(right)), np.arange(0, span + 1, len(left)))
        left_rows.append(left[boundaries[:-1] // len(right)])
        right_rows.append(right[boundaries[:-1] // len(left)])
        weights.append(weight * np.diff(boundaries) / span)
    return tuple(np.concatenate(values) for values in (left_rows, right_rows, weights)), target


# Filament geometry


def _projected_coordinates(columns, count):
    import numpy as np

    if any(field not in columns for field in XY_FIELDS):
        return None
    x, y, shape, pixel = (np.asarray(columns[field], dtype=float) for field in XY_FIELDS)
    if x.shape != (count,) or y.shape != (count,) or shape.shape != (count, 2) or pixel.shape != (count,):
        raise ValueError("Filament XY fallback requires one center, shape and pixel size per particle")
    fraction = np.column_stack((x, y))
    valid = ((fraction >= 0) & (fraction <= 1)).all(axis=1)
    valid &= (np.isfinite(shape) & (shape > 0)).all(axis=1) & np.isfinite(pixel) & (pixel > 0)
    xy = fraction * shape[:, ::-1] * pixel[:, None]
    xy[~valid] = np.nan
    return xy


def _straight_track(xy):
    import numpy as np

    if not np.isfinite(xy).all():
        return None
    points, inverse = np.unique(xy, axis=0, return_inverse=True)
    if len(points) < 3:
        return None
    points -= points.mean(axis=0)
    _, _, axes = np.linalg.svd(points, full_matrices=False)
    along, across = (points @ axes.T).T
    order = np.argsort(along)
    gaps = np.diff(along[order])
    if np.any(gaps <= 0):
        return None
    # Accept only nearly collinear picks with no local turn away from the fitted line.
    # This allows small picking jitter without deriving a track through a projected fold.
    if np.max(np.abs(across)) > min(2.0, 0.1 * np.median(gaps)):
        return None
    if np.any(np.abs(np.diff(across[order])) > 0.25 * gaps):
        return None
    return along[inverse.ravel()]


def _track_stencils(particles, track, max_gap_A, bend_A):
    import numpy as np

    order = np.argsort(track, kind="stable")
    particles = particles[order]
    positions, starts, counts = np.unique(track[order], return_index=True, return_counts=True)
    gaps = np.diff(positions)
    left = np.flatnonzero((gaps[:-1] <= max_gap_A) & (gaps[1:] <= max_gap_A))
    if not len(left):
        return None
    a, b = gaps[left], gaps[left + 1]
    scale = (max_gap_A / bend_A) * np.sqrt(max_gap_A / (a + b)) / 4
    coefficients = scale[:, None] * np.column_stack((1.0 / a, -1.0 / a - 1.0 / b, 1.0 / b))
    sites = (left[:, None] + np.arange(3)).ravel()
    sizes = counts[sites]
    offsets = np.cumsum(sizes) - sizes
    # Lift each site coefficient to the arithmetic mean of all particles at that site.
    # Every particle belongs to at most three stencils, even with large symmetry expansions.
    indices = particles[np.repeat(starts[sites] - offsets, sizes) + np.arange(sizes.sum())]
    values = np.repeat(coefficients.ravel() / sizes, sizes)
    return indices, values, sizes.reshape(-1, 3).sum(axis=1)


def _track_coordinates(columns):
    import numpy as np

    required = MICROGRAPH_FIELD, SPLIT_FIELD, FILAMENT_FIELD
    try:
        micrograph, split, filament = (np.asarray(columns[field]) for field in required)
    except KeyError as exc:
        raise ValueError(f"Filament curvature requires {exc.args[0]}") from exc
    count = filament.size
    for field, value in zip(required, (micrograph, split, filament)):
        if value.shape != (count,) or value.dtype.kind not in "iu" or np.any(value < 0):
            raise ValueError(f"{field} must contain a scalar nonnegative integer per particle")
    if not np.isin(split, (0, 1)).all():
        raise ValueError(f"{SPLIT_FIELD} must contain valid CryoSPARC half-set labels (0 or 1)")
    track = None
    if TRACK_FIELD in columns:
        track = np.asarray(columns[TRACK_FIELD], dtype=float)
        if track.shape != (count,):
            raise ValueError(f"{TRACK_FIELD} must contain one scalar position per particle")

    order = np.lexsort((split, filament, micrograph))
    order = order[(filament[order] != 0) & (micrograph[order] != 0)]
    same = ((micrograph[order[1:]] == micrograph[order[:-1]])
            & (filament[order[1:]] == filament[order[:-1]]) & (split[order[1:]] == split[order[:-1]]))
    xy = None
    xy_ready = False
    for rows in np.split(order, np.flatnonzero(~same) + 1):
        if len(rows) < 3:
            continue
        positions = track[rows] if track is not None else None
        source = "CryoSPARC trace"
        if positions is not None:
            finite = np.isfinite(positions)
            known = positions[finite]
            # All-zero distance columns can occur as placeholders on imported tracks.
            if np.any(known != 0):
                rows, positions = rows[finite], known
            else:
                positions = None
        if positions is None:
            if not xy_ready:
                xy = _projected_coordinates(columns, count)
                xy_ready = True
            positions = _straight_track(xy[rows]) if xy is not None else None
            if positions is None:
                continue
            source = "Straight XY projection"
        yield rows, positions, source


def filament_curvature(columns, max_gap_A, bend_A):
    """Return a CSR matrix of normalized curvature residuals on final mean defocus.

    Group by micrograph, half-set, and nonzero filament UID. Sort the native
    projected trace distance in Å from CryoSPARC. Allow XY order for near-straight
    tracks without informative trace metadata. Each consecutive triplet has one
    residual when both neighbor gaps are at most ``max_gap_A``. For equally spaced
    sites spanning ``max_gap_A``, a middle height displaced by ``bend_A`` from the
    endpoint line gives a residual of magnitude one. A site with multiple
    particles enters a stencil by its mean height.
    """
    import numpy as np

    from scipy.sparse import csr_matrix

    if not np.isfinite(max_gap_A) or max_gap_A <= 0 or not np.isfinite(bend_A) or bend_A <= 0:
        raise ValueError("Filament curvature distance and bend scales must be positive and finite")
    count = np.asarray(columns.get(FILAMENT_FIELD, ())).size
    blocks = []
    for rows, positions, _ in _track_coordinates(columns):
        stencil = _track_stencils(rows, positions, max_gap_A, bend_A)
        if stencil is not None:
            blocks.append(stencil)
    if not blocks:
        return csr_matrix((0, count))
    indices, values, lengths = (np.concatenate(items) for items in zip(*blocks))
    indptr = np.r_[0, np.cumsum(lengths)]
    return csr_matrix((values, indices, indptr), shape=(len(lengths), count))


def supported_filament_runs(columns, operator):
    """Yield the particle rows and coordinates for connected components of the stencil graph."""
    import numpy as np

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    stencils, count = operator.shape
    if not stencils:
        return
    # A row node connects its participants without forming a dense clique among repeats.
    graph = csr_matrix((np.ones(operator.nnz, dtype=bool), operator.indices,
                        np.r_[np.zeros(count, dtype=operator.indptr.dtype), operator.indptr]),
                       shape=(count + stencils, count + stencils))
    _, labels = connected_components(graph, directed=False)
    active = np.bincount(operator.indices, minlength=count) > 0
    for rows, positions, source in _track_coordinates(columns):
        keep = active[rows]
        rows, positions = rows[keep], positions[keep]
        if not rows.size:
            continue
        order = np.lexsort((positions, labels[rows]))
        rows, positions = rows[order], positions[order]
        breaks = np.flatnonzero(np.diff(labels[rows])) + 1
        for group_rows, group_positions in zip(np.split(rows, breaks), np.split(positions, breaks)):
            yield group_rows, group_positions, source


@dataclass(frozen=True)
class FilamentStart:
    correction_A: np.ndarray  # Zero away from suspect sites, shared by coincident copies.
    run_label: np.ndarray     # -1 outside runs containing a suspect site.
    site_label: np.ndarray    # Distinct positions, so repeats cannot supply extra anchors.
    neighbors: np.ndarray     # Position IDs for each suspect site, padded with -1.


def _filament_neighbors(count, index):
    import numpy as np

    width = min(6, count - 1)
    left = np.clip(index - width // 2, 0, count - width - 1)
    neighbors = left[:, None] + np.arange(width)
    neighbors += neighbors >= index[:, None]
    return neighbors


def _filament_outliers(position, height, half_width):
    """Predict each height independently of all copies at that position."""
    import numpy as np

    # Use up to three sites on each side, shifting the window at trace ends.
    # Siegel's repeated median tolerates a second bad site in the neighborhood.
    # Work in blocks so even a long filament needs no all-pairs distance matrix.
    count = len(position)
    width = min(6, count - 1)
    result = np.zeros(count)
    if width < 4:
        return result
    other = np.arange(width - 1)[None, :]
    other = other + (other >= np.arange(width)[:, None])
    for first in range(0, count, 4096):
        index = np.arange(first, min(count, first + 4096))
        neighbors = _filament_neighbors(count, index)
        x = position[neighbors] - position[index, None]
        y = height[neighbors]
        slopes = (y[:, other] - y[:, :, None]) / (x[:, other] - x[:, :, None])
        slope = np.median(np.median(slopes, axis=2), axis=1)
        intercepts = y - slope[:, None] * x
        predicted = np.median(intercepts, axis=1)
        scatter = 1.4826 * np.median(np.abs(intercepts - predicted[:, None]), axis=1)
        # Be conservative about noisy neighborhoods and extrapolation. Never
        # extrapolate more than half the span of the supporting observations.
        span = x[:, -1] - x[:, 0]
        beyond = np.maximum(0., np.maximum(x[:, 0], -x[:, -1]))
        threshold = np.maximum(min(200., max(100., half_width / 2)), 5. * scatter * (1. + beyond / span))
        change = predicted - height[index]
        suspect = (np.abs(change) > threshold) & (beyond <= .5 * span) & np.isfinite(change)
        result[index[suspect]] = change[suspect]
    return result


def filament_initialization(columns, curvature, input_height, defocus_range_A):
    """Propose leave-one-position-out starts on the exact runs used by the bending prior."""
    import numpy as np

    height = np.asarray(input_height, dtype=float)
    if height.shape != (curvature.shape[1],) or not np.isfinite(height).all():
        raise ValueError("Filament initialization requires one finite input height per particle")
    correction = np.zeros_like(height)
    run_label = np.full(len(height), -1, dtype=np.intp)
    site_label = np.full_like(run_label, -1)
    neighbor_blocks = []
    runs = sites = 0
    for rows, positions, _ in supported_filament_runs(columns, curvature):
        if len(rows) < 5:
            continue
        position, starts, copies = np.unique(positions, return_index=True, return_counts=True)
        if len(position) < 5:
            continue
        mean_height = np.add.reduceat(height[rows], starts) / copies
        change = _filament_outliers(position, mean_height, defocus_range_A)
        if not np.any(change):
            continue
        correction[rows] = np.repeat(change, copies)
        run_label[rows] = runs
        site_label[rows] = sites + np.repeat(np.arange(len(position)), copies)
        local = _filament_neighbors(len(position), np.flatnonzero(change))
        neighbors = np.full((len(local), 6), -1, dtype=np.intp)
        neighbors[:, :local.shape[1]] = sites + local
        neighbor_blocks.append(neighbors)
        sites += len(position)
        runs += 1
    return FilamentStart(correction, run_label, site_label, np.concatenate(neighbor_blocks)) if runs else None


# Fourier outlier detection


_MAX_SECTORS = 24
_MIN_SHELL_SIZE = 32


class FourierSpikeRejector:
    """Cache a deterministic sample and angular grouping for one Fourier grid.

    Each particle and radial shell is handled independently. In particular,
    observations from a held-out shell cannot change another shell's mask.
    Coordinates are nominal observed-image frequencies, before optical warping.
    """

    def __init__(self, shell_index, q, *, max_samples_per_shell=128):
        import numpy as np

        shell_index = np.asarray(shell_index)
        q = np.asarray(q, dtype=float)
        if shell_index.ndim != 1 or not shell_index.size or shell_index.dtype.kind not in "iu" or np.any(shell_index < 0):
            raise ValueError("Spike detection requires one nonnegative integer shell index per coefficient")
        if q.shape != (len(shell_index), 2) or not np.isfinite(q).all():
            raise ValueError("Spike detection requires one finite XY frequency per coefficient")
        if not isinstance(max_samples_per_shell, (int, np.integer)) or max_samples_per_shell < 8:
            raise ValueError("At least eight samples per shell are required for spike detection")

        _, shell, counts = np.unique(shell_index, return_inverse=True, return_counts=True)
        angle = np.mod(np.arctan2(q[:, 1], q[:, 0]) / np.pi, 1.)
        order = np.lexsort((q[:, 0], q[:, 1], angle, shell))
        offsets = np.r_[0, np.cumsum(counts)]
        samples = np.zeros((len(counts), min(max_samples_per_shell, int(counts.max()))), dtype=np.int64)
        valid = np.zeros_like(samples, dtype=bool)
        for index, count in enumerate(counts):
            if count >= _MIN_SHELL_SIZE:
                size = min(count, max_samples_per_shell)
                sample = ((np.arange(size) + .5) * (count / size)).astype(np.intp)
                samples[index, :size] = order[offsets[index] + sample]
                valid[index, :size] = True

        sectors_per_shell = np.clip(counts // 16, 4, _MAX_SECTORS)
        scaled_angle = angle * sectors_per_shell[shell]
        groups = tuple(shell * _MAX_SECTORS + (np.floor(scaled_angle + shift).astype(np.int64) % sectors_per_shell[shell])
                       for shift in (0., .5))
        sector_count = len(counts) * _MAX_SECTORS
        sizes = tuple(np.bincount(group, minlength=sector_count) for group in groups)
        # Permit a few isolated bright coefficients while protecting widespread
        # ring or angular signals. The shifted grouping covers sector boundaries.
        sparse_cap = np.maximum(3, np.floor(.06 * counts)).astype(np.int32)
        broad_sector_cap = np.maximum(4, np.ceil(.25 * np.stack(sizes))).astype(np.int32)
        ring_coverage = np.maximum(3, np.ceil(.5 * sectors_per_shell)).astype(np.int32)

        self.coefficients = len(shell)
        self.shells = len(counts)
        self.sectors = sector_count
        self._plan = (shell, samples, valid, *groups, sparse_cap, broad_sector_cap, ring_coverage)
        self._devices = {}

    def keep(self, raw_power, *, power_ratio=25.):
        """Return a boolean keep mask over unweighted observed powers (B, K).

        Only powers above ``power_ratio`` times the sampled shell median can
        be removed. The mask protects high candidate density over a shell or
        extended elevation of power in either angular sector partition.
        """
        import torch

        if raw_power.ndim != 2 or raw_power.shape[1] != self.coefficients or not raw_power.is_floating_point():
            raise ValueError("Spike detection expects a real floating array of particle Fourier power (B, K)")
        if not math.isfinite(power_ratio) or power_ratio <= 1:
            raise ValueError("The Fourier spike power ratio must be finite and greater than one")
        device = raw_power.device
        if device not in self._devices:
            self._devices[device] = tuple(torch.as_tensor(array, device=device) for array in self._plan)
        shell, samples, valid, sector, shifted, sparse_cap, broad_cap, ring_coverage = self._devices[device]
        count = len(raw_power)
        sampled = raw_power.index_select(1, samples.ravel()).view(count, *samples.shape)
        sampled.masked_fill_(~valid, torch.nan)
        background = torch.nanmedian(sampled, dim=2).values.index_select(1, shell)
        informative = (background > 0) & torch.isfinite(background)
        candidate = (raw_power > power_ratio * background) & informative
        medium_ratio = min(power_ratio, max(2.5, .35 * power_ratio))
        elevated = ((raw_power > medium_ratio * background) & informative).to(torch.int32)

        def sector_tallies(values, group):
            totals = torch.zeros((count, self.sectors), dtype=torch.int32, device=device)
            return totals.scatter_add_(1, group.expand(count, -1), values)

        hits = sector_tallies(candidate.to(torch.int32), sector).view(count, self.shells, _MAX_SECTORS)
        crowded_shell = (hits.sum(dim=2) > sparse_cap) | ((hits > 0).sum(dim=2) >= ring_coverage)
        broad = sector_tallies(elevated, sector) >= broad_cap[0]
        broad_shifted = sector_tallies(elevated, shifted) >= broad_cap[1]
        discard = candidate & ~crowded_shell.index_select(1, shell)
        discard &= ~broad.index_select(1, sector)
        discard &= ~broad_shifted.index_select(1, shifted)
        return ~discard


# Half-map projection and image statistics


@dataclass(frozen=True)
class FitData:
    """Weighted Fourier observations for the baseline phase plus trial increments."""

    phase: Tensor
    basis: Tensor
    cross: Tensor
    power: Tensor
    image_power: Tensor
    validation: Tensor
    shell_index: Tensor | None = None
    rejected_fourier_count: Tensor | None = None
    supported_fourier_count: Tensor | None = None
    radial_noise: Tensor | None = None
    assessment: Tensor | None = None


@dataclass(frozen=True)
class OpticalPrediction:
    """Complex image model and unchanged detector samples for optical calibration."""

    prediction: Tensor
    observed: Tensor
    weights: Tensor
    validation: Tensor


def _floored_shell_noise(noise, train_shells):
    import torch

    training = noise[..., train_shells]
    positive = torch.where(training > 0, training, torch.nan)
    floor = torch.nan_to_num(positive.nanmedian(dim=-1, keepdim=True).values * 1e-3, nan=1.)
    return torch.maximum(noise, floor.clamp_min(torch.finfo(noise.dtype).tiny))


def _ewald_statistics(positive, negative, observed, phase, basis, weights, validation, shell, *,
                      rejected_fourier_count=None, supported_fourier_count=None, radial_noise=None):
    """Represent both real components of the complex P/Q prediction in the scalar CTF fitter."""
    import torch

    # M = -cos(phi) (P+Q)/2 - i sin(phi) (P-Q)/2. For each real/imag
    # channel this equals -amplitude*cos(phi + offset). Both channels share
    # one gain and CTF fit, and remain on the same side of every shell split.
    average = (positive + negative) * 0.5
    quadrature = (positive - negative) * (-0.5j)
    cosine = torch.cat((average.real, average.imag), dim=1)
    sine = torch.cat((quadrature.real, quadrature.imag), dim=1)
    amplitude = torch.hypot(cosine, sine)
    observation = torch.cat((observed.real, observed.imag), dim=1)
    w = weights.repeat(2) if weights.ndim == 1 else weights.repeat(1, 2)
    return FitData(phase=phase.repeat(1, 2) + torch.atan2(sine, cosine), basis=basis.repeat(1, 1, 2),
                   cross=w * observation * amplitude, power=w * amplitude.square(),
                   image_power=w * observation.square(), validation=validation.repeat(2), shell_index=shell.repeat(2),
                   rejected_fourier_count=rejected_fourier_count, supported_fourier_count=supported_fourier_count,
                   radial_noise=radial_noise)


def _validate_resolution_bands(bands):
    try:
        result = tuple((float(low), float(high)) for low, high in bands)
    except (TypeError, ValueError) as exc:
        raise ValueError("Excluded Fourier bands must be pairs (lower Å, upper Å)") from exc
    if any(not math.isfinite(low) or not math.isfinite(high) or not 0 < low < high for low, high in result):
        raise ValueError("Excluded Fourier bands must satisfy 0 < lower Å < upper Å with finite bounds")
    return result


class FourierModel:
    """Project two CryoSPARC half-maps on the particle-image Fourier grid."""

    supports_half_image_transfer = True
    fourier_outlier_power = None
    exclude_bands_A = ()
    keep_noise_calibration = False

    def __init__(
        self,
        half_paths,
        map_pixel_size_A,
        *,
        mask_path=None,
        min_resolution_A=20.0,
        max_resolution_A=None,
        device="cuda",
        ewald_sign=0,
        fourier_outlier_power=None,
        exclude_bands_A=(),
        keep_noise_calibration=False,
    ):
        import torch

        half_paths = tuple(half_paths)
        if len(half_paths) != 2:
            raise ValueError("CTF refinement requires two reference half-maps.")
        self.device = torch.device(device)
        if ewald_sign not in (-1, 0, 1):
            raise ValueError("Ewald curvature sign must be -1, 0 or +1.")
        self.ewald_sign = ewald_sign
        self.fourier_outlier_power = None if fourier_outlier_power is None else float(fourier_outlier_power)
        if self.fourier_outlier_power is not None and (
            not math.isfinite(self.fourier_outlier_power) or self.fourier_outlier_power <= 1
        ):
            raise ValueError("The Fourier spike power ratio must be finite and greater than one")
        self.exclude_bands_A = _validate_resolution_bands(exclude_bands_A)
        self._fourier_rejection = {}
        self.keep_noise_calibration = keep_noise_calibration
        self.map_pixel_size_A = float(map_pixel_size_A)
        self.min_resolution_A = float(min_resolution_A)
        if not math.isfinite(self.map_pixel_size_A) or self.map_pixel_size_A <= 0:
            raise ValueError("Reference map pixel size must be finite and positive.")
        if not math.isfinite(self.min_resolution_A) or self.min_resolution_A <= 0:
            raise ValueError("Minimum fit resolution must be finite and positive.")

        mask = self._read_map(mask_path) if mask_path is not None else None
        self._spectra = []
        self._map_shape = None
        with torch.no_grad():
            for path in half_paths:
                volume = self._read_map(path)
                shape = tuple(volume.shape)
                if self._map_shape is not None and self._map_shape != shape:
                    raise ValueError("Reference half-maps have different dimensions.")
                self._map_shape = shape
                if mask is not None:
                    if mask.shape != volume.shape:
                        raise ValueError("Reference mask and half-map have different dimensions.")
                    volume.mul_(mask)
                centered = torch.fft.ifftshift(volume)
                del volume
                spectrum = torch.fft.rfftn(centered)
                del centered
                self._spectra.append(torch.fft.fftshift(spectrum, dim=(0, 1)))
                del spectrum
            del mask
            self._fsc_freq, self._fsc = self._half_map_fsc()

        if max_resolution_A is None:
            self.max_resolution_A = self._fsc_resolution()
        else:
            self.max_resolution_A = float(max_resolution_A)
        if not math.isfinite(self.max_resolution_A) or not 0 < self.max_resolution_A < self.min_resolution_A:
            raise ValueError("Fit resolutions must satisfy 0 < maximum resolution in Å < minimum resolution in Å.")
        self._grids = {}

    def _read_map(self, path):
        import numpy as np

        import mrcfile
        import torch

        with mrcfile.mmap(path, mode="r", permissive=True) as mrc:
            if mrc.data is None or mrc.data.ndim != 3 or min(mrc.data.shape) < 6:
                raise ValueError(f"Expected a three-dimensional reference MRC at {path}.")
            validate_real_mrc(mrc, path)
            for axis in ("x", "y", "z"):
                header_pixel_size = float(getattr(mrc.voxel_size, axis))
                if header_pixel_size > 0 and not math.isclose(
                    header_pixel_size, self.map_pixel_size_A, rel_tol=0.002
                ):
                    raise ValueError(f"MRC pixel size at {path} differs from the reference metadata.")
            result = torch.from_numpy(np.array(mrc.data, dtype=np.float32, copy=True)).to(self.device)
        if not torch.isfinite(result).all() or not result.any():
            raise ValueError(f"Empty or non-finite reference MRC at {path}.")
        return result

    def _half_map_fsc(self):
        import numpy as np

        import torch

        nz, ny, nx = self._map_shape
        smallest_dimension = min(self._map_shape)
        shell_count = smallest_dimension // 2
        nyquist_bin = shell_count - 1
        fx = torch.fft.rfftfreq(nx, device=self.device) * smallest_dimension
        fy = torch.fft.fftshift(torch.fft.fftfreq(ny, device=self.device)) * smallest_dimension
        fz = torch.fft.fftshift(torch.fft.fftfreq(nz, device=self.device)) * smallest_dimension
        xy2 = fy[:, None].square() + fx[None, :].square()
        multiplicity = torch.full_like(fx, 2.0)
        multiplicity[0] = 1.0
        totals = torch.zeros((3, shell_count), device=self.device)
        half_a, half_b = self._spectra
        for start in range(0, nz, 8):
            chunk = slice(start, start + 8)
            shell = (fz[chunk, None, None].square() + xy2[None, :, :]).sqrt().round().long()
            inside = shell <= nyquist_bin
            shell = shell[inside]
            weights = multiplicity.expand(inside.shape)[inside]
            a = half_a[chunk][inside]
            b = half_b[chunk][inside]
            totals[0].index_add_(0, shell, weights * (a.real * b.real + a.imag * b.imag))
            totals[1].index_add_(0, shell, weights * (a.real.square() + a.imag.square()))
            totals[2].index_add_(0, shell, weights * (b.real.square() + b.imag.square()))
        numerator, power_a, power_b = totals.cpu().numpy().astype(np.float64)
        denom = np.sqrt(power_a * power_b)
        fsc = np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom > 0)
        return np.arange(shell_count) / (smallest_dimension * self.map_pixel_size_A), np.clip(fsc, -1, 1)

    def _fsc_resolution(self):
        import numpy as np

        threshold = 0.5
        start = max(1, int(np.searchsorted(self._fsc_freq, 1.0 / self.min_resolution_A)))
        if start >= len(self._fsc) - 1 or self._fsc[start] < threshold:
            raise ValueError("Half-map FSC does not support the default fitting band. Check the reference or set a maximum fit resolution.")
        crossings = np.flatnonzero(self._fsc[start:] < threshold)
        if not len(crossings):
            return 1.0 / self._fsc_freq[-1]
        index = start + int(crossings[0])
        high_value, low_value = self._fsc[index - 1:index + 1]
        high_freq, low_freq = self._fsc_freq[index - 1:index + 1]
        crossing = high_freq + (low_freq - high_freq) * (high_value - threshold) / (high_value - low_value)
        return 1.0 / crossing

    def _grid(self, shape, pixel_size_A):
        import numpy as np

        import torch

        key = (tuple(shape), pixel_size_A)
        if key not in self._grids:
            height, width = shape
            ky, kx = np.meshgrid(
                np.fft.fftfreq(height, pixel_size_A), np.fft.rfftfreq(width, pixel_size_A), indexing="ij"
            )
            radius = np.hypot(kx, ky)
            fsc = np.interp(radius, self._fsc_freq, self._fsc, right=0)
            supported = (
                (radius >= 1.0 / self.min_resolution_A)
                & (radius <= 1.0 / self.max_resolution_A)
                & (radius < 0.5 / pixel_size_A)
                & (fsc > 0)
            )
            rejection_enabled = bool(self.exclude_bands_A) or self.fourier_outlier_power is not None
            original_support = int(np.count_nonzero(supported)) if rejection_enabled else 0
            for low, high in self.exclude_bands_A:
                supported &= (radius < 1.0 / high) | (radius > 1.0 / low)
            selected = np.flatnonzero(supported)
            q = np.column_stack((kx[supported], ky[supported]))
            shell_width = 1.0 / (min(height, width) * pixel_size_A)
            shell = np.rint(radius[supported] / shell_width).astype(np.int64)
            shell_values, shell_index = np.unique(shell, return_inverse=True)
            if len(shell_values) < 2:
                if self.exclude_bands_A:
                    raise ValueError("The fitting band with Fourier exclusions must retain at least two supported shells.")
                raise ValueError("The fitting band must cover at least two supported Fourier shells.")
            holdout = shell_values % 5 == 0
            if not holdout.any():
                holdout[len(holdout) // 2] = True
            if holdout.all():
                holdout[0] = False
            multiplicity = np.where(q[:, 0] == 0, 1.0, 2.0)
            row, col = np.divmod(selected, width // 2 + 1)
            # For even boxes, shifting the real image to the FFT origin only
            # changes the sign of alternate Fourier coefficients.
            center_sign = (1 - 2 * ((row + col) % 2)).astype(np.int8)
            arrays = (
                selected,
                q.astype(np.float32),
                shell_index,
                np.bincount(shell_index).astype(np.float32),
                (fsc[supported] * multiplicity).astype(np.float32),
                holdout[shell_index],
                ~holdout,
                center_sign,
            )
            if rejection_enabled:
                detector = None
                if self.fourier_outlier_power is not None:

                    detector = FourierSpikeRejector(shell_index, q)
                self._fourier_rejection[key] = (original_support, original_support - len(selected), detector)
            self._grids[key] = tuple(torch.as_tensor(array, device=self.device) for array in arrays)
        return self._grids[key]

    def _optics(self, columns, count):
        """Pack small metadata arrays in one transfer before launching projection kernels."""
        import numpy as np

        import torch

        tetra_name = "ctf/tetra_A"
        if "ctf/tetrafoil_A" in columns and np.any(columns["ctf/tetrafoil_A"]):
            if tetra_name in columns and np.any(columns[tetra_name]) and not np.array_equal(
                columns[tetra_name], columns["ctf/tetrafoil_A"]
            ):
                raise ValueError("Conflicting CryoSPARC tetrafoil coefficient fields.")
            tetra_name = "ctf/tetrafoil_A"
        fields = (
            ("alignments3D/shift", 2, None), ("alignments3D/psize_A", 1, None),
            ("ctf/df1_A", 1, None), ("ctf/df2_A", 1, None), ("ctf/df_angle_rad", 1, 0),
            ("ctf/accel_kv", 1, None), ("ctf/cs_mm", 1, None), ("ctf/amp_contrast", 1, None),
            ("ctf/phase_shift_rad", 1, 0), ("ctf/shift_A", 2, 0), ("ctf/tilt_A", 2, 0),
            ("ctf/trefoil_A", 2, 0), (tetra_name, 4, 0), ("ctf/bfactor", 1, 0), ("blob/sign", 1, 1),
        )
        buffer = np.empty((count, sum(size for _, size, _ in fields)), dtype=np.float32)
        slices = {}
        start = 0
        for name, size, default in fields:
            section = slice(start, start + size)
            slices[name] = section
            if name in columns:
                values = np.asarray(columns[name])
                if size == 1 and values.shape == (count,):
                    values = values[:, None]
                if values.shape != (count, size):
                    raise ValueError(f"{name} must have {size} finite value(s) per particle.")
                buffer[:, section] = values
            elif default is None:
                raise ValueError(f"Required particle field is missing: {name}.")
            else:
                buffer[:, section] = default
            start += size
        if not np.isfinite(buffer).all():
            raise ValueError("Particle optics and shifts must be finite.")
        if np.any(buffer[:, slices["alignments3D/psize_A"]] <= 0):
            raise ValueError("alignments3D/psize_A must be positive.")
        if np.any(buffer[:, slices["ctf/accel_kv"]] <= 0):
            raise ValueError("ctf/accel_kv must be positive.")
        contrast = buffer[:, slices["ctf/amp_contrast"]]
        if np.any((contrast < 0) | (contrast > 1)):
            raise ValueError("ctf/amp_contrast must be in [0, 1].")
        if np.any(np.abs(buffer[:, slices["blob/sign"]]) != 1):
            raise ValueError("blob/sign must be +1 or -1.")
        packed = torch.from_numpy(buffer).to(self.device, non_blocking=True)
        return {name: packed[:, section] for name, section in slices.items()}, tetra_name

    def _project(self, xyz, half_labels):
        import numpy as np

        import torch
        import torch.nn.functional as functional

        nz, ny, nx = self._map_shape
        dimensions = (nx, ny, nz)
        result = torch.empty(xyz.shape[:2], dtype=torch.complex64, device=self.device)
        for half, spectrum in enumerate(self._spectra):
            selected = np.flatnonzero(half_labels == half)
            if not len(selected):
                continue
            rows = torch.as_tensor(selected, device=self.device)
            coordinates = xyz.index_select(0, rows)
            reflect = coordinates[..., 0] < 0
            coordinates = torch.where(reflect[..., None], -coordinates, coordinates)
            coordinates = coordinates * coordinates.new_tensor(dimensions) * self.map_pixel_size_A
            coordinates = coordinates + coordinates.new_tensor((0, ny // 2, nz // 2))
            coordinates = 2.0 * coordinates / coordinates.new_tensor((nx // 2, ny - 1, nz - 1)) - 1.0
            channels = torch.view_as_real(spectrum).movedim(-1, 0)[None, ...]
            sampled = functional.grid_sample(
                channels, coordinates[None, :, None, :, :], mode="bilinear", align_corners=True
            )[0, :, :, 0, :]
            sampled = torch.complex(sampled[0], torch.where(reflect, -sampled[1], sampled[1]))
            result.index_copy_(0, rows, sampled)
        return result

    def prepare(
        self,
        images,
        columns,
        *,
        opposite_half=False,
        pose_transpose=False,
        shift_sign=1,
        center_offset=0.0,
        radial_noise_override=None,
        noise_pool=None,
        optical_prediction=False,
        reuse_observation=None,
    ):
        """Build holdout and training statistics, optionally using floored noise from an earlier fit."""
        import numpy as np

        import torch
        from scipy.spatial.transform import Rotation

        images = np.asarray(images)
        if images.ndim != 3 or not len(images) or min(images.shape[1:]) < 6:
            raise ValueError("Expected a nonempty batch of finite particle images with shape (B, Y, X).")
        if reuse_observation is not None and not optical_prediction:
            raise ValueError("Observation reuse is available for optical prediction only")
        transfer_half = images.dtype == np.float16 and self.device.type == "cuda"
        if reuse_observation is None and transfer_half:
            half_images = torch.from_numpy(np.ascontiguousarray(images)).to(self.device, non_blocking=True)
            valid_pixels = torch.isfinite(half_images).all()
            image_tensor = half_images.float()
            del half_images
        elif reuse_observation is None and not np.isfinite(images).all():
            raise ValueError("Particle images must contain finite pixels.")
        count = len(images)
        pixel_size = np.asarray(columns["blob/psize_A"], dtype=float).reshape(-1)
        if len(pixel_size) != count or not np.isfinite(pixel_size).all() or pixel_size.min() <= 0:
            raise ValueError("blob/psize_A must have a positive value for each particle.")
        if not np.allclose(pixel_size, pixel_size[0], rtol=1e-6, atol=0):
            raise ValueError("Group particle images by blob pixel size before preparing each batch.")
        pixel_size = float(pixel_size[0])
        half_labels = np.asarray(columns["alignments3D/split"]).reshape(-1)
        if len(half_labels) != count or not np.isin(half_labels, (0, 1)).all():
            raise ValueError("alignments3D/split must contain A/B half labels encoded as 0/1.")
        if opposite_half:
            half_labels = 1 - half_labels
        poses = np.asarray(columns["alignments3D/pose"], dtype=np.float64)
        if poses.shape != (count, 3) or not np.isfinite(poses).all():
            raise ValueError("alignments3D/pose must contain an XYZ rotation vector for each particle.")
        rotations = Rotation.from_rotvec(poses).as_matrix().astype(np.float32)
        if pose_transpose:
            rotations = rotations.transpose(0, 2, 1).copy()
        rotations = torch.as_tensor(rotations, device=self.device)

        optics, tetra_name = self._optics(columns, count)

        if not math.isfinite(float(center_offset)) or shift_sign not in (-1, 0, 1):
            raise ValueError("Invalid projection center offset or shift direction.")
        selected, q, shell, shell_counts, fsc_weights, validation, training_shells, center_sign = self._grid(
            images.shape[1:], pixel_size,
        )
        corrected_q = q[None, :, :].expand(count, -1, -1)
        if "ctf/anisomag" in columns:
            delta = np.asarray(columns["ctf/anisomag"])
            if delta.shape not in ((count, 4), (count, 2, 2)) or not np.isfinite(delta).all():
                raise ValueError("ctf/anisomag must contain a finite 2x2 deviation matrix per particle.")
            if np.any(delta):
                anisomag = np.eye(2, dtype=np.float32)[None, ...] + delta.astype(np.float32).reshape(count, 2, 2)
                if np.any(np.linalg.det(anisomag) <= 0):
                    raise ValueError("ctf/anisomag produced a nonpositive matrix determinant.")
                corrected_q = torch.einsum("bij,kj->bki", torch.as_tensor(anisomag, device=self.device), q)

        volts = optics["ctf/accel_kv"] * 1000.0
        wavelength = 12.2643247 / torch.sqrt(volts * (1.0 + volts * 0.978466e-6))
        # The CryoSPARC rotation is the real-space pullback. Fourier column vectors
        # sample that same rotation, so row vectors multiply its transpose.
        shifts_A = optics["alignments3D/shift"] * optics["alignments3D/psize_A"]
        ramp = shift_sign * (2.0 * math.pi) * (shifts_A @ q.T)
        rotate = rotations.transpose(1, 2)
        negative = None
        if self.ewald_sign:
            # Native compute_xyz uses the Fourier chord length as |q|.
            r2 = corrected_q.square().sum(dim=2)
            z = self.ewald_sign * 0.5 * wavelength * r2
            lateral = torch.sqrt(1.0 - 0.25 * wavelength.square() * r2)
            xy = torch.bmm(corrected_q * lateral.unsqueeze(2), rotate[:, :2, :])
            dz = z.unsqueeze(2) * rotate[:, 2:3, :]
            plus, minus = xy + dz, xy - dz
            projection, negative = self._project(plus, half_labels), self._project(minus, half_labels)
            if center_offset:
                center = 2.0 * math.pi * center_offset * self.map_pixel_size_A
                projection *= torch.polar(torch.ones_like(ramp), center * plus.sum(dim=2))
                negative *= torch.polar(torch.ones_like(ramp), center * minus.sum(dim=2))
            del xy, dz, plus, minus
        else:
            xyz = torch.bmm(corrected_q, rotate[:, :2, :])
            projection = self._project(xyz, half_labels)
            if center_offset:
                ramp += 2.0 * math.pi * center_offset * self.map_pixel_size_A * xyz.sum(dim=2)
            del xyz

        x, y = corrected_q.unbind(dim=2)
        x2, y2 = x.square(), y.square()
        radial2, cos2, sin2 = x2 + y2, x2 - y2, 2.0 * x * y
        pi_wavelength = math.pi * wavelength
        basis = torch.stack((pi_wavelength * radial2, pi_wavelength * cos2, pi_wavelength * sin2), dim=1)
        df1, df2 = optics["ctf/df1_A"], optics["ctf/df2_A"]
        mean, amplitude = (df1 + df2) * 0.5, (df1 - df2) * 0.5
        twice_angle = 2.0 * optics["ctf/df_angle_rad"]
        contrast = optics["ctf/amp_contrast"]
        # Combine sine and cosine contrast terms as -cos(phase) so trial CTF
        # values and their derivatives use a single trigonometric argument.
        phase = (
            mean * basis[:, 0]
            + amplitude * (twice_angle.cos() * basis[:, 1] + twice_angle.sin() * basis[:, 2])
            - (0.5e7 * math.pi) * optics["ctf/cs_mm"] * wavelength.pow(3) * radial2.square()
            + optics["ctf/phase_shift_rad"]
            + torch.asin(contrast)
            - math.pi / 2.0
        )

        for name in ("ctf/odd_aberrations", "ctf/even_aberrations"):
            if name in columns and np.any(columns[name]):
                raise ValueError(f"Unsupported nonzero CTF coefficients in {name}.")
        # Zero aberrations are common. Avoid full image-grid kernels for their contributions.
        if np.any(columns.get("ctf/shift_A", 0)):
            shift = optics["ctf/shift_A"]
            ramp -= (2.0 * math.pi) * (shift[:, :1] * x + shift[:, 1:] * y)
        odd_factor = (2.0 * math.pi / 3.0) * wavelength.square()
        if np.any(columns.get("ctf/tilt_A", 0)):
            tilt = optics["ctf/tilt_A"]
            ramp += 3.0 * odd_factor * radial2 * (tilt[:, :1] * x + tilt[:, 1:] * y)
        if np.any(columns.get("ctf/trefoil_A", 0)):
            trefoil = optics["ctf/trefoil_A"]
            ramp += odd_factor * (trefoil[:, :1] * x * (x2 - 3.0 * y2) + trefoil[:, 1:] * y * (3.0 * x2 - y2))
        if np.any(columns.get(tetra_name, 0)):
            tetra = optics[tetra_name]
            phase -= (0.5 * math.pi) * wavelength.pow(3) * (
                4.0 * radial2 * (tetra[:, :1] * cos2 + tetra[:, 1:2] * sin2)
                + tetra[:, 2:3] * (cos2.square() - sin2.square())
                + 2.0 * tetra[:, 3:] * cos2 * sin2
            )
        envelope = torch.ones_like(ramp)
        if np.any(columns.get("ctf/bfactor", 0)):
            envelope = torch.exp(-0.25 * optics["ctf/bfactor"] * radial2)
        modulation = torch.polar(envelope, ramp)
        projection = projection * modulation
        if negative is not None:
            negative = negative * modulation

        if optical_prediction:
            if negative is None:
                predicted = -torch.cos(phase) * projection
            else:
                predicted = (-0.5 * torch.cos(phase)) * (projection + negative) + (
                    -0.5j * torch.sin(phase)) * (projection - negative)
            if reuse_observation is not None:
                return OpticalPrediction(predicted, reuse_observation.observed,
                                         reuse_observation.weights, reuse_observation.validation)

        signs = optics["blob/sign"]
        if not transfer_half:
            image_tensor = torch.as_tensor(np.ascontiguousarray(images, dtype=np.float32), device=self.device)
        even_box = images.shape[1] % 2 == 0 and images.shape[2] % 2 == 0
        fft_input = image_tensor if even_box else torch.fft.ifftshift(image_tensor, dim=(1, 2))
        observed = torch.fft.rfft2(fft_input).flatten(start_dim=1).index_select(1, selected)
        observed *= signs * center_sign if even_box else signs
        if center_offset:
            image_phase = (2.0 * math.pi * center_offset * pixel_size) * q.sum(dim=1)
            observed *= torch.polar(torch.ones_like(image_phase), image_phase)
        raw_power = observed.real.square() + observed.imag.square()
        # Estimate observation power separately on each shell. Held-out shells do
        # not set the training weights used on neighboring shells.
        keep = None
        rejected_count = supported_count = None
        rejection = None
        if self.fourier_outlier_power is not None or self.exclude_bands_A:
            rejection = self._fourier_rejection[(tuple(images.shape[1:]), pixel_size)]
        if rejection is not None:
            original_support, manually_rejected, detector = rejection
            supported_count = torch.full((count,), original_support, dtype=torch.long, device=self.device)
            if detector is None:
                rejected_count = torch.full_like(supported_count, manually_rejected)
            else:
                keep = detector.keep(raw_power, power_ratio=self.fourier_outlier_power)
                rejected_count = manually_rejected + (~keep).sum(dim=1)
                observed = observed.masked_fill(~keep, 0.)
                raw_power = raw_power.masked_fill(~keep, 0.)
        if optical_prediction and radial_noise_override is None:
            # Optical calibration streams particles and scores a normalized
            # correlation per image. Calibrate each image independently of its
            # batch companions and of the images in the other half-set.
            shell_power = raw_power.new_zeros((count, len(shell_counts))).index_add_(1, shell, raw_power)
            retained = (shell_counts if keep is None else
                        torch.zeros_like(shell_power).index_add_(1, shell, keep.to(raw_power.dtype)))
            noise = _floored_shell_noise(shell_power / retained.clamp_min(1.), training_shells)
            weights = fsc_weights / noise.index_select(1, shell)
        elif radial_noise_override is None:
            total = torch.zeros_like(shell_counts).index_add_(0, shell, raw_power.sum(dim=0))
            retained = (count * shell_counts if keep is None else torch.zeros_like(shell_counts).index_add_(
                0, shell, keep.sum(dim=0, dtype=raw_power.dtype)))
            if noise_pool is None:
                noise = _floored_shell_noise(total / retained.clamp_min(1.), training_shells)
                weights = fsc_weights / noise.index_select(0, shell)
                noise_calibration = noise.expand(count, -1) if self.keep_noise_calibration else None
            else:
                if noise_pool:
                    noise_pool["power"].add_(total)
                    noise_pool["count"].add_(retained)
                else:
                    noise_pool.update(power=total, count=retained, training_shells=training_shells)
                weights, noise_calibration = fsc_weights, None
        else:
            if (not torch.is_tensor(radial_noise_override) or not radial_noise_override.is_floating_point()
                    or radial_noise_override.shape != (count, len(shell_counts))
                    or radial_noise_override.device != raw_power.device
                    or not torch.all(torch.isfinite(radial_noise_override) & (radial_noise_override > 0))):
                raise ValueError("Radial noise calibration must be a finite positive tensor on the fit device (B, S)")
            weights = fsc_weights / radial_noise_override.index_select(1, shell)
            noise_calibration = radial_noise_override if self.keep_noise_calibration else None
        if keep is not None:
            weights = torch.where(keep, weights, 0.)
        if transfer_half and not valid_pixels.item():
            raise ValueError("Particle images must contain finite pixels.")
        if optical_prediction:
            return OpticalPrediction(predicted, observed, weights, validation)
        if negative is not None:
            return _ewald_statistics(projection, negative, observed, phase, basis, weights, validation, shell,
                                      rejected_fourier_count=rejected_count, supported_fourier_count=supported_count,
                                      radial_noise=noise_calibration)
        return FitData(
            phase=phase,
            basis=basis,
            cross=weights * (observed.real * projection.real + observed.imag * projection.imag),
            power=weights * (projection.real.square() + projection.imag.square()),
            image_power=weights * raw_power,
            validation=validation,
            shell_index=shell,
            rejected_fourier_count=rejected_count,
            supported_fourier_count=supported_count,
            radial_noise=noise_calibration,
        )


# Defocus and astigmatism optimization


@dataclass(frozen=True)
class FitResult:
    deltas: np.ndarray
    train_before: np.ndarray
    train_after: np.ndarray
    validation_before: np.ndarray
    validation_after: np.ndarray
    shared_deltas: np.ndarray = None
    defocus_window_A: np.ndarray = None
    filament_start_A: np.ndarray = None
    filament_start_accepted: bool = False
    filament_selected_rows: np.ndarray = None


# Ordered from a shared astigmatism change to unrestricted particle changes.
ASTIGMATISM_CANDIDATES = (("micrograph", 0.0), ("particle", 25.0), ("particle", 50.0),
                         ("particle", 75.0), ("particle", 100.0), ("particle", 150.0),
                         ("particle", 200.0), ("particle", 0.0))


def astigmatism_prior_scores(data, baseline, fit_settings):
    """Return summed two-fold predictive correlation gains and count of paired particles.

    All trials see exactly the same particles and frequency folds. The outer
    held-out shells are physically removed before any trial fit or comparison.
    """
    import numpy as np
    import torch

    train = ~data.validation
    shells, indices = torch.unique(data.shell_index[train], sorted=True, return_inverse=True)
    scores = np.zeros((len(ASTIGMATISM_CANDIDATES), len(baseline)))
    if len(shells) < 2:
        return scores.sum(axis=1), 0
    arrays = {k: getattr(data, k)[..., train] for k in ("phase", "basis", "cross", "power", "image_power")}
    if fit_settings.get("defocus_max_range_A") is not None:
        arrays["shell_index"] = data.shell_index[train]
    for fold in (0, 1):
        inner = FitData(**arrays, validation=(indices % 2 == fold))
        for i, (scope, width) in enumerate(ASTIGMATISM_CANDIDATES):
            fit = fit_ctf(inner, baseline, **dict(fit_settings, astigmatism_scope=scope, astigmatism_prior_A=width))
            scores[i] += 0.5 * (fit.validation_after - fit.validation_before)
    valid = np.isfinite(scores).all(axis=0)
    return scores[:, valid].sum(axis=1), int(valid.sum())


def _array_on_device(values, reference):
    import torch

    return torch.as_tensor(values, dtype=reference.dtype, device=reference.device)


class _FourierFit:
    def __init__(self, data, validation, rows=None, frequency_indices=None):
        import torch

        assessment = getattr(data, "assessment", None)
        mask = assessment if validation and assessment is not None else (data.validation == validation)
        phase, basis, cross, power, image_power = (
            data.phase, data.basis, data.cross, data.power, data.image_power
        )
        if rows is not None:
            selected = torch.as_tensor(rows, dtype=torch.long, device=phase.device)
            phase, basis, cross, power, image_power = (
                values.index_select(0, selected) for values in (phase, basis, cross, power, image_power)
            )
        if frequency_indices is None:
            self.phase = phase[:, mask]
            self.basis = basis[:, :, mask]
            self.cross = cross[:, mask]
            self.power = power[:, mask]
            self.image_power = image_power[:, mask].sum(dim=1)
        else:
            self.phase, self.basis, self.cross, self.power, image_power = (
                values.index_select(-1, frequency_indices) for values in (phase, basis, cross, power, image_power)
            )
            self.image_power = image_power.sum(dim=1)
        self.min_power = torch.finfo(self.power.dtype).tiny

    def _phase_at(self, deltas):
        import torch

        delta = _array_on_device(deltas, self.phase)
        return self.phase + torch.bmm(delta.unsqueeze(1), self.basis).squeeze(1)

    def _profile(self, ctf):
        import torch

        cross_sum = (self.cross * ctf).sum(dim=-1)
        model_power = (self.power * ctf.square()).sum(dim=-1)
        valid = (model_power > 0) & (self.image_power > 0)
        gain = torch.where(valid, cross_sum.clamp_min(0) / model_power.clamp_min(self.min_power), 0)
        return cross_sum, model_power, gain

    def correlations(self, deltas):
        import torch

        ctf = -self._phase_at(deltas).cos()
        cross_sum, model_power, _ = self._profile(ctf)
        valid = (model_power > 0) & (self.image_power > 0)
        denominator = (model_power.sqrt() * self.image_power.sqrt()).clamp_min(self.min_power)
        scores = torch.where(valid, (cross_sum / denominator).clamp(-1, 1), torch.nan)
        return scores.cpu().numpy()

    def _log_likelihood_gain(self, ctf):
        cross_sum, _, gain = self._profile(ctf)
        return 0.5 * gain * cross_sum

    def likelihoods(self, deltas):
        return self._log_likelihood_gain(-self._phase_at(deltas).cos())

    def objective(self, deltas):
        import torch

        return float(self.likelihoods(deltas).sum(dtype=torch.float64).item())

    def linearize(self, deltas, *, diagonal_only=False):
        import torch

        phase = self._phase_at(deltas)
        ctf = -phase.cos()
        _, model_power, gain = self._profile(ctf)
        derivative = phase.sin().unsqueeze(1) * self.basis
        weighted_derivative = self.power.unsqueeze(1) * derivative
        # Profile the gain out of the Gauss-Newton matrix as well as the objective.
        gain_direction = torch.bmm(weighted_derivative, ctf.unsqueeze(2))
        gain_direction = gain_direction / model_power.clamp_min(self.min_power).sqrt()[:, None, None]
        if diagonal_only:
            full_diagonal = (weighted_derivative * derivative).sum(dim=-1)
            diagonal = full_diagonal - gain_direction.squeeze(2).square()
            # Treat roundoff from subtracting two equal terms as zero information.
            tolerance = 4 * torch.finfo(diagonal.dtype).eps * full_diagonal
            diagonal = torch.where(diagonal > tolerance, diagonal, 0)
            curvature = diagonal * gain[:, None].square()
            return torch.cat((curvature, gain[:, None]), dim=1).cpu().numpy()
        residual_cross = self.cross - gain[:, None] * self.power * ctf
        gradient = gain[:, None] * torch.bmm(derivative, residual_cross.unsqueeze(2)).squeeze(2)
        hessian = torch.bmm(weighted_derivative, derivative.transpose(1, 2))
        hessian -= torch.bmm(gain_direction, gain_direction.transpose(1, 2))
        hessian *= gain[:, None, None].square()
        # Transfer the two small normal-equation arrays together.
        equations = torch.cat((gradient.unsqueeze(2), hessian), dim=2).cpu().numpy()
        return equations[:, :, 0], equations[:, :, 1:]

    def defocus_grid(self, deltas, candidates):
        import torch

        current_phase = self._phase_at(deltas)
        defocus_basis = self.basis[:, 0]
        rows, frequencies = self.phase.shape
        candidate_batch_size = max(1, 2_000_000 // max(1, rows * frequencies))
        scores = []
        starting_offsets = _array_on_device(deltas[:, 0], current_phase)
        candidates = _array_on_device(candidates, current_phase)
        for offsets in candidates.split(candidate_batch_size):
            offset_changes = offsets[:, None] - starting_offsets
            phase = current_phase + offset_changes.unsqueeze(2) * defocus_basis
            scores.append(self._log_likelihood_gain(-phase.cos()))
        return torch.cat(scores).cpu().numpy()


@_no_grad
def score_ctf(data, deltas, *, validation=False):
    """Return the signed weighted correlations at the supplied offsets.

    Rows with no observed or predicted power in the selected frequencies yield
    NaN, as their correlation is undefined.
    """
    import numpy as np

    if np.shape(deltas) != (data.phase.shape[0], 3):
        raise ValueError("CTF offsets must have one defocus and two astigmatism values per row")
    return _FourierFit(data, validation).correlations(deltas)


@_no_grad
def conditional_fit_diagnostics(data, deltas):
    """Return the data-only conditional scales and profiled gain per image.

    The scale is the inverse square root of the training Gauss-Newton diagonal
    after profiling out gain. Each CTF coordinate is conditioned on the other
    two and any applied group restraints are ignored. A direction with no
    locally informative curvature yields infinity. The gain is fit at the
    applied offsets, using the same training terms as the curvature.
    """
    import numpy as np

    if np.shape(deltas) != (data.phase.shape[0], 3):
        raise ValueError("CTF offsets must have one defocus and two astigmatism values per row")
    result = _FourierFit(data, False).linearize(deltas, diagonal_only=True)
    precision = result[:, :3].astype(float)
    informative = np.isfinite(precision) & (precision > 0)
    uncertainty = np.full(precision.shape, np.inf)
    uncertainty[informative] = 1 / np.sqrt(precision[informative])
    return uncertainty, result[:, 3]


def conditional_uncertainty_A(data, deltas):
    """Return data-only conditional one-sigma scales for the three offsets per image."""
    return conditional_fit_diagnostics(data, deltas)[0]


@_no_grad
def sample_defocus_profiles(data, deltas, rows, offsets_A):
    """Return training and held-out profile likelihoods relative to the fitted offset.

    Candidate offsets are absolute changes from the input mean defocus. The
    fitted astigmatism is held fixed and a nonnegative gain is profiled at every
    trial, independently on each frequency split. Output rows follow the given
    particle indices and output columns follow the supplied candidate offsets.
    Rows with no weighted signal in a frequency split yield NaN there.
    """
    import numpy as np
    import torch

    count = data.phase.shape[0]
    if np.shape(deltas) != (count, 3):
        raise ValueError("CTF offsets must have one defocus and two astigmatism values per row")
    rows = np.asarray(rows)
    offsets = np.asarray(offsets_A, dtype=float)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu") or np.any(rows < 0) or np.any(rows >= count):
        raise ValueError("Profile rows must be a one-dimensional array of valid particle indices")
    if offsets.ndim != 1 or not np.isfinite(offsets).all():
        raise ValueError("Defocus profile offsets must be a one-dimensional array of finite values")
    if not rows.size or not offsets.size:
        return np.empty((len(rows), len(offsets))), np.empty((len(rows), len(offsets)))
    fitted = np.asarray(deltas)[rows]
    profiles = []
    for validation in (False, True):
        fit = _FourierFit(data, validation, rows)
        score = fit.defocus_grid(fitted, offsets).T
        score -= fit.likelihoods(fitted).cpu().numpy()[:, None]
        available = ((fit.image_power > 0) & torch.any(fit.power > 0, dim=1)).cpu().numpy()
        score[~available] = np.nan
        profiles.append(score)
    return tuple(profiles)


@_no_grad
def astigmatism_score_surface(data, deltas, row, components_A):
    """Score cosine/sine astigmatism offsets with the applied mean defocus held fixed.

    The two returned arrays use sine as the vertical axis and cosine as the
    horizontal axis. Each split profiles its own gain. Priors are excluded.
    """
    import numpy as np
    import torch

    components = np.asarray(components_A, dtype=float)
    if components.ndim != 1 or not len(components) or not np.isfinite(components).all():
        raise ValueError("The astigmatism grid must be a nonempty finite vector")
    cosine, sine = np.meshgrid(components, components)
    grid = np.column_stack((cosine.ravel(), sine.ravel()))
    surfaces = []
    for validation in (False, True):
        fit = _FourierFit(data, validation, [row])
        if not (fit.image_power > 0).item() or not torch.any(fit.power > 0).item():
            surfaces.append(np.full(cosine.shape, np.nan))
            continue
        phase = fit.phase + float(deltas[row, 0]) * fit.basis[:, 0]
        batch_size = max(1, 1_000_000 // phase.shape[1])
        scores = []
        for first in range(0, len(grid), batch_size):
            offsets = _array_on_device(grid[first:first + batch_size], phase)
            trial = phase + offsets @ fit.basis[0, 1:]
            scores.append(fit._log_likelihood_gain(-trial.cos()).cpu().numpy())
        surface = np.concatenate(scores).reshape(cosine.shape)
        surfaces.append(surface - surface.max())
    return tuple(surfaces)


def _parameter_indices(scopes, row_count):
    import numpy as np

    mapping = np.full((row_count, 3), -1, dtype=np.intp)
    axis = []
    for column, scope in enumerate(scopes):
        if scope != "fixed":
            size = 1 if scope == "micrograph" else row_count
            mapping[:, column] = np.arange(len(axis), len(axis) + size)
            axis.extend([column] * size)
    return mapping, np.asarray(axis, dtype=np.intp)


def defocus_restraints(count, edges, spatial_prior_A, spatial_target, subparticle_edges, subparticle_prior_A,
                       filament_curvature, filament_heights):
    import numpy as np
    from scipy import sparse

    operators, offsets = [], []
    for graph, width, target in ((edges, spatial_prior_A, spatial_target),
                                 (subparticle_edges, subparticle_prior_A, None)):
        if graph is None or isinstance(graph, SiblingGroups) or width <= 0 or not len(graph[0]):
            continue
        left, right, weight = graph
        scale = np.sqrt(weight) / width
        incidence = sparse.csr_matrix((np.r_[scale, -scale],
            (np.tile(np.arange(len(left)), 2), np.r_[left, right])), shape=(len(left), count))
        operators.append(incidence)
        offsets.append(incidence @ target if target is not None else np.zeros(len(left)))
    if filament_curvature is not None and filament_curvature.shape[0]:
        operators.append(filament_curvature)
        offsets.append(filament_curvature @ filament_heights)
    return operators, offsets


class _ParameterFit:
    def __init__(self, fourier, scopes, bounds, step, initial, astigmatism_prior_A,
                 edges=None, spatial_prior_A=0, spatial_target=None, *,
                 subparticle_edges=None, subparticle_prior_A=0, filament_curvature=None, filament_heights=None):
        import numpy as np
        from scipy import sparse

        self.fourier = fourier
        self.mapping, self.axis = _parameter_indices(scopes, len(initial))
        self.slots = self.mapping >= 0
        self.parameter_indices = self.mapping[self.slots]
        self.bounds = bounds[self.axis]
        self.step_limit = step[self.axis]
        count = len(self.axis)
        self.frozen = None
        self.deltas = np.zeros_like(initial)
        self.initial = np.zeros(count)
        self.initial[self.parameter_indices] = initial[self.slots]
        self.prior_target = np.zeros(count)
        self.prior_precision = np.zeros(count)
        if scopes[1] == "particle" and astigmatism_prior_A > 0:
            selected = self.axis != 0
            self.prior_target[selected] = self.initial[selected]
            self.prior_precision[selected] = 1 / astigmatism_prior_A**2

        operators, offsets = [], []
        if scopes[0] == "particle":
            operators, offsets = defocus_restraints(
                len(initial), edges, spatial_prior_A, spatial_target, subparticle_edges, subparticle_prior_A,
                filament_curvature, filament_heights)
        self.sibling_groups = (subparticle_edges if scopes[0] == "particle" and subparticle_prior_A > 0
                               and isinstance(subparticle_edges, SiblingGroups) else None)
        self.coupled = bool(operators) or self.sibling_groups is not None
        if self.coupled:
            self.defocus_parameters = self.mapping[:, 0]
            self.constraints = sparse.vstack(operators, format="csr") if operators else sparse.csr_matrix((0, len(initial)))
            self.offset = np.concatenate(offsets) if offsets else np.empty(0)
            self.constraint_diagonal = np.asarray(self.constraints.power(2).sum(axis=0)).ravel()
            self.constraint_gradient_at_zero = self.constraints.T @ self.offset
            self.regularizer = sparse.diags(self.prior_precision, format="csc")
            coefficients = self.constraints.tocoo()
            constraint_parameters = sparse.csr_matrix(
                (coefficients.data, (coefficients.row, self.defocus_parameters[coefficients.col])),
                shape=(len(self.offset), count))
            # Wide constraint residuals add C.T C. A family center removes a
            # rank-one common mode from its positive diagonal. Preserve both
            # terms as sparse auxiliary equations, including on active bounds.
            auxiliary_rows, auxiliary_signs = [], []
            self.damping_adjust = np.zeros(count)
            if np.any(np.diff(self.constraints.indptr) > 16):
                auxiliary_rows.append(constraint_parameters)
                auxiliary_signs.append(-np.ones(len(self.offset)))
                self.damping_adjust[self.defocus_parameters] = self.constraint_diagonal
            else:
                self.regularizer += constraint_parameters.T @ constraint_parameters
            groups = self.sibling_groups
            if groups is not None:
                # For n siblings the complete-graph precision is
                # (n I - 11.T) / ((n - 1) sigma²), independent of ordering.
                weights = 1. / ((groups.sizes - 1) * subparticle_prior_A**2)
                self.sibling_centering_weight = (groups.sizes * weights)[groups.family]
                parameters = self.defocus_parameters[groups.rows]
                leaf_diagonal = np.zeros(count)
                leaf_diagonal[parameters] = self.sibling_centering_weight
                self.regularizer += sparse.diags(leaf_diagonal, format="csc")
                common = sparse.csr_matrix((np.sqrt(weights[groups.family]), (groups.family, parameters)),
                                           shape=(len(groups.sizes), count))
                auxiliary_rows.append(common)
                auxiliary_signs.append(np.ones(len(groups.sizes)))
                self.damping_adjust[parameters] -= weights[groups.family]
                self.constraint_diagonal[groups.rows] += 1. / subparticle_prior_A**2
            self.auxiliary_rows = sparse.vstack(auxiliary_rows, format="csr") if auxiliary_rows else None
            self.auxiliary_signs = np.concatenate(auxiliary_signs) if auxiliary_signs else None
            rows, first_axis, second_axis = np.nonzero(self.slots[:, :, None] & self.slots[:, None, :])
            self.local_hessian = rows, first_axis, second_axis
            self.hessian_indices = self.mapping[rows, first_axis], self.mapping[rows, second_axis]
        else:
            self.local_axes = np.flatnonzero(np.asarray(scopes) == "particle")
            self.shared_axes = np.flatnonzero(np.asarray(scopes) == "micrograph")
            self.local_parameters = self.mapping[:, self.local_axes]
            self.shared_parameters = self.mapping[0, self.shared_axes]

    def unpack(self, parameters):
        self.deltas[self.slots] = parameters[self.parameter_indices]
        return self.deltas

    def freeze_rows(self, rows, deltas):
        """Fix independent rows to the fitted values supplied by their own objective."""
        import numpy as np

        slots = self.slots & rows[:, None]
        indices = self.mapping[slots]
        self.frozen = np.zeros(len(self.initial), dtype=bool)
        self.frozen[indices] = True
        self.initial[indices] = deltas[slots]

    def objective_parts(self, parameters):
        import numpy as np

        prior = np.dot(self.prior_precision, (parameters - self.prior_target)**2)
        if self.coupled:
            residual = self.constraints @ parameters[self.defocus_parameters] + self.offset
            prior += residual @ residual
            if self.sibling_groups is not None:
                centered = self.sibling_groups.centered(parameters[self.defocus_parameters])
                prior += np.dot(self.sibling_centering_weight, centered**2)
        likelihood = self.fourier.objective(self.unpack(parameters))
        return likelihood - 0.5 * prior, likelihood

    def constraint_gradient(self, defocus):
        gradient = self.constraints.T @ (self.constraints @ defocus + self.offset)
        if self.sibling_groups is not None:
            groups = self.sibling_groups
            gradient[groups.rows] += self.sibling_centering_weight * groups.centered(defocus)
        return gradient

    def linearize(self, parameters):
        import numpy as np
        from scipy import sparse

        image_gradient, image_hessian = self.fourier.linearize(self.unpack(parameters))
        gradient = np.bincount(self.parameter_indices, weights=image_gradient[self.slots],
                               minlength=len(parameters))
        gradient -= self.prior_precision * (parameters - self.prior_target)
        if not self.coupled:
            return gradient, image_hessian
        gradient[self.defocus_parameters] -= self.constraint_gradient(parameters[self.defocus_parameters])
        hessian = sparse.coo_matrix(
            (image_hessian[self.local_hessian], self.hessian_indices),
            shape=(len(parameters), len(parameters)),
        )
        return gradient, hessian.tocsc() + self.regularizer

    def _solve_without_edges(self, hessian, free, gradient, damping):
        """Eliminate independent particle blocks to solve the shared coordinates."""
        import numpy as np

        step = np.zeros_like(gradient)
        shared, local = self.shared_parameters, self.local_parameters
        s, p = self.shared_axes, self.local_axes
        # A blocked coordinate gets a unit diagonal, zero RHS and no couplings.
        shared_free = free[shared]
        shared_rhs = gradient[shared] * shared_free
        shared_hessian = hessian[:, s[:, None], s].sum(axis=0, dtype=float)
        shared_hessian *= shared_free[:, None] & shared_free
        shared_hessian.flat[::len(s) + 1] += np.where(
            shared_free, damping[shared] + self.prior_precision[shared], 1.0)
        if len(p):
            local_free = free[local]
            local_hessian = hessian[:, p[:, None], p].astype(float)
            local_hessian *= local_free[:, :, None] & local_free[:, None, :]
            index = np.arange(len(p))
            local_hessian[:, index, index] += np.where(
                local_free, damping[local] + self.prior_precision[local], 1.0)
            local_rhs = gradient[local] * local_free
            if not len(s):
                step[local] = np.linalg.solve(local_hessian, local_rhs[..., None]).squeeze(2)
                return step

            active = local_free[:, :, None] & shared_free
            local_to_shared = hessian[:, p[:, None], s] * active
            shared_to_local = hessian[:, s[:, None], p] * active.transpose(0, 2, 1)
            partial = np.linalg.solve(local_hessian, np.concatenate((local_rhs[..., None], local_to_shared), axis=2))
            shared_hessian -= (shared_to_local @ partial[:, :, 1:]).sum(axis=0)
            shared_rhs -= (shared_to_local @ partial[:, :, :1]).sum(axis=0).squeeze(1)

        step[shared] = np.linalg.solve(shared_hessian, shared_rhs)
        if len(p):
            step[local] = partial[:, :, 0] - partial[:, :, 1:] @ step[shared]
        return step

    def optimize(self, start=None, *, start_objective=None):
        import numpy as np
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        parameters = self.initial.copy() if start is None else start.copy()
        if not parameters.size:
            return self.unpack(parameters).copy()
        objective = self.objective_parts(parameters)[0] if start_objective is None else start_objective
        for _ in range(16):
            gradient, hessian = self.linearize(parameters)
            free = ((parameters > -self.bounds) | (gradient > 0)) & (
                (parameters < self.bounds) | (gradient < 0)
            )
            if self.frozen is not None:
                free[self.frozen] = False
            if not np.any(free):
                break
            if self.coupled:
                diagonals = hessian.diagonal() + self.damping_adjust
                diagonals = np.maximum(diagonals, 1e-8)
                update = np.zeros_like(parameters)
                local_hessian = hessian[free, :][:, free] + sparse.diags(1e-3 * diagonals[free] + 1e-8)
                if self.auxiliary_rows is None:
                    update[free] = spsolve(local_hessian, gradient[free])
                else:
                    active_constraints = self.auxiliary_rows[:, free]
                    auxiliary = sparse.diags(self.auxiliary_signs, format="csc")
                    system = sparse.bmat([[local_hessian, active_constraints.T],
                                          [active_constraints, auxiliary]], format="csc")
                    rhs = np.r_[gradient[free], np.zeros(active_constraints.shape[0])]
                    update[free] = spsolve(system, rhs)[:free.sum()]
            else:
                diagonal = np.bincount(
                    self.parameter_indices, weights=hessian.diagonal(axis1=1, axis2=2)[self.slots],
                    minlength=len(parameters),
                ) + self.prior_precision
                diagonals = np.maximum(diagonal, 1e-8)
                try:
                    update = self._solve_without_edges(hessian, free, gradient, 1e-3 * diagonals + 1e-8)
                except np.linalg.LinAlgError:
                    update = np.zeros_like(parameters)
            update = np.clip(update, -self.step_limit, self.step_limit)
            if not np.isfinite(update).all() or np.dot(update, gradient) <= 0:
                update[free] = np.clip(gradient[free] / diagonals[free],
                                       -self.step_limit[free], self.step_limit[free])
            improved = False
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = np.clip(parameters + scale * update, -self.bounds, self.bounds)
                if np.max(np.abs(candidate - parameters)) < 0.01:
                    break
                trial = self.objective_parts(candidate)[0]
                if trial > objective:
                    parameters, objective = candidate, trial
                    improved = True
                    break
            if not improved:
                break
        return self.unpack(parameters).copy()

    def unsupported_rows(self, support=None):
        """Find components with no image information to anchor their defocus."""
        import numpy as np
        import torch
        if support is None:
            support = ((self.fourier.image_power > 0) & torch.any(self.fourier.power > 0, dim=1)).cpu().numpy()
        if support.all():
            return np.empty(0, dtype=np.intp)
        labels = self.constraint_components()
        informed = np.zeros(labels.max() + 1, dtype=bool)
        informed[labels[support]] = True
        return np.flatnonzero(~informed[labels])

    def constraint_components(self):
        """Connected row labels for all active defocus restraints, including siblings."""
        import numpy as np
        from scipy import sparse

        # Use the bipartite incidence graph so ties between many copies stay sparse.
        incidence = self.constraints
        rows = incidence.shape[1]
        if self.sibling_groups is not None:
            groups = self.sibling_groups
            membership = sparse.csr_matrix((np.ones(len(groups.rows)), (groups.family, groups.rows)),
                                           shape=(len(groups.sizes), rows))
            incidence = sparse.vstack([incidence, membership], format="csr")
        links = sparse.bmat([[None, incidence.T], [incidence, None]], format="csr")
        links.eliminate_zeros()
        return sparse.csgraph.connected_components(links, directed=False)[1][:rows]

    def component_improvement(self, original, alternative, labels):
        """Exact penalized score change by component, conditional on shared parameters."""
        import numpy as np

        before = self.fourier.likelihoods(original)
        after = self.fourier.likelihoods(alternative)
        gain = (after.double() - before.double()).cpu().numpy()
        # For a quadratic cost the midpoint gradient gives the exact change.
        # This includes the curvature, XY, pair and sparse sibling penalties.
        midpoint = .5 * (original + alternative)
        change = alternative - original
        gain -= change[:, 0] * self.constraint_gradient(midpoint[:, 0])
        prior = np.zeros_like(change)
        prior[self.slots] = (self.prior_precision[self.parameter_indices] *
                             (midpoint[self.slots] - self.prior_target[self.parameter_indices]))
        gain -= np.sum(prior * change, axis=1)
        return np.bincount(labels, weights=gain)


def _validated_edges(edges, rows, label):
    import numpy as np

    if edges is None:
        return None
    arrays = tuple(np.asarray(array) for array in edges)
    if len(arrays) != 3:
        raise ValueError(f"{label} edges require left indices, right indices, and weights")
    left, right, weight = arrays
    if not all(array.ndim == 1 for array in arrays) or not len(left) == len(right) == len(weight):
        raise ValueError(f"{label} edges require matching one-dimensional indices and weights")
    if (left.dtype.kind not in "iu" or right.dtype.kind not in "iu" or
            np.any(left < 0) or np.any(right < 0) or np.any(left >= rows) or np.any(right >= rows)
            or np.any(left == right) or not np.isfinite(weight).all() or np.any(weight < 0)):
        raise ValueError(f"{label} edges require distinct valid particle indices and finite nonnegative weights")
    return left.astype(np.intp, copy=False), right.astype(np.intp, copy=False), weight


def fit_retry_row(data, original, shared, options, defocus_precision=0.0, defocus_target=0.0):
    """Conditional retry with shared coordinates, prior centers and neighboring offsets fixed."""
    import numpy as np

    training = _FourierFit(data, False)
    scopes = tuple("particle" if s == "particle" else "fixed" for s in
                   (options["defocus_scope"], options["astigmatism_scope"], options["astigmatism_scope"]))
    df_range, astig_range = options["defocus_range_A"], options["astigmatism_range_A"]
    bounds = np.array([df_range, astig_range, astig_range])
    step = np.array([options["defocus_step_A"], max(10, astig_range / 4), max(10, astig_range / 4)])
    fitter = _ParameterFit(training, scopes, bounds, step, np.asarray(shared)[None, :], options["astigmatism_prior_A"])
    fitter.deltas[~fitter.slots] = original[None, :][~fitter.slots]
    start = original[fitter.axis].copy()
    if scopes[0] == "particle":
        fitter.prior_precision[0] = defocus_precision
        fitter.prior_target[0] = defocus_target
        offsets = np.append(np.arange(step[0], df_range, step[0]), df_range)
        grid = np.r_[original[0], 0, -offsets, offsets]
        likelihood = training.defocus_grid(original[None, :], grid)[:, 0]
        start[0] = grid[np.argmax(likelihood - 0.5 * defocus_precision * (grid - defocus_target)**2)]
    proposed = fitter.optimize(start)[0]
    evidence = training.likelihoods(proposed[None, :]).item()
    return proposed if np.isfinite(evidence) and evidence > 0 else original.copy()


def _check_inputs(data, baseline, scopes, bounds, defocus_step_A, astigmatism_prior_A,
                  spatial_prior_A, spatial_target, subparticle_prior_A):
    import numpy as np
    import torch

    if data.phase.ndim != 2:
        raise ValueError("Fourier phase must have particle and frequency axes")
    rows, frequencies = data.phase.shape
    if not rows or not frequencies:
        raise ValueError("CTF fitting requires at least one particle and one frequency")
    if data.basis.shape != (rows, 3, frequencies) or any(
        array.shape != (rows, frequencies) for array in (data.cross, data.power, data.image_power)
    ):
        raise ValueError("Fourier observations and CTF basis must match the phase grid")
    if data.validation.shape != (frequencies,) or data.validation.dtype != torch.bool:
        raise ValueError("Validation must be a Boolean mask over Fourier frequencies")
    if baseline.shape != (rows, 3) or not np.isfinite(baseline).all():
        raise ValueError("Baseline requires finite mean defocus and two astigmatism components per row")
    if any(scope not in {"fixed", "micrograph", "particle"} for scope in scopes):
        raise ValueError("CTF fit scope must be fixed, micrograph, or particle")
    controls = (*bounds, defocus_step_A, astigmatism_prior_A, spatial_prior_A, subparticle_prior_A)
    if not np.isfinite(controls).all() or min(controls) < 0 or defocus_step_A <= 0:
        raise ValueError("CTF ranges and prior scales must be finite and nonnegative, and grid step positive")
    if spatial_target is not None and (spatial_target.shape != (rows,) or not np.isfinite(spatial_target).all()):
        raise ValueError("Spatial target must have one finite mean defocus per particle")


def _adaptive_defocus_evidence(data, fitted, initial_range, cap, step):
    """Weighted likelihood changes from the narrow result on disjoint training shells."""
    import numpy as np
    import torch

    train = torch.nonzero(~data.validation, as_tuple=True)[0]
    shells, partition = torch.unique(data.shell_index[train], sorted=True, return_inverse=True)
    if len(shells) < 4:
        return None

    # Keep the distant scan bounded even when the requested cap is very large.
    intervals = int(np.ceil(min(32., (cap - initial_range) / step)))
    spacing = (cap - initial_range) / intervals
    outside = np.r_[initial_range + spacing / 4., np.linspace(initial_range, cap, intervals + 1)[1:]]
    candidates = np.r_[-outside[::-1], outside]
    evidence, support = [], []
    for fold in (0, 1):
        frequencies = train[partition % 2 == fold]
        split = _FourierFit(data, False, frequency_indices=frequencies)
        change = split.defocus_grid(fitted, candidates) - split.likelihoods(fitted).cpu().numpy()
        evidence.append(change)
        support.append(((split.image_power > 0) & torch.any(split.power > 0, dim=1)).cpu().numpy())
        del split
    return candidates, np.stack(evidence), support[0] & support[1]


def _supported_defocus_trials(evidence, margin):
    # Both sets must prefer the same offset, with a substantial share of their
    # individual best improvement. An alias favored by only one set fails here.
    each = (evidence > margin) & (evidence >= 0.5 * evidence.max(axis=1, keepdims=True))
    return each.all(axis=0)


def _adaptive_defocus_candidates(data, fitted, initial_range, cap, step, shared):
    """Find outward trial offsets supported by both complete training-shell sets."""
    import numpy as np

    windows = np.full(len(fitted), initial_range, dtype=float)
    proposed = fitted[:, 0].copy()
    scored = _adaptive_defocus_evidence(data, fitted, initial_range, cap, step)
    if scored is None:
        return proposed, windows
    candidates, evidence, observed = scored
    if shared:
        evidence = evidence.sum(axis=2, keepdims=True, dtype=float)
    # A same-side continuation of a fit already near its starting bound is a
    # local comparison. Use a larger likelihood margin for a distant search.
    current = fitted[:1, 0] if shared else fitted[:, 0]
    continuation = (np.sign(candidates[:, None]) == np.sign(current)) & (np.abs(current) >= 0.9 * initial_range)
    continuation &= np.abs(candidates[:, None]) <= 2.5 * initial_range
    margin = np.where(continuation, 0.1, 0.5)
    eligible = _supported_defocus_trials(evidence, margin)
    total = evidence.sum(axis=0)
    ranked = np.where(eligible, total, -np.inf)
    best = np.argmax(ranked, axis=0)
    scores = ranked[best, np.arange(len(best))]

    if not shared and observed.sum() >= 6:
        # A coherent exposure-wide error can be visible in the pool before
        # individual images support a precise estimate. Require a majority in
        # each shell set so one strong outlier cannot widen its neighbors.
        verified = evidence[:, :, observed]
        pooled = verified.sum(axis=2, keepdims=True, dtype=float)
        votes = (verified > 0).mean(axis=2)
        common = (votes >= 0.6).all(axis=0) & _supported_defocus_trials(pooled, 0.5)[:, 0]
        if common.any():
            seed = np.argmax(np.where(common, pooled.sum(axis=0)[:, 0], -np.inf))
            use_seed = observed & (total[seed] > 0) & (total[seed] > scores)
            best[use_seed] = seed
            scores[use_seed] = total[seed, use_seed]

    if shared and np.isfinite(scores[0]):
        proposed[:] = candidates[best[0]]
    elif not shared:
        selected = np.isfinite(scores)
        proposed[selected] = candidates[best[selected]]
    expanded = np.abs(proposed) > initial_range
    windows[expanded] = np.minimum(cap, np.ceil(np.abs(proposed[expanded]) / initial_range) * initial_range)
    return proposed, windows


def _refresh_astigmatism_prior(fitter, start, shared):
    """Re-estimate the shared prior center with the supported trial defocus fixed."""
    import numpy as np

    deltas = fitter.unpack(start)
    initial = np.broadcast_to(shared, deltas.shape)
    astig = fitter.axis != 0
    bounds = np.array([0., fitter.bounds[astig].max(), fitter.bounds[astig].max()])
    steps = np.array([0., fitter.step_limit[astig].max(), fitter.step_limit[astig].max()])
    conditional = _ParameterFit(fitter.fourier, ("fixed", "micrograph", "micrograph"), bounds, steps, initial, 0.)
    conditional.deltas[:, 0] = deltas[:, 0]
    zero = np.zeros(2)
    inherited_score, _ = conditional.objective_parts(conditional.initial)
    zero_score, _ = conditional.objective_parts(zero)
    shared_start = conditional.initial if inherited_score >= zero_score else zero
    shared[1:] = conditional.optimize(shared_start)[0, 1:]
    fitter.prior_target[astig] = shared[fitter.axis[astig]]

    # Keep a useful particle-specific start where the improved shared anchor
    # does not beat it under the new penalized objective.
    candidate = start.copy()
    candidate[astig] = fitter.prior_target[astig]
    current_score, _ = fitter.objective_parts(start)
    candidate_score, _ = fitter.objective_parts(candidate)
    return (candidate, candidate_score) if candidate_score > current_score else (start, current_score)


def _polish_adaptive_defocus(fitter, deltas, proposed, windows, shared):
    """Polish from a supported basin with expanded bounds and graph restraints."""
    import numpy as np

    indices = fitter.mapping[:, 0]
    fitter.bounds[indices] = windows
    start = fitter.initial.copy()
    start[fitter.parameter_indices] = deltas[fitter.slots]
    current_score, _ = fitter.objective_parts(start)
    alternative = start.copy()
    alternative[indices] = proposed
    alternative_score, _ = fitter.objective_parts(alternative)
    if fitter.coupled and np.count_nonzero(proposed != deltas[:, 0]) > 1:
        # A few incompatible trials can make a simultaneous jump unfavorable.
        # Rank individual trials conditional on current neighbors, then score
        # the resulting subset with the exact, coupled objective.
        candidate = deltas.copy()
        candidate[:, 0] = proposed
        gain = (fitter.fourier.likelihoods(candidate) - fitter.fourier.likelihoods(deltas)).cpu().numpy()
        difference = proposed - deltas[:, 0]
        gradient = fitter.constraint_gradient(deltas[:, 0])
        marginal = gain - difference * (gradient + 0.5 * difference * fitter.constraint_diagonal)
        beneficial = marginal > 0
        if beneficial.any():
            subset = start.copy()
            subset[indices[beneficial]] = proposed[beneficial]
            subset_score, _ = fitter.objective_parts(subset)
            if subset_score <= current_score and alternative_score <= current_score:
                best = np.argmax(marginal)
                subset = start.copy()
                subset[indices[best]] = proposed[best]
                subset_score, _ = fitter.objective_parts(subset)
            if subset_score > alternative_score:
                alternative, alternative_score = subset, subset_score
    if alternative_score > current_score:
        start, current_score = alternative, alternative_score
        if np.any(fitter.prior_precision[fitter.axis != 0] > 0):
            start, current_score = _refresh_astigmatism_prior(fitter, start, shared)
    result = fitter.optimize(start, start_objective=current_score)
    if fitter.coupled:
        result[fitter.unsupported_rows(), 0] = 0
    return result


def _fit_particle_parameters(fitter, deltas, candidates, particle_defocus):
    import numpy as np

    start = fitter.initial.copy()
    if particle_defocus:
        candidates = np.concatenate(([deltas[0, 0]], candidates))
        grid_scores = fitter.fourier.defocus_grid(deltas, candidates)
        # Initialize local marginal fits conditional on their neighbors at the
        # shared start. The optimizer then jointly adjusts connected particles.
        if fitter.coupled:
            quadratic = fitter.constraint_diagonal
            linear = fitter.constraint_gradient_at_zero
            grid_delta = candidates[:, None] - deltas[0, 0]
            grid_scores = grid_scores.astype(float) - (0.5 * grid_delta**2 * quadratic + grid_delta * linear)
        start[fitter.mapping[:, 0]] = candidates[np.argmax(grid_scores, axis=0)]
    if fitter.frozen is not None:
        start[fitter.frozen] = fitter.initial[fitter.frozen]
    start_objective, likelihood = fitter.objective_parts(start)
    if not np.array_equal(start, fitter.initial):
        initial_objective, initial_likelihood = fitter.objective_parts(fitter.initial)
        if start_objective < initial_objective:
            start, start_objective, likelihood = fitter.initial, initial_objective, initial_likelihood
    # A prior alone must not overwrite CTFs with no positive fitted signal.
    if likelihood > 0:
        deltas = fitter.optimize(start, start_objective=start_objective)
    if fitter.coupled:
        deltas[fitter.unsupported_rows(), 0] = 0
    return deltas


def _supported_filament_start(fitter, proposal):
    """Require signal at two nearby, distinct, non-suspect sites, before local optimization."""
    import numpy as np

    labels, sites = proposal.run_label, proposal.site_label
    correction = proposal.correction_A
    # At the common starting CTF, twice the profiled gain in noise units
    # equals the squared positive cross term divided by model power. Requiring
    # a matched-filter score >= 3 is a screening heuristic, not a p-value.
    strength = fitter.fourier.likelihoods(fitter.unpack(fitter.initial)).cpu().numpy()
    anchor = (labels >= 0) & (correction == 0) & (strength >= 4.5)
    has_signal = np.zeros(sites.max() + 2, dtype=bool)  # Last slot for -1 padding.
    has_signal[sites[anchor]] = True
    supported = has_signal[proposal.neighbors].sum(axis=1) >= 2
    if not supported.any():
        return None, None
    tested = np.zeros_like(has_signal)
    tested[np.unique(sites[correction != 0])[supported]] = True
    active = np.zeros(labels.max() + 2, dtype=bool)
    active[labels[tested[sites]]] = True
    return np.where(tested[sites], correction, 0.), active[labels]


def _try_filament_start(fitter, deltas, windows, proposal, half_width, cap):
    """Optimize a second start and compare each independent group on training data."""
    import numpy as np

    prediction, active = _supported_filament_start(fitter, proposal)
    if prediction is None:
        return deltas, windows, None, None
    indices = fitter.defocus_parameters
    original_bounds = fitter.bounds[indices]
    trial_windows = np.maximum(original_bounds, np.abs(prediction) + half_width)
    if cap is not None:
        np.minimum(trial_windows, cap, out=trial_windows)
    # Restart the whole affected run. A bad, bound-limited ordinary fit may
    # already have pulled several of the neighboring heights away from the line.
    initial_z = np.clip(fitter.initial[indices] + prediction, -trial_windows, trial_windows)
    current = fitter.initial.copy()
    current[fitter.parameter_indices] = deltas[fitter.slots]
    start = current.copy()
    start[indices[active]] = initial_z[active]
    original_frozen = fitter.frozen
    # Compare disconnected runs independently, with any common astigmatism
    # held at the ordinary optimum until the winning starts are assembled.
    components = fitter.constraint_components()
    shared = np.bincount(fitter.parameter_indices) > 1
    frozen = np.ones_like(start, dtype=bool)
    frozen[fitter.mapping[fitter.slots & active[:, None]]] = False
    frozen |= shared
    if original_frozen is not None:
        frozen |= original_frozen
        start[frozen] = current[frozen]
    fitter.frozen = frozen
    fitter.bounds[indices[active]] = trial_windows[active]
    try:
        alternative = fitter.optimize(start)
        gain = fitter.component_improvement(deltas, alternative, components)
        selected = active & (np.isfinite(gain) & (gain > 0))[components]
        if not selected.any():
            return deltas, windows, prediction, selected
        result = np.where(selected[:, None], alternative, deltas)
        limits = np.where(selected, trial_windows, original_bounds)
        if shared.any():
            # Reoptimize the common astigmatism together with the chosen runs.
            fitter.bounds[indices] = limits
            frozen[:] = True
            frozen[fitter.mapping[fitter.slots & selected[:, None]]] = False
            if original_frozen is not None:
                frozen |= original_frozen
            start[fitter.parameter_indices] = result[fitter.slots]
            result = fitter.optimize(start)
        return result, limits, prediction, selected
    finally:
        fitter.bounds[indices] = original_bounds
        fitter.frozen = original_frozen


@_no_grad
def fit_ctf(data, baseline, *, defocus_scope, astigmatism_scope, defocus_range_A,
            defocus_step_A, astigmatism_range_A, astigmatism_prior_A, edges=None,
            spatial_prior_A=0, spatial_target=None, subparticle_edges=None, subparticle_prior_A=0,
            filament_curvature=None, defocus_max_range_A=None, filament_start=None):
    """Fit bounded offsets from each input CTF, using only training frequencies.

    The data term is the explained weighted Fourier power after fitting a
    nonnegative image gain for each particle. It corresponds to the weighted
    least-squares objective up to a constant. The input weights should put
    residuals in noise units for the Gaussian prior scales in Å. The spatial
    prior penalizes differences in the fitted mean defocus after detrending,
    with the edge weights scaling the corresponding Gaussian precisions.
    The subparticle prior penalizes differences in sibling corrections, preserving
    incoming defocus differences. Its pairwise penalty is invariant to a common
    correction across siblings, so any group-wide offset must come from the
    image data or connected spatial neighbors. Filament curvature penalizes
    changes in slope of the final mean defocus along the ordered segment trace.
    Adaptive widening tests the same trial in two disjoint training-shell sets.
    An optional filament start also tests a local geometric prediction against
    the ordinary joint fit. Both routes respect a supplied maximum range.
    """
    import numpy as np
    import torch
    from scipy import sparse

    baseline = np.asarray(baseline, dtype=float)
    bounds = np.array([defocus_range_A, astigmatism_range_A, astigmatism_range_A], dtype=float)
    scopes = (defocus_scope, astigmatism_scope, astigmatism_scope)
    target = spatial_target
    if target is None and baseline.ndim == 2 and baseline.shape[1] == 3:
        target = baseline[:, 0]
    target = None if target is None else np.asarray(target, dtype=float)
    _check_inputs(data, baseline, scopes, bounds, defocus_step_A, astigmatism_prior_A,
                  spatial_prior_A, target, subparticle_prior_A)
    adaptive = defocus_max_range_A is not None
    if adaptive and (not np.isfinite(defocus_max_range_A) or defocus_max_range_A < defocus_range_A or
                     (defocus_scope != "fixed" and defocus_range_A == 0)):
        raise ValueError("Adaptive defocus requires a finite cap no smaller than the positive starting range")
    edges = _validated_edges(edges, len(baseline), "Spatial")
    if isinstance(subparticle_edges, SiblingGroups):
        if subparticle_edges.row_count != len(baseline):
            raise ValueError("Subparticle family row count differs from the input particles")
    else:
        subparticle_edges = _validated_edges(subparticle_edges, len(baseline), "Subparticle")
    if filament_curvature is not None and (
        not sparse.issparse(filament_curvature) or filament_curvature.shape[1] != len(baseline)
        or not np.isfinite(filament_curvature.data).all()
    ):
        raise ValueError("The filament bending operator must be a finite sparse matrix over particle rows")
    if filament_start is not None and (
        defocus_scope != "particle" or defocus_range_A <= 0 or filament_curvature is None or not filament_curvature.nnz
        or any(v.shape != (len(baseline),) for v in (filament_start.correction_A, filament_start.run_label,
                                                      filament_start.site_label))
        or not np.isfinite(filament_start.correction_A).all()
    ):
        raise ValueError("Filament starts require matching particle defocus and curvature data")
    training = _FourierFit(data, False)
    initial = np.zeros_like(baseline)
    train_before = training.correlations(initial)
    selected_scopes = tuple(scope if bound > 0 else "fixed" for scope, bound in zip(scopes, bounds))
    windows = None
    filament_start_A, filament_selected_rows = None, None
    if adaptive:
        windows = np.full(len(baseline), defocus_range_A if selected_scopes[0] != "fixed" else 0., dtype=float)
    expand = adaptive and selected_scopes[0] != "fixed" and defocus_max_range_A > defocus_range_A
    if expand and (data.shell_index is None or data.shell_index.shape != data.validation.shape):
        raise ValueError("Adaptive defocus requires one shell index per Fourier coefficient")
    step = np.array([defocus_step_A, max(10, astigmatism_range_A / 4), max(10, astigmatism_range_A / 4)])

    deltas = initial
    shared_deltas = initial[0].copy()
    isolated = None
    if selected_scopes != ("fixed", "fixed", "fixed") and torch.any(training.image_power > 0).item():
        shared_scopes = tuple("micrograph" if scope != "fixed" else "fixed" for scope in selected_scopes)
        if shared_scopes[0] != "fixed":
            offsets = np.arange(defocus_step_A, defocus_range_A, defocus_step_A)
            offsets = np.append(offsets, defocus_range_A)
            candidates = np.concatenate(([0.0], np.column_stack((-offsets, offsets)).ravel()))
            grid_scores = training.defocus_grid(initial, candidates)
            initial[:, 0] = candidates[np.argmax(grid_scores.sum(axis=1, dtype=float))]
        fitter = _ParameterFit(training, shared_scopes, bounds, step, initial, 0)
        deltas = fitter.optimize()
        shared_deltas = deltas[0].copy()

        if "particle" in selected_scopes:
            fitter = _ParameterFit(training, selected_scopes, bounds, step, deltas,
                                   astigmatism_prior_A, edges, spatial_prior_A, target,
                                   subparticle_edges=subparticle_edges, subparticle_prior_A=subparticle_prior_A,
                                   filament_curvature=filament_curvature, filament_heights=baseline[:, 0])
            particle_defocus = selected_scopes[0] == "particle"
            shared_prior = expand and selected_scopes[1] == "particle" and astigmatism_prior_A > 0
            sibling_graph = subparticle_prior_A > 0 and subparticle_edges is not None and (
                isinstance(subparticle_edges, SiblingGroups) or len(subparticle_edges[0]) > 0)
            if sibling_graph and fitter.coupled and "micrograph" not in selected_scopes and not shared_prior:
                independent = fitter.constraint_diagonal == 0
                if independent.any():
                    # The coupled line search can otherwise change an independent
                    # row merely by changing which step the linked rows accept.
                    isolated = independent
                    free_fit = _ParameterFit(training, selected_scopes, bounds, step, deltas, astigmatism_prior_A)
                    free_deltas = _fit_particle_parameters(free_fit, deltas, candidates, particle_defocus)
                    fitter.freeze_rows(isolated, free_deltas)
            deltas = _fit_particle_parameters(fitter, deltas, candidates if particle_defocus else None, particle_defocus)
            if isolated is not None:
                deltas[isolated] = free_deltas[isolated]

        if expand:
            proposed, windows = _adaptive_defocus_candidates(
                data, deltas, defocus_range_A, defocus_max_range_A, defocus_step_A,
                shared=selected_scopes[0] == "micrograph")
            if isolated is not None:
                unlinked, unlinked_windows = _adaptive_defocus_candidates(
                    data, free_deltas, defocus_range_A, defocus_max_range_A, defocus_step_A, shared=False)
                if np.any(unlinked_windows > defocus_range_A):
                    free_deltas = _polish_adaptive_defocus(free_fit, free_deltas, unlinked, unlinked_windows, shared_deltas)
                windows[isolated] = unlinked_windows[isolated]
                deltas[isolated] = free_deltas[isolated]
                proposed[isolated] = free_deltas[isolated, 0]
            if np.any(windows > defocus_range_A):
                deltas = _polish_adaptive_defocus(fitter, deltas, proposed, windows, shared_deltas)
        if filament_start is not None:
            deltas, windows, filament_start_A, filament_selected_rows = _try_filament_start(
                fitter, deltas, windows, filament_start, defocus_range_A, defocus_max_range_A)
        if isolated is not None:
            deltas[isolated] = free_deltas[isolated]
            del free_fit
        train_after = training.correlations(deltas)
        supported = train_after > 0  # The profiled gain is zero for nonpositive or undefined correlations.
        if "particle" in selected_scopes and not supported.all():
            # The shared starting point is not evidence for an independent particle.
            # Retain only offsets supported by its data or a requested restraint.
            if selected_scopes[0] == "particle":
                rows = fitter.unsupported_rows(supported) if fitter.coupled else ~supported
                deltas[rows, 0] = 0
            if selected_scopes[1] == "particle":
                deltas[~supported, 1:] = shared_deltas[1:] if astigmatism_prior_A > 0 else 0
            train_after = training.correlations(deltas)
        del fitter
    else:
        train_after = train_before.copy()

    del training
    validation = _FourierFit(data, True)
    return FitResult(
        deltas,
        train_before,
        train_after,
        validation.correlations(np.zeros_like(baseline)),
        validation.correlations(deltas),
        shared_deltas,
        windows,
        filament_start_A,
        bool(filament_selected_rows is not None and filament_selected_rows.any()),
        filament_selected_rows,
    )


# Reference mask depth


def _mask_moments(volume, pixel_A):
    """Integrate soft-mask mass and moments in voxel-center XYZ coordinates, one plane at a time."""
    import numpy as np

    nz, ny, nx = volume.shape
    # ifftshift places the Fourier model's real-space origin at index length // 2.
    x = (np.arange(nx) - nx // 2) * pixel_A
    y = (np.arange(ny) - ny // 2) * pixel_A
    x2, y2 = x*x, y*y
    first = np.zeros(3)
    second = np.zeros((3, 3))
    total = 0.
    for iz in range(nz):
        plane = np.asarray(volume[iz], dtype=np.float64)
        if not np.isfinite(plane).all() or np.any(plane < 0):
            raise ValueError("Automatic sibling-width calibration requires finite, nonnegative mask weights")
        mass_x, mass_y = plane.sum(axis=0), plane.sum(axis=1)
        mass = mass_y.sum()
        z = (iz - nz//2) * pixel_A
        mx, my = mass_x @ x, mass_y @ y
        xx, yy = mass_x @ x2, mass_y @ y2
        xy = y @ np.einsum("ij,j->i", plane, x)
        first += (mx, my, mass*z)
        second += ((xx, xy, mx*z), (xy, yy, my*z), (mx*z, my*z, mass*z*z))
        total += mass
    if total <= 0:
        raise ValueError("Automatic sibling-width calibration requires a mask with positive support")
    center = first / total
    covariance = second / total - np.outer(center, center)
    principal = np.sqrt(np.maximum(0., np.linalg.eigvalsh(covariance)))
    return dict(weighted_volume_A3=float(total * pixel_A**3), centroid_xyz_A=center.tolist(),
                covariance_xyz_A2=covariance.tolist(), principal_rms_A=principal.tolist(),
                isotropic_rms_depth_A=float(np.sqrt(np.mean(principal**2))))


def sibling_width_grid(mask_path, pixel_size_A, defocus_range_A):
    """Return the off/positive candidate widths in Å and their geometric provenance.

    For unit beam direction n, the RMS mask depth is sqrt(n.T @ covariance @ n).
    The grid scale sqrt(trace(covariance) / 3) averages the variance across directions.
    Width selection still requires image evidence. Without a mask, a quarter of the
    user-specified defocus half-range sets the candidate scale.
    """
    import numpy as np

    pixel = float(pixel_size_A)
    window = float(defocus_range_A)
    if not np.isfinite((pixel, window)).all() or min(pixel, window) <= 0:
        raise ValueError("Pixel size and starting defocus half-width must be finite and positive")
    if mask_path is None:
        scale = window / 4.
        details = dict(source="defocus_range", weighted_volume_A3=None, centroid_xyz_A=None,
                       covariance_xyz_A2=None, principal_rms_A=None, isotropic_rms_depth_A=None)
    else:
        import mrcfile

        with mrcfile.mmap(mask_path, mode="r", permissive=True) as mrc:
            if mrc.data is None or mrc.data.ndim != 3 or min(mrc.data.shape) < 6:
                raise ValueError(f"Expected a three-dimensional reference MRC at {mask_path}.")
            axes = tuple(int(getattr(mrc.header, field)) for field in ("mapc", "mapr", "maps"))
            if axes not in ((1, 2, 3), (0, 0, 0)):
                raise ValueError(f"Expected X/Y/Z MRC axis order at {mask_path}, got {axes}.")
            for axis in ("x", "y", "z"):
                header_pixel = float(getattr(mrc.voxel_size, axis))
                if header_pixel > 0 and not math.isclose(header_pixel, pixel, rel_tol=0.002):
                    raise ValueError(f"MRC pixel size at {mask_path} differs from the reference metadata.")
            details = _mask_moments(mrc.data, pixel)
        scale = details["isotropic_rms_depth_A"]
        # A single occupied voxel has zero center-to-center depth. Its physical width
        # supplies a finite floor for the grid while the reported covariance stays exact.
        if scale <= 0:
            scale = pixel / math.sqrt(12.)
            details["source"] = "single_voxel"
        else:
            details["source"] = "mask"
    details["scale_A"] = scale
    widths = (0.,) + tuple(scale * factor for factor in (.125, .25, .5, 1., 2., 4., 8.))
    return widths, details


# Symmetry-sibling width calibration


def sibling_width_scores(data, baseline, options, columns, widths, *, unrestrained_options=None):
    """Mean two-fold predictive correlation gain per family on one micrograph."""
    import numpy as np
    import torch

    families = sibling_family_rows(columns)
    train = ~data.validation
    shells, shell = torch.unique(data.shell_index[train], sorted=True, return_inverse=True)
    if not len(families) or len(shells) < 4:
        return np.zeros(len(widths)), 0
    arrays = {name: getattr(data, name)[..., train] for name in
              ("phase", "basis", "cross", "power", "image_power", "shell_index")}
    scores = np.zeros((len(widths), len(baseline)))
    for fold in (0, 1):
        subset = FitData(**arrays, validation=(shell % 2 == fold))
        for i, width in enumerate(widths):
            settings = dict(options, subparticle_prior_A=float(width))
            if not width and unrestrained_options:
                settings.update(unrestrained_options)
            fit = fit_ctf(subset, baseline, **settings)
            scores[i] += .5 * (fit.validation_after - fit.validation_before)
    # Copies of the same parent can be projections of the very same raw image.
    # A large family contributes one vote, and each trial sees the same rows.
    valid = np.isfinite(scores).all(axis=0)
    family_score = np.zeros(len(widths))
    observed = 0
    for rows in families:
        usable = rows[valid[rows]]
        if len(usable) >= 2:
            family_score += scores[:, usable].mean(axis=1)
            observed += 1
    return family_score / max(1, observed), observed


def select_sibling_width(widths, exposure_scores):
    """Prefer the weakest candidate within one paired exposure SE of the best."""
    import numpy as np

    widths = np.asarray(widths, dtype=float)
    if widths.ndim != 1 or np.count_nonzero(widths == 0.) != 1 or np.any(widths < 0.) or not np.isfinite(widths).all():
        raise ValueError("Expected nonnegative candidate widths including one unrestrained fit (0)")
    off = int(np.flatnonzero(widths == 0.)[0])
    scores = np.asarray(exposure_scores, dtype=float).reshape(-1, len(widths))
    if not np.isfinite(scores).all():
        raise ValueError("Sibling calibration requires finite paired scores")
    means = scores.mean(axis=0) if len(scores) else np.zeros(len(widths))
    if len(scores) < 2:
        return off, means, np.full(len(widths), np.nan)
    best = int(np.argmax(means))
    difference = scores[:, best, None] - scores
    errors = np.std(difference, axis=0, ddof=1) / np.sqrt(len(scores))
    eligible = means[best] - means <= errors + 8 * np.finfo(float).eps
    looseness = np.where(widths == 0., np.inf, widths)
    return int(np.argmax(np.where(eligible, looseness, -np.inf))), means, errors


# Compact contaminant replacement


_PEAK_Z = 10.0
_SUPPORT_Z = 4.5
_CORE_PAD_A = 5.0
_TAPER_A = 9.0
_ANNULUS_A = 32.0
_MAX_FRACTION = 0.02
_MAX_OBJECTS = 2


def _compact_components(image, pixel_size_A):
    import numpy as np
    from scipy import ndimage

    factor = max(1, round(3.5 / pixel_size_A))
    h, w = (size // factor for size in image.shape)
    if min(h, w) < 12:
        return []
    reduced = image[:h * factor, :w * factor].reshape(h, factor, w, factor).mean(axis=(1, 3))
    spacing = pixel_size_A * factor
    narrow = ndimage.gaussian_filter(reduced, 7.0 / spacing)
    band = narrow - ndimage.gaussian_filter(reduced, 36.0 / spacing)
    median = np.median(band)
    scale = 1.4826 * np.median(np.abs(band - median))
    if scale <= np.finfo(image.dtype).eps * max(1.0, abs(float(median))):
        return []
    score = (band - median) / scale
    components = []
    for sign in (-1, 1):
        labels, _ = ndimage.label(sign * score >= _SUPPORT_Z)
        for identifier, slices in enumerate(ndimage.find_objects(labels), 1):
            if slices is None:
                continue
            support = labels[slices] == identifier
            n = int(support.sum())
            area = n * spacing**2
            height, width = support.shape
            if (not 70.0 <= area <= 5500.0 or max(height, width) * spacing > 115.0
                    or max(height, width) > 2.5 * min(height, width) or n < 0.45 * support.size):
                continue
            score_in_support = sign * score[slices][support]
            peak = float(score_in_support.max())
            if peak < _PEAK_Z:
                continue
            center = np.average(np.column_stack(np.nonzero(support)), axis=0, weights=score_in_support)
            origin = np.array([item.start for item in slices]) * factor
            center = origin + (center + 0.5) * factor - 0.5
            full_core = np.repeat(np.repeat(support, factor, axis=0), factor, axis=1)
            components.append((peak, origin, full_core, center, math.sqrt(area / math.pi)))
    return sorted(components, key=lambda component: component[0], reverse=True)


def _patch_geometry(image_shape, origin, core, pixel_size_A):
    import numpy as np
    from scipy import ndimage

    outer_A = _CORE_PAD_A + _TAPER_A
    padding = math.ceil((outer_A + _ANNULUS_A) / pixel_size_A)
    starts = np.maximum(0, origin - padding)
    ends = np.minimum(image_shape, origin + np.asarray(core.shape) + padding)
    slices = tuple(slice(int(a), int(b)) for a, b in zip(starts, ends))
    local = np.zeros(tuple(ends - starts), dtype=bool)
    core_box = tuple(slice(int(offset), int(offset + size)) for offset, size in zip(origin - starts, core.shape))
    local[core_box] = core
    distance = ndimage.distance_transform_edt(~local, sampling=pixel_size_A)
    blend = np.zeros_like(distance, dtype=np.float32)
    blend[distance <= _CORE_PAD_A] = 1
    taper = (distance > _CORE_PAD_A) & (distance < outer_A)
    blend[taper] = 0.5 * (1 + np.cos(np.pi * (distance[taper] - _CORE_PAD_A) / _TAPER_A))
    annulus = (distance >= outer_A + 4.0) & (distance <= outer_A + _ANNULUS_A)
    return slices, blend, annulus


def _axis_correlation(residual, donor, axis):
    import numpy as np

    first, second = ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))
    if axis == 1:
        first, second = first[::-1], second[::-1]
    adjacent = donor[first] & donor[second]
    if np.count_nonzero(adjacent) < 16:
        return 0.0
    a, b = residual[first][adjacent], residual[second][adjacent]
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip((a @ b) / denominator, -0.8, 0.8)) if denominator > 0 else 0.0


def _matched_noise(patch, donor, blend, uid, center):
    import numpy as np
    from scipy import fft

    values = patch[donor]
    if values.size < 64:
        return None
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    if not math.isfinite(scale) or scale <= np.finfo(patch.dtype).eps * max(1.0, abs(median)):
        return None
    residual = np.clip((patch - median) / scale, -3.5, 3.5)
    rho_y, rho_x = (_axis_correlation(residual, donor, axis) for axis in (0, 1))
    y, x = (int(round(point)) for point in center)
    rng = np.random.default_rng(np.random.SeedSequence([uid & 0xFFFFFFFF, uid >> 32, y, x]))
    noise = rng.standard_normal(patch.shape, dtype=np.float32)

    def colored_power(frequency, rho):
        return (1 - rho**2) / (1 + rho**2 - 2 * rho * np.cos(2 * np.pi * frequency))

    fy = colored_power(fft.fftfreq(patch.shape[0]), rho_y)
    fx = colored_power(fft.rfftfreq(patch.shape[1]), rho_x)
    spectrum = fft.rfft2(noise)
    spectrum *= np.sqrt(fy[:, None] * fx[None, :]).astype(np.float32)
    noise = fft.irfft2(spectrum, s=patch.shape)
    active = blend > 0
    weights = blend[active].astype(float)
    centered = noise[active].astype(float)
    centered -= np.average(centered, weights=weights)
    width = np.sqrt(np.average(centered**2, weights=weights))
    if not math.isfinite(width) or width <= 0:
        return None
    return median + scale * centered / width


def _replace_image(image, output, pixel_size_A, uid, protected):
    import numpy as np

    diagnostics = dict(pixels=0, fraction=0.0, centers_xy=[], radii_A=[], peak_z=[], target_overlap_possible=False,
                       rejected_edge=0, rejected_protected=0, rejected_background=0, rejected_budget=0)
    changed = np.zeros(image.shape, dtype=bool)
    edge = max(math.ceil(16.0 / pixel_size_A), math.ceil(0.06 * min(image.shape)))
    limit = math.floor(_MAX_FRACTION * image.size)
    for peak, origin, core, center, radius in _compact_components(image, pixel_size_A):
        slices, blend, annulus = _patch_geometry(image.shape, origin, core, pixel_size_A)
        active = blend > 0
        y, x = np.nonzero(active)
        touches_edge = (
            y.min() + slices[0].start < edge or y.max() + slices[0].start >= image.shape[0] - edge
            or x.min() + slices[1].start < edge or x.max() + slices[1].start >= image.shape[1] - edge
        )
        if touches_edge:
            diagnostics["rejected_edge"] += 1
            continue
        if protected is not None and np.any(protected[slices] & active):
            diagnostics["rejected_protected"] += 1
            continue
        region_pixels = len(y)
        if region_pixels + diagnostics["pixels"] > limit or np.any(changed[slices] & active):
            diagnostics["rejected_budget"] += 1
            continue
        donor = annulus & ~changed[slices]
        if protected is not None:
            donor &= ~protected[slices]
        native_patch = image[slices]
        replacement = _matched_noise(native_patch, donor, blend, uid, center)
        if replacement is None:
            diagnostics["rejected_background"] += 1
            continue
        weight = blend[active]
        output[slices][active] = native_patch[active] * (1 - weight) + replacement * weight
        changed[slices][active] = True
        diagnostics["pixels"] += region_pixels
        diagnostics["centers_xy"].append([float(center[1]), float(center[0])])
        diagnostics["radii_A"].append(radius)
        diagnostics["peak_z"].append(peak)
        if len(diagnostics["radii_A"]) == _MAX_OBJECTS:
            break
    diagnostics["fraction"] = diagnostics["pixels"] / image.size
    diagnostics["target_overlap_possible"] = protected is None and diagnostics["pixels"] > 0
    return diagnostics


def replace_compact_contaminants(images, pixel_size_A, particle_uids, *, protected=None):
    """Return candidate images, changed rows, and per-particle diagnostics.

    Images have shape (B, Y, X) and pixel_size_A is a positive scalar. Each
    unsigned particle UID seeds deterministic local noise. A Boolean protected
    mask of shape (Y, X) or (B, Y, X) excludes overlapping tapered regions.

    Without protection, a replacement can remove experimental target signal.
    The replacement does not reconstruct target density. Use these images
    temporarily for a candidate fit and compare the metadata on independent
    original-image data. This function leaves the input array intact.
    """
    import numpy as np

    images = np.asarray(images)
    if images.ndim != 3 or min(images.shape[1:]) < 8 or images.dtype.kind not in "fiu" or not np.isfinite(images).all():
        raise ValueError("Expected finite real images of shape (B, Y, X), with Y and X at least 8")
    if np.ndim(pixel_size_A) != 0 or not math.isfinite(pixel_size_A) or pixel_size_A <= 0:
        raise ValueError("pixel_size_A must be a finite positive scalar")
    try:
        uids = [operator.index(uid) for uid in particle_uids]
    except TypeError as error:
        raise ValueError("Provide one unsigned integer particle UID per image") from error
    if len(uids) != len(images) or any(uid < 0 or uid >= 2**64 for uid in uids):
        raise ValueError("Provide one unsigned 64-bit particle UID per image")
    if protected is None:
        masks = [None] * len(images)
    else:
        protected = np.asarray(protected)
        if protected.dtype != np.bool_ or protected.shape not in (images.shape[1:], images.shape):
            raise ValueError("protected must be a Boolean mask of shape (Y, X) or (B, Y, X)")
        masks = np.broadcast_to(protected, images.shape)
    source = images.astype(np.result_type(images.dtype, np.float32), copy=False)
    candidates = source.copy()
    diagnostics = [_replace_image(image, output, float(pixel_size_A), uid, mask)
                   for image, output, uid, mask in zip(source, candidates, uids, masks)]
    changed = np.fromiter((row["pixels"] > 0 for row in diagnostics), dtype=bool, count=len(source))
    return candidates, changed, diagnostics


# Conditional refitting of poor particle matches


AUDIT_FIELDS = ("uid", "micrograph_uid", "accepted", "replaced_pixels", "replaced_fraction", "peak_z",
                "first_d_A", "first_a_A", "first_b_A", "trial_d_A", "trial_a_A", "trial_b_A",
                "decision_input", "decision_first", "decision_trial", "assessment_first", "assessment_trial")


def decision_and_assessment(data):
    """Split the original withheld shells; keep both Ewald channels of a shell together."""
    import torch

    shells = torch.unique(data.shell_index[data.validation], sorted=True)
    if len(shells) < 4:
        return None, data.validation
    decision = data.validation & torch.isin(data.shell_index, shells[::2])
    return decision, data.validation & ~decision


def weak_fit_rows(fit, options):
    """Detect search-limit hits or unusually low signed training correlation within an exposure."""
    import numpy as np

    scores = np.asarray(fit.train_after)
    weak = ~np.isfinite(scores) | (scores <= 0)
    finite = scores[np.isfinite(scores)]
    if len(finite) >= 8:
        median = np.median(finite)
        mad = np.median(np.abs(finite - median))
        if mad > 0:
            weak |= scores < median - 2.5 * 1.4826 * mad
    if options["defocus_scope"] == "particle":
        windows = getattr(fit, "defocus_window_A", None)
        weak |= np.abs(fit.deltas[:, 0]) >= .98 * (options["defocus_range_A"] if windows is None else windows)
    if options["astigmatism_scope"] == "particle":
        weak |= np.any(np.abs(fit.deltas[:, 1:]) >= .98 * options["astigmatism_range_A"], axis=1)
    return np.flatnonzero(weak)


def withhold_image_frequencies(images, indices):
    """Remove reserved observations before any real-space detection or interpolation."""
    from scipy import fft

    spectrum = fft.rfft2(images, axes=(-2, -1))
    spectrum.reshape(len(images), -1)[:, indices] = 0
    return fft.irfft2(spectrum, s=images.shape[-2:], axes=(-2, -1))


def compact_example(before, after, info, uid, accepted, pixel):
    import numpy as np

    from scipy.ndimage import gaussian_filter

    # Bin the context image with antialiasing. Zoom uses the same physical display
    # filter and contrast range on both sides of the candidate region.
    height, width = before.shape
    stride = max(1, (max(height, width) + 383) // 384)
    center = (info.get("centers_xy") or [(width / 2, height / 2)])[0]
    radius = (info.get("radii_A") or [20.])[0]
    half = max(12, int(np.ceil((radius + 40.) / pixel)))
    x, y = map(round, center)
    x0, x1 = max(0, x - half), min(width, x + half + 1)
    y0, y1 = max(0, y - half), min(height, y + half + 1)
    region = np.s_[y0:y1, x0:x1]
    smooth = max(.5, 2.5 / pixel)
    return dict(uid=uid, accepted=accepted, fraction=info["fraction"], pixel=pixel,
                context=gaussian_filter(before, max(smooth, stride / 2))[::stride, ::stride].copy(),
                rectangle=(x0 / stride, y0 / stride, (x1 - x0) / stride, (y1 - y0) / stride),
                before=gaussian_filter(before[region], smooth), after=gaussian_filter(after[region], smooth),
                difference=np.abs(before[region] - after[region]))


class _ConditionalSiblingRestraint:
    """Maintain family sums as row-conditional compact-object retries are accepted."""

    def __init__(self, groups, defocus, width):
        import numpy as np

        self.defocus = defocus
        self.membership = np.full(groups.row_count, -1, dtype=np.intp)
        self.membership[groups.rows] = groups.family
        self.other_counts = groups.sizes - 1
        self.sums = np.add.reduceat(defocus[groups.rows], groups.starts)
        self.precision = 1. / width**2

    def terms(self, row):
        family = self.membership[row]
        if family < 0:
            return 0., 0.
        current = self.defocus[row]
        target = (self.sums[family] - current) / self.other_counts[family]
        return self.precision, self.precision * (current - target)

    def update(self, row, change):
        family = self.membership[row]
        if family >= 0:
            self.sums[family] += change


def retry_compact_particles(model, reader, data, columns, baseline, fit, options, decision, *, batch_size, examples,
                            audit=None, withheld_indices=None):
    import numpy as np

    shifts = fit.deltas.copy()
    stats = dict(compact_inspected=0, compact_retried=0, compact_accepted=0, compact_replaced_pixels=0)
    if decision is None or "particle" not in (options["defocus_scope"], options["astigmatism_scope"]):
        return shifts, stats
    failed = weak_fit_rows(fit, options)
    stats["compact_inspected"] = len(failed)
    if not len(failed):
        return shifts, stats
    pixel = float(columns["blob/psize_A"][0])
    shape = tuple(map(int, columns["blob/shape"][0]))
    if withheld_indices is None:
        grid = model._grid(shape, pixel)
        withheld_indices = grid[0][grid[5]].cpu().numpy()
    restraints, constants = [], []
    siblings = None
    if options["defocus_scope"] == "particle":
        target = options["spatial_target"]
        restraints, constants = defocus_restraints(
            len(shifts), options["edges"], options["spatial_prior_A"], baseline[:, 0] if target is None else target,
            options["subparticle_edges"], options["subparticle_prior_A"], options["filament_curvature"], baseline[:, 0])
        if isinstance(options["subparticle_edges"], SiblingGroups) and options["subparticle_prior_A"] > 0:
            siblings = _ConditionalSiblingRestraint(options["subparticle_edges"], shifts[:, 0], options["subparticle_prior_A"])
    scoring = replace(data, assessment=decision)
    # Stable order preserves sequential conditional fits, even if the input rows are shuffled.
    failed = failed[np.argsort(columns["uid"][failed], kind="stable")]
    for offset in range(0, len(failed), batch_size):
        part = failed[offset:offset + batch_size]
        batch = {k: v[part] for k, v in columns.items()}
        original = reader.read(batch)
        training = withhold_image_frequencies(original, withheld_indices)
        candidates, changed, info = replace_compact_contaminants(training, pixel, batch["uid"])
        for local in np.flatnonzero(changed):
            row = part[local]
            stats["compact_retried"] += 1
            stats["compact_replaced_pixels"] += int(info[local]["pixels"])
            single = {k: v[local:local + 1] for k, v in batch.items()}
            repaired = model.prepare(candidates[local:local + 1], single, radial_noise_override=data.radial_noise[row:row + 1])
            precision, gradient = siblings.terms(row) if siblings is not None else (0., 0.)
            for matrix, constant in zip(restraints, constants):
                column = matrix[:, row]
                precision += column.multiply(column).sum()
                gradient += float((column.T @ (matrix @ shifts[:, 0] + constant)).item())
            target = shifts[row, 0] - gradient / precision if precision else 0.
            windows = getattr(fit, "defocus_window_A", None)
            retry_options = options if windows is None else dict(options, defocus_range_A=float(windows[row]))
            candidate = fit_retry_row(repaired, shifts[row], fit.shared_deltas, retry_options, precision, target)
            decision_fit = _FourierFit(scoring, True, rows=[int(row)])
            score1 = decision_fit.correlations(shifts[row:row + 1])[0]
            score0 = decision_fit.correlations(np.zeros((1, 3)))[0]
            score2 = decision_fit.correlations(candidate[None, :])[0]
            accepted = bool(np.isfinite(defocus_polar((baseline[row] + candidate)[None, :])).all()
                            and score2 > max(score0, score1) + 1e-7
                            and np.isfinite([score0, score1, score2]).all())
            if audit is not None:
                assessment_fit = _FourierFit(data, True, rows=[int(row)])
                audit.writerow((int(single["uid"][0]), int(single["location/micrograph_uid"][0]), int(accepted),
                                info[local]["pixels"], info[local]["fraction"], max(info[local]["peak_z"]),
                                *shifts[row], *candidate, score0, score1, score2, fit.validation_after[row],
                                assessment_fit.correlations(candidate[None, :])[0]))
            if accepted:
                if siblings is not None:
                    siblings.update(row, candidate[0] - shifts[row, 0])
                shifts[row] = candidate
                stats["compact_accepted"] += 1
            if examples is not None and (not examples or (len(examples) < 3 and
                    (accepted not in [item["accepted"] for item in examples] or len(examples) == 1))):
                examples.append(compact_example(training[local], candidates[local], info[local],
                                                int(single["uid"][0]), accepted, pixel))
    return shifts, stats


# Dataset-wide anisotropic magnification


_STEP_PERCENT = 0.025
_BOOTSTRAP = 1500


def _deviations(values, n):
    import numpy as np

    if values is None:
        return np.zeros((n, 4), dtype=np.float32)
    a = np.asarray(values)
    if a.shape in ((4,), (2, 2)):
        a = np.broadcast_to(a.reshape(1, 4), (n, 4))
    if a.shape == (n, 2, 2):
        a = a.reshape(n, 4)
    if a.shape != (n, 4) or not np.isfinite(a).all():
        raise ValueError("ctf/anisomag must contain a finite native four-component matrix per row")
    return a


def rebase_defocus(columns, native_delta4):
    """Preserve detector-space quadratic phase, returning three new row-aligned CTF arrays.

    Native Fourier coordinates are M q. CryoSPARC transfers defocus by
    Dnew = (Mold inv(Mnew)).T Dold (Mold inv(Mnew)), including when a trial
    is evaluated from an already corrected input. Unchanged matrices retain
    the exact incoming df1, df2 and angle representation.
    """
    import numpy as np

    n = len(columns[CTF_FIELDS[0]])
    old = _deviations(columns.get("ctf/anisomag"), n)
    new = _deviations(native_delta4, n)
    result = {k: np.array(columns[k], dtype=np.float64, copy=True) for k in CTF_FIELDS}
    for first in range(0, n, 65536):
        block = slice(first, first + 65536)
        changed = first + np.flatnonzero(np.any(old[block] != new[block], axis=1))
        if not len(changed):
            continue
        mo = np.eye(2) + old[changed].reshape(-1, 2, 2)
        mn = np.eye(2) + new[changed].reshape(-1, 2, 2)
        if np.any(np.linalg.det(mn) <= 0) or np.any(np.linalg.det(mo) <= 0):
            raise ValueError("Anisotropic magnification requires positive, invertible native matrices")
        right = mo @ np.linalg.inv(mn)
        mean, cosine, sine = defocus_cartesian({k: result[k][changed] for k in CTF_FIELDS}).T
        d = np.stack((mean + cosine, sine, sine, mean - cosine), axis=-1).reshape(-1, 2, 2)
        d = right.transpose(0, 2, 1) @ d @ right
        v = np.column_stack(((d[:, 0, 0] + d[:, 1, 1]) / 2,
                             (d[:, 0, 0] - d[:, 1, 1]) / 2, d[:, 0, 1]))
        for key, values in zip(CTF_FIELDS, defocus_polar(v).T):
            result[key][changed] = values
    return result


def _polar(native):
    """Return area scale, polar rotation and two log-stretch components in percent."""
    import numpy as np

    m = np.eye(2) + np.asarray(native).reshape(-1, 2, 2)
    det = np.linalg.det(m)
    if not np.all(np.isfinite(m)) or np.any(det <= 0):
        raise ValueError("Incoming native anisomag matrices must have finite positive determinants")
    scale = np.sqrt(det)
    rot = np.arctan2(m[:, 1, 0] - m[:, 0, 1], m[:, 0, 0] + m[:, 1, 1])
    c, s = np.cos(rot), np.sin(rot)
    rot_inv = np.stack((c, s, -s, c), axis=1).reshape(-1, 2, 2)
    stretch = rot_inv @ m / scale[:, None, None]
    quadrupole = np.stack(((stretch[:, 0, 0] - stretch[:, 1, 1]) / 2,
                           (stretch[:, 0, 1] + stretch[:, 1, 0]) / 2), axis=1)
    r = np.linalg.norm(quadrupole, axis=1)
    log_factor = np.divide(np.arcsinh(r), r, out=np.ones_like(r), where=r > 0)
    return scale, rot, 100. * quadrupole * log_factor[:, None]


def _matrix(percent, scale, rotation):
    """C-order native deviations for s R exp([[a,b],[b,-a]]), a and b in percent."""
    import numpy as np

    v = np.asarray(percent, dtype=np.float64)
    a, b = (v / 100.).T
    radius = np.hypot(a, b)
    factor = np.divide(np.sinh(radius), radius, out=np.ones_like(radius), where=radius > 0)
    c0, x, y = np.cosh(radius), factor * a, factor * b
    c, s = scale * np.cos(rotation), scale * np.sin(rotation)
    native = np.stack((c*(c0+x)-s*y-1, c*y-s*(c0-x), s*(c0+x)+c*y, s*y+c*(c0-x)-1), axis=-1)
    return native.astype(np.float32)


def _geometry(incoming, n):
    import numpy as np

    if incoming is None:
        return 1., 0., np.zeros(2), np.zeros((1, 4)), np.array([n])
    matrices, counts = np.unique(_deviations(incoming, n), axis=0, return_counts=True)
    scales, rotations, params = _polar(matrices)
    scale = float(np.exp(np.average(np.log(scales), weights=counts)))
    mean_direction = np.average(np.exp(1j * rotations), weights=counts)
    if abs(mean_direction) < 1e-6:
        raise ValueError("Incoming polar rotations have no identifiable common circular mean")
    rotation = float(np.angle(mean_direction))
    return scale, rotation, np.average(params, axis=0, weights=counts), matrices, counts


def _choose(ids, groups, count, rng):
    """Random stratified sampling with a seat per group where feasible."""
    import numpy as np

    if count >= len(ids):
        return np.arange(len(ids))
    counts = np.bincount(groups)
    present = np.flatnonzero(counts)
    seats = np.zeros_like(counts)
    if count >= len(present):
        seats[present] = 1
    # Distribute remaining seats by largest remainder in O(G log G), including
    # on full-project runs with many groups and thousands of held-out micrographs.
    room = counts - seats
    quota = (count - seats.sum()) * room / room.sum()
    whole = np.floor(quota).astype(int)
    seats += whole
    residual = np.where(seats < counts, quota - whole, -np.inf)
    rank = np.lexsort((rng.random(len(counts)), -residual))
    seats[rank[:count - seats.sum()]] += 1
    perm = rng.permutation(len(ids))
    perm = perm[np.argsort(groups[perm], kind="stable")]
    within = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.sort(perm[within < seats[groups[perm]]])


def _sample(mic, exposure, limit, rng):
    import numpy as np

    ids, inverse = np.unique(mic, return_inverse=True)
    if exposure is None:
        group = np.zeros(len(ids), dtype=np.int64)
    else:
        _, group_id = np.unique(exposure, return_inverse=True)
        # A micrograph spanning several groups is sampled once in its largest stratum.
        pairs, counts = np.unique(np.stack((inverse, group_id), axis=1), axis=0, return_counts=True)
        ranked = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
        idx = ranked[np.r_[True, np.diff(pairs[ranked, 0]) != 0]]
        group = pairs[idx, 1]
    chosen = _choose(ids, group, limit or len(ids), rng)
    ids, group = ids[chosen], group[chosen]
    if len(ids) == 1:
        return ids, ids.copy()
    # Represent each multi-mic group in training and held-out data where possible.
    # Reserve one per group first, then draw the held-out set from the remainder.
    perm = rng.permutation(len(ids))
    _, first = np.unique(group[perm], return_index=True)
    eligible = np.setdiff1d(np.arange(len(ids)), perm[first])
    if not len(eligible):
        eligible = np.arange(len(ids))
    size = min(len(eligible), max(1, round(0.25 * len(ids))))
    held = eligible[_choose(ids[eligible], group[eligible], size, rng)]
    train = np.setdiff1d(np.arange(len(ids)), held)
    return ids[train], ids[held]


def _describe(params):
    import numpy as np

    a, b = np.asarray(params, dtype=float)
    r = np.hypot(a, b) / 100.
    return {"components_percent": [float(a), float(b)],
            "principal_stretch_percent": float(100*np.expm1(r)),
            "axis_ratio": float(np.exp(2*r)),
            "axis_degrees": float((np.rad2deg(np.arctan2(b, a))/2) % 180) if r > 0 else None}


def _bounded(v, bound):
    import numpy as np

    return v * min(1., bound / max(float(np.linalg.norm(v)), 1e-20))


def _predict(model, images, columns, native, observation=None):
    trial = columns
    if native is not None:
        trial = {**columns, **rebase_defocus(columns, native),
                 "ctf/anisomag": _deviations(native, len(images))}
    return model.prepare(images, trial, optical_prediction=True, reuse_observation=observation)


def _dot(x, y, w):
    return ((x.real * y.real + x.imag * y.imag) * w).sum(dim=1)


def _normal(model, images, columns, centers, scale, rotation, observation):
    import numpy as np

    import torch

    # Centers are either shared or separate for the two independently trained halves.
    halves = np.asarray(columns["alignments3D/split"]).reshape(-1)
    def native(p):
        v = _matrix(p, scale, rotation)
        return v[halves] if v.ndim == 2 else v

    pred = _predict(model, images, columns, native(centers), observation)
    di = []
    for move in np.eye(2) * _STEP_PERCENT:
        plus = _predict(model, images, columns, native(centers + move), pred).prediction
        minus = _predict(model, images, columns, native(centers - move), pred).prediction
        di.append((plus - minus) / (2*_STEP_PERCENT))
        del plus, minus
    w = pred.weights * (~pred.validation)
    p, obs = pred.prediction, pred.observed
    pp = _dot(p, p, w).clamp_min(1e-30)
    norm = (pp * _dot(obs, obs, w)).sqrt().clamp_min(1e-30)
    corr = (_dot(p, obs, w) / norm).clamp(-1., 1.)
    gain = corr.clamp_min(0.)
    proj = [_dot(x, p, w)/pp for x in di]
    grad = [gain * (_dot(x, obs, w)/norm - corr*a) for x, a in zip(di, proj)]
    hess = [gain.square() * (_dot(di[i], di[j], w)/pp - proj[i]*proj[j]) for i, j in ((0,0),(0,1),(1,1))]
    # Positive gain is profiled independently for each particle. The objective
    # maximizes half its squared normalized correlation over the training shells.
    info = torch.stack((*grad, *hess, 0.5*gain.square()), dim=1)
    stats = torch.stack([info[torch.as_tensor(halves == h, device=info.device)].sum(dim=0)
                         for h in range(2)]).double().cpu().numpy()
    return stats, pred


def _solve(stats, *, required=True):
    import numpy as np

    h = np.array([[stats[2], stats[3]], [stats[3], stats[4]]], dtype=float)
    if not np.isfinite(stats).all() or np.linalg.eigvalsh(h)[0] <= max(np.linalg.norm(h)*1e-8, 1e-14):
        if required:
            raise ValueError("The selected images do not identify two anisotropic magnification components")
        return None
    return np.linalg.solve(h, stats[:2])


def _train(model, train, batches, center, scale, rotation, bound, iterations, logger):
    import numpy as np

    import torch

    ids = {int(v): i for i, v in enumerate(train)}
    centers = np.repeat(_bounded(center, bound)[None], 3, axis=0)
    path = []
    best_objective = np.full(3, -np.inf)
    best_centers = centers.copy()
    best_table = None
    valid_half = [False, False]
    with torch.no_grad():
        for k in range(iterations + 1):
            table = np.zeros((len(ids), 2, 6))
            half_stats = np.zeros((2, 6))
            seen = set()
            for uid, images, columns in batches(train):
                idx = ids[int(uid)]
                seen.add(idx)
                full, obs = _normal(model, images, columns, centers[0], scale, rotation, None)
                table[idx] += full
                if np.array_equal(centers[0], centers[1]) and np.array_equal(centers[0], centers[2]):
                    part = full
                else:
                    part, _ = _normal(model, images, columns, centers[1:], scale, rotation, obs)
                half_stats += part
            if len(seen) != len(ids):
                raise ValueError("Anisotropic magnification training batches omitted selected micrographs")
            all_stats = table.sum(axis=(0,1))
            step = _solve(all_stats)
            half_steps = [_solve(s, required=False) for s in half_stats]
            objective = np.r_[all_stats[5], half_stats[:, 5]]
            improved = objective >= best_objective
            if improved[0]:
                best_table = table.sum(axis=1)
            for j in range(2):
                if improved[j+1]:
                    valid_half[j] = half_steps[j] is not None
            best_objective[improved] = objective[improved]
            best_centers[improved] = centers[improved]
            path.append(dict(iteration=k, components_percent=centers[0].tolist(),
                             objective_sum=float(all_stats[5]), suggested_step_percent=step.tolist(),
                             accepted=bool(improved[0])))
            if logger:
                logger(f"Anisotropic magnification iteration {k + 1}, log-stretch components "
                       f"{centers[0, 0]:+.4f}%, {centers[0, 1]:+.4f}%")
            if k == iterations:
                break
            previous = centers.copy()
            for j, update in enumerate([step, *half_steps]):
                if not improved[j]:
                    centers[j] = .5 * (centers[j] + best_centers[j])
                elif update is not None:
                    centers[j] = _bounded(centers[j] + _bounded(update, min(1., bound)), bound)
            if np.max(np.abs(previous - centers)) <= .0015:
                break
    return best_centers, best_table, valid_half, path

def _uncertainty(stats, center, bound, rng):
    """Micrograph-cluster pairs bootstrap of the profiled local normal equations."""
    import numpy as np

    base = {"method": "micrograph pairs bootstrap of final local Gauss-Newton equations",
            "joint_reference": "two-component finite-cluster Hotelling approximation",
            "micrographs": len(stats), "replicates": 0, "ci95_components_percent": None,
            "covariance_percent2": None, "axis_ci95_offsets_degrees": None, "joint_zero_p": None,
            "joint_zero_in_95_ellipse": None, "component_correlation": None,
            "ellipse95_mahalanobis2": None, "bootstrap_boundary_fraction": None, "axis_identified": False,
            "scope": "Approximate conditional sampling uncertainty across micrographs at fixed references, "
                     "poses, interpolation, support and input calibration. Systematic error is outside this interval."}
    if len(stats) < 3:
        return base
    draws = []
    ref = _solve(stats.sum(axis=0))
    for _ in range(_BOOTSTRAP):
        proposal = _solve(stats[rng.integers(len(stats), size=len(stats))].sum(axis=0), required=False)
        if proposal is not None:
            draws.append(center + proposal - ref)
    if len(draws) < _BOOTSTRAP // 2:
        return base
    d = np.asarray(draws)
    n = len(stats)
    # Correct the empirical pairs-weight variance of the cluster mean for
    # drawing n clusters from n observations with replacement.
    d = center + (d-center) * np.sqrt(n/(n-1))
    cov = np.cov(d.T)
    eig = np.linalg.eigvalsh(cov)
    threshold = float((n-1) * np.expm1(-2*np.log(.05)/(n-2)))
    if eig[0] <= max(eig[-1] * 1e-10, 1e-15):
        joint = None
    else:
        # Two-dimensional Hotelling reference with n independent clusters.
        # F(2,n-2) survival has a closed form; the local nonlinear model makes
        # this a finite-cluster approximation, not an exact parametric test.
        d2 = center @ np.linalg.solve(cov, center)
        joint = float(np.exp(-.5*(n-2)*np.log1p(d2/(n-1))))
    component_corr = float(cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])) if np.all(cov.diagonal()>0) else None
    angle = np.arctan2(center[1], center[0])
    angle_offsets = np.rad2deg(np.angle(np.exp(1j * (np.arctan2(d[:,1], d[:,0]) - angle))))/2
    axis_identified = joint is not None and joint < .05
    return {**base, "replicates": len(d), "ci95_components_percent": np.percentile(d, (2.5,97.5), axis=0).T.tolist(),
            "covariance_percent2": cov.tolist(), "component_correlation": component_corr,
            "ellipse95_mahalanobis2": threshold,
            "axis_ci95_offsets_degrees": np.percentile(angle_offsets, (2.5, 97.5)).tolist() if axis_identified else None,
            "joint_zero_p": joint, "joint_zero_in_95_ellipse": joint >= .05 if joint is not None else None,
            "axis_identified": axis_identified,
            "bootstrap_boundary_fraction": float(np.mean(np.linalg.norm(d, axis=1) >= bound))}


def _correlation(pred):
    w = pred.weights * pred.validation
    p, o = pred.prediction, pred.observed
    norm = (_dot(p,p,w) * _dot(o,o,w)).sqrt()
    return (_dot(p,o,w) / norm.clamp_min(1e-30)).clamp(-1.,1.).cpu().numpy()


def _paired(rows, index, rng):
    import numpy as np

    values = np.array([(v[1]-v[index])/v[0] for v in rows])
    result = {"mean": float(values.mean()), "ci95": None, "micrographs": len(values)}
    if len(values) > 1:
        # Chunked means avoid a replicates × micrographs array on full-project runs.
        means = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(_BOOTSTRAP)]
        result["ci95"] = np.percentile(means, (2.5,97.5)).tolist()
    ci = result["ci95"]
    result["evidence"] = ("one micrograph" if ci is None else "positive" if ci[0] > 0
                          else "negative" if ci[1] < 0 else "interval includes zero")
    return result


def _heldout(model, held, batches, common, isotropic, rng):
    import numpy as np

    import torch

    mic_stats, group_stats = {}, {}
    with torch.no_grad():
        for uid, images, columns in batches(held):
            uid = int(uid)
            fit = _predict(model, images, columns, common)
            flat = _predict(model, images, columns, isotropic, fit)
            original = _predict(model, images, columns, None, fit)
            scores = np.column_stack((np.ones(len(images)), _correlation(fit), _correlation(flat), _correlation(original)))
            mic_stats.setdefault(uid, np.zeros(4))[:] += scores.sum(axis=0)
            exp = np.asarray(columns.get("ctf/exp_group_id", np.zeros(len(images), dtype=int))).reshape(-1)
            for g in np.unique(exp):
                sums, mics = group_stats.setdefault(int(g), (np.zeros(4), set()))
                sums += scores[exp == g].sum(axis=0)
                mics.add(uid)
    if set(map(int, held)) != set(mic_stats):
        raise ValueError("Anisotropic magnification validation batches omitted selected micrographs")
    keys = sorted(mic_stats)
    rows = np.array([mic_stats[uid] for uid in keys])
    def row_summary(v):
        return {"particles": int(v[0]), "common_r": float(v[1]/v[0]), "isotropic_r": float(v[2]/v[0]),
                "original_r": float(v[3]/v[0])}
    group = {str(g): {**row_summary(v), "micrographs":len(mics)} for g,(v,mics) in group_stats.items()}
    return {"common_minus_isotropic": _paired(rows, 2, rng), "common_minus_original": _paired(rows, 3, rng),
            "per_micrograph": [{"uid": str(k), **row_summary(v)} for k,v in zip(keys,rows)]}, group


def fit_global_anisomag(model, micrograph_ids, incoming, batches, *, exposure_group_ids=None, seed=31,
                        max_micrographs=96, max_percent=3., iterations=4, logger=None):
    """Fit one absolute native matrix with fixed area and rotation, retaining native half-set references.

    micrograph_ids and optional exposure_group_ids are full row-aligned arrays.
    incoming is N×4 native deviations, or None. batches(uid_array) is replayable
    and yields (micrograph_uid, particle_images, columns) for requested micrographs.
    Width bounds apply to the norm of the two log-stretch components in percent.
    The returned matrix is a 4-vector of float32 CryoSPARC-native deviations.
    """
    import numpy as np

    mic = np.asarray(micrograph_ids)
    exposure = None if exposure_group_ids is None else np.asarray(exposure_group_ids)
    if mic.ndim != 1 or not len(mic) or (exposure is not None and exposure.shape != mic.shape):
        raise ValueError("Anisotropic magnification requires row-aligned micrograph and exposure-group IDs")
    if not np.isfinite(max_percent) or max_percent <= 0 or max_micrographs < 0 or iterations < 1:
        raise ValueError("Anisotropic magnification needs a positive finite strain bound and at least one iteration")
    rng = np.random.default_rng(seed)
    scale, rotation, center, matrices, counts = _geometry(incoming, len(mic))
    train, held = _sample(mic, exposure, max_micrographs, rng)
    centers, stats, valid_half, path = _train(model, train, batches, center, scale, rotation, max_percent, iterations, logger)
    best = centers[0]
    native = _matrix(best, scale, rotation)
    heldout, groups = _heldout(model, held, batches, native, _matrix(np.zeros(2), scale, rotation), rng)
    uncertainty = _uncertainty(stats, best, max_percent, rng)
    scales, rots, strains = _polar(matrices)
    rots = rotation + np.angle(np.exp(1j * (rots - rotation)))
    available = np.zeros(len(mic), np.int64) if exposure is None else exposure
    all_groups, sizes = np.unique(available, return_counts=True)
    def count_groups(selected):
        tags, counts = np.unique(available[np.isin(mic, selected)], return_counts=True)
        return dict(zip(map(int, tags), map(int, counts)))
    training_counts = count_groups(train)
    group_order = np.argsort(available, kind="stable") if len(matrices) > 1 else None
    all_native = _deviations(incoming, len(mic)) if group_order is not None else None
    offset = 0
    for group, count in zip(all_groups, sizes):
        rec = groups.setdefault(str(int(group)), {"particles":0,"micrographs":0,"common_r":None,
                                                   "isotropic_r":None,"original_r":None})
        rec.update(total_particles=int(count), training_particles=training_counts.get(int(group),0))
        if group_order is None:
            gs, gr, gp = scales, rots, strains[0]
            distinct = 1
        else:
            group_rows = group_order[offset:offset+count]
            values, frequency = np.unique(all_native[group_rows], axis=0, return_counts=True)
            gs, gr, components = _polar(values)
            gr = rotation + np.angle(np.exp(1j*(gr-rotation)))
            gp = np.average(components, axis=0, weights=frequency)
            distinct = len(values)
        offset += count
        rec.update(input_components_percent=gp.tolist(), input_distinct_matrices=distinct,
                   input_scale_range=[float(gs.min()),float(gs.max())],
                   input_rotation_range_degrees=np.rad2deg([gr.min(),gr.max()]).tolist())
    summary = {
        "fit": {**_describe(best), "native_delta4": native.tolist(),
                "at_search_bound": bool(np.linalg.norm(best) >= max_percent - .001)},
        "half_fits": [dict(half=h, identifiable=True, **_describe(centers[h+1])) if valid_half[h] else dict(half=h, identifiable=False)
                      for h in range(2)],
        "incoming": {**_describe(center), "distinct_matrices":len(matrices),
                     "component_range_percent":np.stack((strains.min(0),strains.max(0)),axis=1).tolist()},
        "calibration": {"common_scale":scale, "common_rotation_degrees":float(np.rad2deg(rotation)),
                        "input_scale_range":[float(scales.min()),float(scales.max())],
                        "input_rotation_range_degrees":np.rad2deg([rots.min(),rots.max()]).tolist(),
                        "convention":"particle-weighted geometric mean area scale and circular mean polar rotation"},
        "uncertainty":uncertainty, "heldout":heldout, "groups":groups,
        "settings":{"seed":int(seed), "max_micrographs":int(max_micrographs), "max_percent":float(max_percent),
                    "iterations":int(iterations), "derivative_step_percent":_STEP_PERCENT, "bootstrap_draws":_BOOTSTRAP,
                    "ewald_sign":int(model.ewald_sign), "min_resolution_A":float(model.min_resolution_A),
                    "max_resolution_A":float(model.max_resolution_A),
                    "objective":"profiled positive gain, weighted normalized Fourier data, training annuli",
                    "transfer":"Native CTF, aberrations, envelope and selected Ewald geometry. No separate detector MTF curve is supplied by the particle CTF slot.",
                    "assessment":"paired signed normalized Fourier correlation on held-out annuli"},
        "sampling":{"training_micrographs": [str(int(x)) for x in train],
                    "heldout_micrographs":[str(int(x)) for x in held],
                    "independent_micrographs":bool(not np.intersect1d(train, held).size)},
        "iterations":path,
    }
    return native, summary


def plot_global_anisomag(diagnostics):
    """Plot signed stretch, half-set reproducibility, and paired held-out score changes."""
    import numpy as np

    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse

    fig = Figure(figsize=(10.8, 4.7), layout="constrained")
    fig.suptitle("Dataset-wide anisotropic magnification and independent validation", fontsize=14)
    ax, pair = fig.subplots(1, 2, gridspec_kw={"width_ratios":[1, 1.25]})
    summary = diagnostics
    fit = np.asarray(summary["fit"]["components_percent"])
    unc = summary["uncertainty"]
    ax.axhline(0, color="#d2d5d8", lw=.8)
    ax.axvline(0, color="#d2d5d8", lw=.8)
    ax.scatter([0], [0], marker="+", color="#30343a", s=75, label="Isotropic")
    ax.scatter(*summary["incoming"]["components_percent"], marker="s", facecolors="none",
               edgecolors="#6b7076", s=70, label="Incoming mean")
    for h,half in enumerate(summary["half_fits"]):
        if "components_percent" in half:
            ax.scatter(*half["components_percent"], marker=("v", "^")[h], color=("#3d82a8", "#c77b28")[h],
                       s=54, label=f"Gold half {h+1}")
    if unc["covariance_percent2"] is not None:
        values, vectors = np.linalg.eigh(unc["covariance_percent2"])
        angle = np.rad2deg(np.arctan2(vectors[1,1], vectors[0,1]))
        major, minor = 2*np.sqrt(unc["ellipse95_mahalanobis2"]*np.maximum(values[::-1], 0))
        ax.add_patch(Ellipse(fit, major, minor, angle=angle, facecolor="#439487", alpha=.2,
                             edgecolor="#237468", label="95% joint ellipse"))
    ax.scatter(*fit, marker="o",color="#197767",s=36,label="Common fit",zorder=5)
    ax.set(xlabel="Axial log stretch a (%)", ylabel="Diagonal log stretch b (%)", title="Common anisotropic magnification")
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=8, framealpha=.85)
    held = summary["heldout"]
    rows = held["per_micrograph"]
    for j, (base, key, color) in enumerate((("isotropic_r","common_minus_isotropic","#5781a5"),
                                            ("original_r","common_minus_original","#257b6c"))):
        v = np.asarray([r["common_r"] - r[base] for r in rows])
        x = j + np.random.default_rng(42).uniform(-.14,.14,len(v))
        pair.scatter(x, v, s=11, color=color, alpha=.38, edgecolors="none", rasterized=True)
        avg, ci = held[key]["mean"], held[key]["ci95"]
        if ci is not None:
            pair.vlines(j,*ci,color="#24292d",lw=2.2, zorder=4)
            pair.hlines(ci, j-.05,j+.05,color="#24292d", lw=1.15)
        pair.scatter(j,avg,marker="D",color="#24292d",s=26,zorder=5)
    pair.axhline(0,color="#7e878e",lw=1,ls="--")
    pair.set(xlim=(-.5,1.5),xticks=[0,1],xticklabels=["Common − isotropic","Common − incoming"],
             ylabel="Change in held-out Fourier correlation", title="Predictive gain by micrograph")
    label = "Independent micrographs" if summary["sampling"]["independent_micrographs"] else "Held-out annuli in the training micrograph"
    pair.set_xlabel(f"{label} (n = {len(rows)}). Diamond and bar show mean and 95% CI.", fontsize=9)
    return fig


def plot_defocus_conversion(incoming, converted, seed):
    """Show the analytical apparent-astigmatism change before fitting any residual CTF."""
    import numpy as np

    from matplotlib.figure import Figure

    count = len(incoming[CTF_FIELDS[0]])
    indices = np.arange(count) if count <= 8000 else np.sort(np.random.default_rng(seed).choice(count, 8000, replace=False))
    before, after = [defocus_cartesian({k: table[k][indices] for k in CTF_FIELDS}) for table in (incoming, converted)]
    df_um = before[:, 0] * 1e-4
    delta = after - before
    magnitude = 2 * np.hypot(delta[:, 1], delta[:, 2])
    exp = incoming.get("ctf/exp_group_id")
    groups = np.asarray(exp)[indices] if exp is not None else np.zeros(len(indices), dtype=int)
    labels = np.unique(groups)
    fig = Figure(figsize=(10.6, 4.3), layout="constrained")
    fig.suptitle("Particle CTF changes from the magnification conversion")
    axes = fig.subplots(1, 2, sharex=True)
    for ax, values, title, label in zip(axes, (magnitude, delta[:, 0]), ("Apparent astigmatism", "Mean defocus"),
                                        ("Tensor change, peak-to-peak (Å)", "Change in mean defocus (Å)")):
        ax.axhline(0, lw=.7, color="0.65", zorder=0)
        if 1 < len(labels) <= 8:
            for group in labels:
                rows = groups == group
                ax.scatter(df_um[rows], values[rows], s=8, alpha=.45, edgecolors="none", label=str(group))
        else:
            ax.scatter(df_um, values, s=8, alpha=.35, edgecolors="none", color="#1a7480")
        ax.set(title=title, xlabel="Incoming mean defocus (µm)", ylabel=label)
    if 1 < len(labels) <= 8:
        axes[0].legend(title="Exposure group", fontsize=8, ncol=2)
    fig.supxlabel(f"{len(indices):,} of {count:,} particles · analytical conversion before residual fitting", fontsize=9)
    return fig


# Frequency-dependent impact of CTF changes


_BINNING_WORK = 4_000_000
_MAX_CELLS = 1_000_000
_BLOCK_VALUES = 1 << 18


def _scaled_shifts(deltas, voltage_kv, defocus_active, astigmatism_active):
    import numpy as np

    voltage = np.asarray(voltage_kv, dtype=np.float64)
    if voltage.shape not in ((), (len(deltas),), (len(deltas), 1)):
        raise ValueError("Expected one accelerating voltage in kV or one per particle")
    if not np.isfinite(voltage).all() or np.any(voltage <= 0):
        raise ValueError("Accelerating voltage must be finite and positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        voltage = voltage.reshape(-1) * 1e3
        scale = math.pi * 12.2643247 / np.sqrt(voltage * (1. + .978466e-6 * voltage))
        focus = np.abs(deltas[:, 0], dtype=np.float64) * scale if defocus_active else None
        astig = np.hypot(deltas[:, 1], deltas[:, 2], dtype=np.float64) * scale if astigmatism_active else None
    if not np.isfinite(scale).all() or np.any(scale <= 0) or any(
        values is not None and not np.isfinite(values).all() for values in (focus, astig)
    ):
        raise ValueError("Applied changes and their voltage-scaled phase coefficients must be finite")
    return focus, astig


def _bin_centroids(focus, astig, count, cell_width):
    import numpy as np

    coordinates = [values for values in (focus, astig) if values is not None]
    # Zero gets its own cell so the unaffected contributions remain exact.
    with np.errstate(over="ignore"):
        spans = [1. + np.ceil(values.max() / cell_width) for values in coordinates]
    capacity = min(_MAX_CELLS, count // 2)
    if any(span > capacity for span in spans) or math.prod(spans) > capacity:
        return focus, astig, None
    codes = np.zeros(count, dtype=np.intp)
    for values, span in zip(coordinates, spans):
        codes *= int(span)
        codes += np.ceil(values / cell_width).astype(np.intp)
    sizes = np.bincount(codes)
    occupied = sizes > 0
    counts = sizes[occupied]
    center_focus, center_astig = (np.bincount(codes, weights=values)[occupied] / counts if values is not None else None
                                 for values in (focus, astig))
    return center_focus, center_astig, counts.astype(np.float64)


def _mean_transfer(focus, astig, weights, count, squared_frequency, labels):
    import numpy as np
    from scipy.special import j0

    rows = len(focus if focus is not None else astig)
    curves = {key: np.zeros(len(squared_frequency)) for key in labels}
    for start in range(0, len(squared_frequency), 256):
        band = slice(start, start + 256)
        frequency = squared_frequency[band][None, :]
        step = max(1, _BLOCK_VALUES // frequency.size)
        for first in range(0, rows, step):
            part = slice(first, first + step)
            cosine = None
            if focus is not None:
                cosine = focus[part, None] * frequency
                np.cos(cosine, out=cosine)
            bessel = None
            if astig is not None:
                bessel = astig[part, None] * frequency
                j0(bessel, out=bessel)
            for key in labels:
                # The individual terms are reduced before multiplying for the joint curve.
                if key == "joint":
                    cosine *= bessel
                values = bessel if key == "astigmatism" else cosine
                total = (values.sum(axis=0) if weights is None else np.einsum("ij,i->j", values, weights[part]))
                curves[key][band] += total
    for curve in curves.values():
        curve /= count
        np.clip(curve, -1., 1., out=curve)
        curve[squared_frequency == 0] = 1.
    return curves


def transfer_curves(deltas, voltage_kv, frequencies, *, defocus_active=True, astigmatism_active=True,
                    max_abs_error=1e-4, return_error_bounds=False):
    """Return particle-averaged signed amplitudes for the applied changes.

    ``deltas`` contains mean, cosine and sine defocus changes in Å. Frequencies
    are radial cycles per Å. With both terms active, the joint curve preserves
    their per-particle association. Square each mean amplitude for its coherent
    power. These curves describe agreement between the starting and applied
    CTF phase hypotheses under uniform azimuthal weighting.

    Large inputs may use a two-dimensional histogram of voltage-scaled shifts.
    Set ``max_abs_error`` to zero for exact chunked sums. If requested, the
    second return value gives an absolute approximation bound per curve over
    all supplied frequencies. This bound excludes floating-point round-off.
    """
    import numpy as np

    labels = []
    if defocus_active:
        labels.append("defocus")
    if astigmatism_active:
        labels.append("astigmatism")
    if defocus_active and astigmatism_active:
        labels.append("joint")
    if not labels:
        return ({}, {}) if return_error_bounds else {}

    deltas = np.asarray(deltas)
    if deltas.ndim != 2 or deltas.shape[1] != 3 or not len(deltas) or deltas.dtype.kind not in "fiu":
        raise ValueError("Expected one mean and two Cartesian astigmatism changes for each particle")
    frequency = np.asarray(frequencies, dtype=np.float64)
    if frequency.ndim != 1 or not np.isfinite(frequency).all() or np.any(frequency < 0):
        raise ValueError("Transfer frequencies must be a one-dimensional array of finite nonnegative values")
    if not math.isfinite(max_abs_error) or max_abs_error < 0:
        raise ValueError("The maximum approximation error must be finite and nonnegative")
    with np.errstate(over="ignore"):
        squared_frequency = np.square(frequency)
    if not np.isfinite(squared_frequency).all():
        raise ValueError("The supplied frequencies exceed the supported numerical range")

    focus, astig = _scaled_shifts(deltas, voltage_kv, defocus_active, astigmatism_active)
    highest = float(squared_frequency.max()) if frequency.size else 0.
    with np.errstate(over="ignore"):
        if any(values is not None and not np.isfinite(values.max() * highest) for values in (focus, astig)):
            raise ValueError("The supplied frequency and CTF changes exceed the supported numerical phase range")
    bounds = dict.fromkeys(labels, 0.)
    weights = None
    if highest > 0 and max_abs_error > 0 and len(deltas) * len(frequency) >= _BINNING_WORK:
        width = 2. * math.sqrt(max_abs_error) / highest
        if math.isfinite(width) and width > 0:
            focus, astig, weights = _bin_centroids(focus, astig, len(deltas), width)
            if weights is not None:
                # Within a bin the first-order Taylor term averages to zero.
                # Variance <= width²/4 in either coordinate, and azimuth averages
                # cos²(2θ) to 1/2 and cos(2θ) to zero in the joint phase.
                focus_bound = .5 * max_abs_error if focus is not None and np.any(focus) else 0.
                astig_bound = .25 * max_abs_error if astig is not None and np.any(astig) else 0.
                bounds = {key: value for key, value in (("defocus", focus_bound), ("astigmatism", astig_bound),
                                                        ("joint", focus_bound + astig_bound)) if key in labels}
    curves = _mean_transfer(focus, astig, weights, len(deltas), squared_frequency, labels)
    return (curves, bounds) if return_error_bounds else curves


# Independent shell evidence for CTF changes


def fit_complementary_shells(data, baseline, options):
    import torch

    train = ~data.validation
    shells = torch.unique(data.shell_index[train], sorted=True)
    if len(shells) < 4:
        return None
    # The same shell partition applies to both channels of an Ewald prediction.
    alternate = torch.isin(data.shell_index, shells[::2])
    results = []
    for exclude in (alternate, ~alternate):
        split = replace(data, validation=data.validation | exclude, assessment=data.validation)
        results.append(fit_ctf(split, baseline, **options).deltas)
    return results


def group_moments(first, second, voltage_kv, gold_split):
    """Additive statistics for one whole micrograph, its CTF coordinates and centered residuals."""
    import numpy as np

    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    volts = 1000 * np.asarray(voltage_kv, dtype=float)
    if first.shape != second.shape or first.shape != (len(volts), 3) or np.any(volts <= 0):
        raise ValueError("Expected paired CTF offsets and a positive voltage per particle")
    wavelength = 12.2643247 / np.sqrt(volts * (1.0 + .978466e-6 * volts))
    products = first * second
    crosses = np.column_stack((products[:, 0], products[:, 1:].sum(axis=1)))
    phase = np.sum(wavelength[:, None]**2 * crosses, axis=0) * [1., .5]
    # Remove the shared exposure shift from both estimates within each gold half.
    # Exclude singleton strata, which would mechanically give zero residual.
    within = np.zeros(2)
    used = 0
    for half in (0, 1):
        rows = gold_split == half
        if rows.sum() >= 2:
            a, b = first[rows], second[rows]
            residual = ((a - a.mean(axis=0)) * (b - b.mean(axis=0))).sum(axis=0)
            within += [residual[0], residual[1:].sum()]
            used += int(rows.sum())
    return np.r_[len(first), crosses.sum(axis=0), phase, used, within]


def summarize_groups(groups, scopes, seed):
    """Cluster bootstrap of particle-weighted cross moments across sampled micrographs."""
    import numpy as np

    if not groups:
        return None
    data = np.stack(groups)
    total = data.sum(axis=0)
    estimates = total[3:5] / total[0]
    # Intervals for very small numbers of independent exposures are uninformative.
    boot = None
    if len(data) >= 8:
        rng = np.random.default_rng(seed)
        boot = np.empty((2000, 2))
        for start in range(0, len(boot), 50):
            draw = rng.integers(len(data), size=(50, len(data)))
            sums = data[draw].sum(axis=1)
            boot[start:start+50] = sums[:, 3:5] / sums[:, :1]
    out = dict(micrographs=len(groups), particles=int(total[0]))
    for i, label in enumerate(("defocus", "astigmatism")):
        if scopes[i] == "fixed":
            continue
        moment = total[1+i] / total[0]
        out[label] = dict(phase_moment_A4=estimates[i], covariance_A2=moment, rms_A=np.sqrt(max(0., moment)),
                          phase_moment_CI95_A4=None if boot is None else np.percentile(boot[:, i], [2.5,97.5]).tolist(),
                          within_rms_A=(np.sqrt(max(0., total[6+i]/total[5]))
                                        if scopes[i] == "particle" and total[5] else None))
    if "fixed" not in scopes:
        out["joint"] = dict(phase_moment_A4=estimates.sum(), within_rms_A=None,
                            phase_moment_CI95_A4=None if boot is None else
                            np.percentile(boot.sum(axis=1), [2.5,97.5]).tolist())
    return out


# Fit diagnostics


BLUE = "#146c94"
ORANGE = "#bc5e22"
GREEN = "#26735b"
GRAY = "#66717e"
INK = "#162431"
GRID = "#e2e8ee"


def _figure(size):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, dpi=145, facecolor="white", constrained_layout=True)
    FigureCanvasAgg(figure)
    return figure


def _format_axis(axis, title, xlabel, ylabel):
    axis.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=9)
    axis.set(xlabel=xlabel, ylabel=ylabel)
    for side in ("right", "top"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(axis="both", labelsize=9, colors=GRAY, length=3)
    axis.grid(axis="y", linewidth=0.7, color=GRID)
    axis.set_axisbelow(True)


def _empty_panel(axis, message):
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set(xlabel="", ylabel="")
    axis.text(0.5, 0.52, message, transform=axis.transAxes, ha="center", va="center", color=GRAY, fontsize=10)


def _distribution(axis, values, *, title, xlabel, scope, bounds, clipped, color):
    import numpy as np

    from matplotlib.ticker import MaxNLocator

    _format_axis(axis, title, xlabel, "Particles")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    if scope == "fixed":
        _empty_panel(axis, "Fixed in this run")
        return
    valid = np.isfinite(values)
    if not valid.any():
        _empty_panel(axis, "No finite offsets")
        return
    samples = values[valid]
    lower, upper = min(0.0, samples.min()), max(0.0, samples.max())
    if upper <= lower:
        upper = lower + 1
    margin = 0.12 * (upper - lower)
    if lower - bounds[0] < margin:
        lower = min(lower, bounds[0])
    if bounds[1] - upper < margin:
        upper = max(upper, bounds[1])
    if np.all(samples == samples[0]):
        axis.axvline(samples[0], ymin=0, ymax=0.72, color=color, linewidth=2.8, alpha=0.9)
        axis.set(xlim=(lower, upper), ylim=(0, len(samples) / 0.72))
    else:
        bins = np.linspace(lower, upper, min(41, max(12, int(np.sqrt(len(samples))))) + 1)
        axis.hist(samples, bins=bins, color=color, alpha=0.85)
    axis.axvline(0, color=GRAY, linewidth=0.8, zorder=0)
    for bound in bounds:
        if bound != 0 and lower <= bound <= upper:
            axis.axvline(bound, color=GRAY, linestyle=(0, (3, 3)), linewidth=0.9, zorder=0)
    label = f"Median {np.median(samples):+.1f} Å  ·  {np.count_nonzero(clipped[valid]):,} at fit limit"
    axis.text(0.98, 0.97, label, transform=axis.transAxes, ha="right", va="top", color=INK, fontsize=8,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2.5})
    axis.margins(x=0.045, y=0.18)


def _density_grid(figure, axis, x, y, x_edges, y_edges, *, small_integer_counts=False):
    import numpy as np

    from matplotlib.colors import LogNorm

    counts = np.zeros((len(x_edges) - 1, len(y_edges) - 1))
    for start in range(0, len(x), 64_000):
        part = slice(start, start + 64_000)
        counts += np.histogram2d(x[part], y[part], bins=(x_edges, y_edges))[0]
    maximum = int(max(2, counts.max()))
    points = axis.pcolormesh(x_edges, y_edges, np.ma.masked_less(counts.T, 1),
                             norm=LogNorm(vmin=1, vmax=maximum), cmap="Blues")
    bar = figure.colorbar(points, ax=axis, fraction=0.05, pad=0.025)
    if small_integer_counts and maximum <= 8:
        levels = np.arange(1, maximum + 1)
        bar.set_ticks(levels, labels=[str(count) for count in levels])
        bar.minorticks_off()
    bar.set_label("Particles per bin (log scale)", fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=8, colors=GRAY)
    return int(counts.sum())


def _held_out_panel(figure, axis, change, maximum_change):
    import numpy as np

    _format_axis(axis, "Agreement on held-out Fourier shells", "Maximum directional defocus change (Å)",
                 "Change in Fourier correlation")
    valid = np.isfinite(change) & np.isfinite(maximum_change)
    if not valid.any():
        _empty_panel(axis, "No finite before/after correlations")
        return
    x, y = (maximum_change, change) if valid.all() else (maximum_change[valid], change[valid])
    axis.axhline(0, color=GRAY, linewidth=0.9, linestyle=(0, (3, 3)), zorder=2)
    if len(x) > 600 and np.ptp(x) > 0 and np.ptp(y) > 0:
        x_edges = np.linspace(float(x.min()), float(x.max()), 34)
        y_edges = np.linspace(float(y.min()), float(y.max()), 31)
        _density_grid(figure, axis, x, y, x_edges, y_edges)
    else:
        stride = max(1, math.ceil(len(x) / 5000))
        axis.scatter(x[::stride], y[::stride], color=BLUE, s=11, alpha=0.45, edgecolors="none", zorder=1,
                     clip_on=False)
    limits = axis.get_ylim()
    axis.set_ylim(min(0.0, limits[0]), max(0.0, limits[1]))
    axis.set_xlim(left=0, right=axis.get_xlim()[1] if x.max() > 0 else 1)
    label = f"Median {np.median(y):+.4f}  ·  {np.mean(y > 0):.0%} improved"
    axis.text(0.98, 0.98, label, transform=axis.transAxes, ha="right", va="top", color=INK, fontsize=8,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.5})


def _curvature_panel(axis, uncertainty, defocus_scope, astigmatism_scope):
    import numpy as np

    _format_axis(axis, "Data-only curvature scales", "Conditional curvature scale (Å)", "Fraction of particles below scale")
    entries = []
    if defocus_scope != "fixed":
        entries.append((uncertainty[:, 0], "Mean defocus", BLUE, "-"))
    if astigmatism_scope != "fixed":
        entries.extend(((uncertainty[:, 1], "Astigmatism cosine", ORANGE, "-"),
                        (uncertainty[:, 2], "Astigmatism sine", ORANGE, "--")))
    curves = [(np.sort(values[(values > 0) & np.isfinite(values)]), label, color, style)
              for values, label, color, style in entries]
    available = [values for values, *_ in curves if values.size]
    if not available:
        _empty_panel(axis, "No finite curvature scales")
        return
    lower = min(values[0] for values in available)
    upper = max(values[-1] for values in available)
    use_log = math.log(upper) - math.log(lower) > math.log(8)
    spaced = np.geomspace if use_log else np.linspace
    x = spaced(lower * 0.82, upper * 1.22, 240)
    for values, label, color, style in curves:
        if values.size:
            fraction = np.searchsorted(values, x, side="right") / len(uncertainty)
            axis.plot(x, fraction, color=color, linestyle=style, linewidth=1.9, label=label)
    axis.set(xscale="log" if use_log else "linear", ylim=(-0.02, 1.05))
    axis.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)


def _summary_figure(deltas, change, uncertainty, defocus_scope, astigmatism_scope, defocus_range, astigmatism_range,
                    defocus_windows=None):
    import numpy as np

    figure = _figure((11.2, 7.1))
    axes = figure.subplots(2, 2)
    noun = "particle" if len(deltas) == 1 else "particles"
    figure.suptitle(f"CTF refinement across {len(deltas):,} {noun}", color=INK, fontweight="bold", fontsize=15)
    mean = deltas[:, 0]
    astig_amplitude = np.hypot(deltas[:, 1], deltas[:, 2])
    limits = defocus_range if defocus_windows is None else defocus_windows
    at_defocus_limit = np.isclose(np.abs(mean), limits, atol=0.05, rtol=1e-4) & (np.asarray(limits) > 0)
    at_astigmatism_limit = np.isclose(np.abs(deltas[:, 1:]), astigmatism_range, atol=0.05, rtol=1e-4).any(axis=1)
    _distribution(axes[0, 0], mean, title="Mean defocus changes", xlabel="Applied defocus change (Å)",
                  scope=defocus_scope, bounds=(-defocus_range, defocus_range), clipped=at_defocus_limit, color=BLUE)
    _distribution(axes[0, 1], 2 * astig_amplitude, title="Astigmatism tensor changes",
                  xlabel="Peak-to-peak directional change (Å)", scope=astigmatism_scope,
                  bounds=(0.0, 2 * math.sqrt(2) * astigmatism_range), clipped=at_astigmatism_limit, color=ORANGE)
    _held_out_panel(figure, axes[1, 0], change, np.abs(mean) + astig_amplitude)
    _curvature_panel(axes[1, 1], uncertainty, defocus_scope, astigmatism_scope)
    return figure


def _gain_figure(saved_alpha, profiled_gain):
    import numpy as np

    alpha_ok = np.isfinite(saved_alpha) & (saved_alpha > 0)
    gain_ok = np.isfinite(profiled_gain) & (profiled_gain > 0)
    paired = alpha_ok & gain_ok
    if not paired.any():
        return None
    x = np.divide(saved_alpha[paired], np.median(saved_alpha[alpha_ok]), dtype=np.float64)
    y = np.divide(profiled_gain[paired], np.median(profiled_gain[gain_ok]), dtype=np.float64)

    if len(x) < 2:
        correlation = "Pearson r unavailable for one pair"
    elif np.ptp(x) == 0 or np.ptp(y) == 0:
        correlation = "Pearson r undefined for a constant field"
    else:
        means = x.mean(), y.mean()
        xx, yy, xy = 0.0, 0.0, 0.0
        for start in range(0, len(x), 64_000):
            part = slice(start, start + 64_000)
            a, b = x[part] - means[0], y[part] - means[1]
            xx += np.dot(a, a)
            yy += np.dot(b, b)
            xy += np.dot(a, b)
        r = np.clip(xy / (math.sqrt(xx) * math.sqrt(yy)), -1, 1)
        correlation = f"Pearson r = {r:+.3f}"

    def edges(values):
        lower, upper = np.quantile(values, (0.005, 0.995))
        lower, upper = min(1., lower), max(1., upper)
        padding = max(.04, .04 * (upper - lower))
        return np.linspace(max(0, lower - padding), upper + padding, 38)

    figure = _figure((6.6, 4.5))
    axis = figure.subplots()
    figure.suptitle("Saved particle scale and fitted gain", color=INK, fontweight="bold", fontsize=14)
    _format_axis(axis, "",
                 "CryoSPARC alignment alpha / dataset median", "Profiled training gain / dataset median")
    x_edges, y_edges = edges(x), edges(y)
    if len(x) <= 1000:
        shown = (x >= x_edges[0]) & (x <= x_edges[-1]) & (y >= y_edges[0]) & (y <= y_edges[-1])
        axis.scatter(x[shown], y[shown], s=20, color=BLUE, alpha=.72, edgecolors="none", zorder=3)
        axis.set(xlim=(x_edges[0], x_edges[-1]), ylim=(y_edges[0], y_edges[-1]))
        count = np.count_nonzero(shown)
    else:
        count = _density_grid(figure, axis, x, y, x_edges, y_edges, small_integer_counts=True)
    axis.axvline(1, color=GRAY, linewidth=0.8, linestyle=":", zorder=2)
    axis.axhline(1, color=GRAY, linewidth=0.8, linestyle=":", zorder=2)
    label = f"{len(x):,} paired particles   ·   {correlation}"
    if count < len(x):
        label += f"\n{len(x) - count:,} outside display limits"
    axis.text(.02, .98, label, transform=axis.transAxes, ha="left", va="top",
              fontsize=8.5, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88})
    return figure


def collect_filament_examples(examples, columns, curvature, input_height, final_height, *, limit=4,
                              filament_start_A=None, filament_start_accepted=False):
    """Prefer runs with alternate starts, then the longest supported runs."""
    import numpy as np

    if filament_start_A is not None:
        filament_start_A = np.asarray(filament_start_A)
    for rows, position, source in supported_filament_runs(columns, curvature):
        sites, starts, counts = np.unique(position, return_index=True, return_counts=True)
        span = float(sites[-1] - sites[0])
        offsets = (np.add.reduceat(filament_start_A[rows], starts, dtype=np.float64) / counts
                   if filament_start_A is not None else None)
        flagged = np.flatnonzero(offsets) if offsets is not None else np.empty(0, dtype=np.intp)
        rank = (bool(flagged.size), len(sites), span)
        if limit <= 0 or (len(examples) >= limit and rank <= examples[-1]["rank"]):
            continue
        before = np.add.reduceat(input_height[rows], starts, dtype=np.float64) / counts
        after = np.add.reduceat(final_height[rows], starts, dtype=np.float64) / counts
        reference = float(np.mean(before))
        sampled = np.linspace(0, len(sites) - 1, min(400, len(sites)), dtype=np.intp)
        if flagged.size and len(sites) > 400:
            # Keep sparse outliers visible even when a long trace is thinned.
            keep = flagged[np.linspace(0, flagged.size - 1, min(398, flagged.size), dtype=np.intp)]
            sampled = np.union1d(keep, np.linspace(0, len(sites) - 1, 400 - len(keep), dtype=np.intp))
        row = rows[0]
        selected = (filament_start_accepted[row] if np.ndim(filament_start_accepted) else filament_start_accepted)
        examples.append(dict(rank=rank, position_A=sites[sampled] - sites[0],
                             input_A=before[sampled] - reference, applied_A=after[sampled] - reference,
                             start_A=offsets[sampled] if flagged.size else None,
                             start_accepted=bool(selected),
                             reference_A=reference, particles=len(rows), sites=len(sites), source=source,
                             filament=int(columns[FILAMENT_FIELD][row]), micrograph=int(columns[MICROGRAPH_FIELD][row]),
                             half="AB"[int(columns[SPLIT_FIELD][row])]))
        examples.sort(key=lambda example: example["rank"], reverse=True)
        del examples[limit:]


def filament_curvature_figure(examples):
    """Return the before and after plot with its job-log caption."""
    if not examples:
        return None
    from matplotlib.lines import Line2D

    columns = min(2, len(examples))
    rows = math.ceil(len(examples) / columns)
    figure = _figure((5.6 * columns, 2.75 * rows + .8))
    grid = figure.add_gridspec(rows + 1, columns, height_ratios=[1.] * rows + [.13])
    legend = figure.add_subplot(grid[-1, :])
    legend.set_axis_off()
    handles = [Line2D([], [], color=GRAY, linestyle="--", marker=".", label="Input"),
               Line2D([], [], color=BLUE, marker=".", label="Applied")]
    starts = {ex["start_accepted"] for ex in examples if ex.get("start_A") is not None}
    markers_by_fit = {True: dict(marker="D", color=GREEN), False: dict(marker="s", color=ORANGE)}
    for accepted, label in ((True, "Start selected"), (False, "Start rejected")):
        if accepted in starts:
            handles.append(Line2D([], [], **markers_by_fit[accepted], markerfacecolor="none",
                                  linestyle="none", label=label))
    legend.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK)
    figure.suptitle("Mean defocus along supported filament segments", color=INK, fontweight="bold", fontsize=14)
    figure.supylabel("Mean defocus relative to input run mean (Å)", fontsize=10, color=INK)
    for index, example in enumerate(examples):
        row, col = divmod(index, columns)
        axis = figure.add_subplot(grid[row, col])
        title = f"Filament {example['filament']} · half {example['half']}"
        _format_axis(axis, title, "Projected distance from run start (Å)", "")
        positions = example["position_A"]
        sizes = f"{example['sites']:,} sites · {example['particles']:,} particles"
        if len(positions) < example["sites"]:
            sizes += f" · {len(positions):,} sites shown"
        details = f"Micrograph {example['micrograph']} · {example['source']}\n{sizes} · input mean {example['reference_A']:,.0f} Å"
        axis.axhline(0, color=GRID, linewidth=.9)
        markers = dict(marker=".", markersize=4 if len(positions) > 20 else 7)
        axis.plot(positions, example["input_A"], color=GRAY, linestyle="--", linewidth=1.2, **markers)
        axis.plot(positions, example["applied_A"], color=BLUE, linewidth=1.5, **markers)
        if example.get("start_A") is not None:
            flagged = example["start_A"] != 0
            target = example["input_A"] + example["start_A"]
            axis.plot(positions[flagged], target[flagged], **markers_by_fit[example["start_accepted"]],
                      linestyle="none", markerfacecolor="none", markersize=8, markeredgewidth=1.5, zorder=4)
        axis.text(.97, .98, details, transform=axis.transAxes, va="top", ha="right", fontsize=8, color=INK,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": .92})
        axis.margins(x=.045, y=.27)
        if example.get("start_A") is not None:
            bottom, top = axis.get_ylim()
            axis.set_ylim(bottom, top + .16 * (top - bottom))
    caption = ("Each panel shows one run connected by the applied filament curvature restraint. "
               "Each plotted site is the mean of any particles at its position. "
               "Positions are projected distances and heights are measured as mean defocus.")
    if starts:
        caption += (" Open markers show neighbor predictions before the shared correction and any cap. "
                    "Each connected group keeps the better joint training fit. The blue line shows the final values.")
    return figure, caption


def sibling_defocus_figure(columns, refined, *, limit=4_000):
    """Compare stored mean defoci with one ordered pair per sampled sibling family."""
    import numpy as np

    fields = (PARENT_FIELD, OPERATOR_FIELD, MICROGRAPH_FIELD, SPLIT_FIELD)
    parent, operator, micrograph, split = (np.asarray(columns[field]) for field in fields)
    if any(values.shape != parent.shape or values.ndim != 1 or values.dtype.kind not in "iu"
           for values in (parent, operator, micrograph, split)):
        return None, "Symmetry-sibling defocus diagnostic requires scalar integer family metadata."

    valid = np.flatnonzero((parent > 0) & (micrograph >= 0) & np.isin(split, (0, 1)))
    if not valid.size:
        return None, "Symmetry-sibling defocus diagnostic found no rows with valid family metadata."
    order = valid[np.lexsort((operator[valid], parent[valid], split[valid], micrograph[valid]))]
    left, right = order[:-1], order[1:]
    same_family = ((parent[left] == parent[right]) & (micrograph[left] == micrograph[right])
                   & (split[left] == split[right]))
    starts = np.r_[0, np.flatnonzero(~same_family) + 1]
    sizes = np.diff(np.r_[starts, order.size])
    duplicates = np.logical_or.reduceat(np.r_[False, same_family & (operator[left] == operator[right])], starts)
    families = np.flatnonzero((sizes > 1) & ~duplicates)
    counts = (f"Found {len(families):,} eligible families within micrographs and half-sets, "
              f"including {np.count_nonzero(sizes[families] > 2):,} with more than two copies. "
              f"Excluded families with one copy ({np.count_nonzero(sizes == 1):,}) or repeated operator indices "
              f"({np.count_nonzero(duplicates):,}). Rows without usable family metadata ({parent.size - valid.size:,}) "
              "were also omitted.")
    if not families.size:
        return None, f"Symmetry-sibling defocus diagnostic. {counts}"

    rng = np.random.default_rng(0)
    if families.size > limit:
        selected = np.sort(rng.choice(families, size=limit, replace=False))
    else:
        selected = families
    lengths = sizes[selected]
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    rows = order[np.arange(lengths.sum()) + np.repeat(starts[selected] - offsets, lengths)]
    first = rng.integers(lengths)
    second = rng.integers(lengths - 1)
    second += second >= first
    lower = offsets + np.minimum(first, second)
    upper = offsets + np.maximum(first, second)

    def mean_defocus(dataset):
        return (np.asarray(dataset["ctf/df1_A"])[rows].astype(float) + np.asarray(dataset["ctf/df2_A"])[rows]) / 2

    incoming, final = mean_defocus(columns), mean_defocus(refined)
    correction = final - incoming
    family_mean = np.add.reduceat(correction, offsets) / lengths
    differential = correction[upper] - correction[lower]
    before, after = incoming[upper] - incoming[lower], final[upper] - final[lower]

    figure = _figure((9.6, 4.4))
    figure.suptitle("Mean defocus of symmetry siblings", color=INK, fontweight="bold")
    shared, separation = figure.subplots(1, 2)
    _format_axis(shared, "Shared and differential corrections", "Family mean correction (Å)",
                 "Pair correction difference (Å)")
    shared.axhline(0, color=GRAY, linestyle="--", linewidth=1)
    shared.scatter(family_mean, differential, s=13, color=BLUE, alpha=.55, edgecolors="none")
    _format_axis(separation, "Signed defocus separation", "Incoming pair separation (Å)",
                 "Refined pair separation (Å)")
    low = min(0., float(before.min()), float(after.min()))
    high = max(0., float(before.max()), float(after.max()))
    margin = max(1., .05 * (high - low))
    bounds = (low - margin, high + margin)
    separation.plot(bounds, bounds, color=GRAY, linestyle="--", linewidth=1, label="Incoming separation preserved")
    separation.scatter(before, after, s=13, color=BLUE, alpha=.55, edgecolors="none")
    separation.set(xlim=bounds, ylim=bounds, aspect="equal")
    separation.legend(loc="best", frameon=False, fontsize=8)
    caption = (f"{counts} Shown {len(selected):,} families with equal sampling weight and one pair per family. "
               "The family correction averages all its copies. Pair differences subtract the defocus or correction "
               "at the lower operator index from the value at the higher one. Incoming separation includes any "
               "geometric shift from recentering.")
    return figure, caption


def _profile_figure(profiles):
    import numpy as np

    from matplotlib.lines import Line2D

    columns = min(3, len(profiles))
    rows = math.ceil(len(profiles) / columns)
    figure = _figure((max(5.0, 4.1 * columns), 2.45 * rows + 1.15))
    grid = figure.add_gridspec(rows + 1, columns, height_ratios=[1.0] * rows + [0.13])
    footer = figure.add_subplot(grid[-1, :])
    footer.set_axis_off()
    figure.suptitle("Per-particle defocus profiles", color=INK, fontweight="bold", fontsize=15)
    figure.supylabel("Log likelihood relative to applied offset", fontsize=10, color=INK)
    for index, profile in enumerate(profiles):
        row, column = divmod(index, columns)
        axis = figure.add_subplot(grid[row, column])
        _format_axis(axis, f"Particle {profile['uid']}", "Defocus offset from input (Å)", "")
        offsets = np.asarray(profile["offsets_A"], dtype=float)
        training = np.asarray(profile["training"], dtype=float)
        validation = np.asarray(profile["validation"], dtype=float)
        if offsets.ndim != 1 or training.shape != offsets.shape or validation.shape != offsets.shape:
            _empty_panel(axis, "Profile arrays have mismatched shapes")
            continue
        finite_offsets = np.isfinite(offsets)
        order = np.argsort(offsets[finite_offsets], kind="stable")
        offsets, training, validation = (values[finite_offsets][order] for values in (offsets, training, validation))
        if not offsets.size or not (np.isfinite(training).any() or np.isfinite(validation).any()):
            _empty_panel(axis, "No finite profile values")
            continue
        axis.axhline(0, color=GRID, linewidth=0.8)
        axis.plot(offsets, training, color=BLUE, linewidth=1.6)
        axis.plot(offsets, validation, color=ORANGE, linewidth=1.4)
        axis.axvline(0, color=GRAY, linestyle=":", linewidth=1.4)
        fitted = float(profile["fitted_A"])
        if np.isfinite(fitted):
            axis.axvline(fitted, color=GREEN, linestyle="--", linewidth=1.25)
        sigma = profile.get("sigma_A")
        if sigma is not None:
            label = f"Curvature scale {float(sigma):.0f} Å" if np.isfinite(sigma) and sigma > 0 else "No finite curvature scale"
            axis.text(0.02, 0.03, label, transform=axis.transAxes, color=INK, ha="left", va="bottom", fontsize=8,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2.5})
    footer.legend(handles=[
        Line2D([], [], color=BLUE, label="Training shells"),
        Line2D([], [], color=ORANGE, label="Held-out shells"),
        Line2D([], [], color=GRAY, linestyle=":", label="Input defocus"),
        Line2D([], [], color=GREEN, linestyle="--", label="Applied defocus"),
    ], loc="center", ncol=2 if columns == 1 else 4, frameon=False, fontsize=9)
    return figure


def _astigmatism_figure(examples):
    import numpy as np

    from matplotlib.lines import Line2D

    figure = _figure((3.6 * len(examples) + 1.0, 6.4))
    grid = figure.add_gridspec(3, len(examples), height_ratios=(1, 1, 0.12))
    figure.suptitle("Per-particle astigmatism scores", color=INK, fontweight="bold")
    for column, sample in enumerate(examples):
        offsets = sample["offsets_A"]
        for row, (key, label) in enumerate((("training", "Training"), ("validation", "Held-out"))):
            axis = figure.add_subplot(grid[row, column])
            if not row:
                axis.set_title(f"Particle {sample['uid']}", fontsize=9)
            values = sample[key]
            if not np.isfinite(values).any() or np.nanmax(values) <= np.nanmin(values):
                _empty_panel(axis, f"{label} shells\nFlat or unavailable score")
                continue
            span = float(-np.nanmin(values))
            axis.pcolormesh(offsets, offsets, values, shading="nearest", cmap="cividis", vmin=-span, vmax=0)
            axis.plot(0, 0, marker="+", markersize=10, color="white", mew=1.5)
            axis.plot(*sample["fitted_A"], marker="o", markerfacecolor="none", markeredgecolor="#e7439d",
                      markeredgewidth=2, markersize=9)
            axis.set(aspect="equal", xlim=(offsets[0], offsets[-1]), ylim=(offsets[0], offsets[-1]))
            axis.text(0.03, 0.97, f"{label} · score span {span:.2g}", ha="left", va="top",
                      transform=axis.transAxes, fontsize=8, color=INK, backgroundcolor="white")
            if row:
                axis.set_xlabel("Cosine offset (Å)")
            if not column:
                axis.set_ylabel("Sine offset (Å)")
    footer = figure.add_subplot(grid[-1, :])
    footer.set_axis_off()
    handles = [Line2D([], [], marker="+", linestyle="none", color=GRAY, label="Input"),
               Line2D([], [], marker="o", linestyle="none", color="#e7439d", markerfacecolor="none",
                      label="Applied fit")]
    footer.legend(handles=handles, loc="center", ncol=2, frameon=False)
    return figure


def diagnostic_figures(deltas, held_out_before, held_out_after, uncertainty_A, profiles, *,
                       defocus_scope, astigmatism_scope, defocus_range_A, astigmatism_range_A,
                       astigmatism_examples=(), saved_alpha=None, profiled_gain=None, defocus_windows_A=None):
    """Return figures and captions for the applied fit and its validation."""
    import numpy as np

    deltas = np.asarray(deltas)
    uncertainty = np.asarray(uncertainty_A)
    before, after = np.asarray(held_out_before), np.asarray(held_out_after)
    if (deltas.ndim != 2 or deltas.shape[1] != 3 or uncertainty.shape != deltas.shape
            or before.shape != (len(deltas),) or after.shape != before.shape):
        raise ValueError("CTF diagnostic arrays must have one fit and validation entry per particle")
    change = np.full(before.shape, np.nan, dtype=np.result_type(before, after, np.float32))
    np.subtract(after, before, out=change, where=np.isfinite(before) & np.isfinite(after))
    summary = _summary_figure(deltas, change, uncertainty, defocus_scope, astigmatism_scope,
                              defocus_range_A, astigmatism_range_A, defocus_windows_A)
    figures = [(summary, (
        "Peak-to-peak astigmatism change is twice the magnitude of the two fitted Cartesian changes. "
        "The held-out panel uses the largest modeled defocus change over all directions. "
        "Smaller curvature scales indicate a sharper local data term with other parameters fixed. "
        "The curves include all particles in their denominators. Missing or undefined scales contribute no steps. "
        "The reliability of the fitted offsets also depends on the reference and regularization."
    ))]
    if profiles and defocus_scope != "fixed":
        figures.append((_profile_figure(profiles), (
            "Profiles hold other fitted parameters fixed and are centered in likelihood at the applied defocus. "
            "The held-out shells use fewer Fourier samples, so those profiles can be noisier. "
            "Shared fits and spatial priors can move the applied offset away from an individual training maximum."
        )))
    if astigmatism_examples:
        figures.append((_astigmatism_figure(astigmatism_examples), (
            "Each column shows one particle at its applied mean defocus. Yellow marks higher data-only "
            "profile scores. Each panel spans its own minimum to maximum, with the score range printed. "
            "Compare the location and shape of the high-scoring regions across the two shell sets. "
            "The applied fit uses the selected astigmatism scope and prior."
        )))
    if saved_alpha is not None and profiled_gain is not None:
        alpha, gain = np.asarray(saved_alpha), np.asarray(profiled_gain)
        if alpha.shape != (len(deltas),) or gain.shape != alpha.shape:
            raise ValueError("Gain diagnostics must have one alpha and one profiled gain per particle")
        figure = _gain_figure(alpha, gain)
        if figure is not None:
            figures.append((figure, (
                "CryoSPARC alpha comes from the input particle alignments. Gain is freely profiled at "
                "the applied CTF using training Fourier observations. Each axis divides by its own "
                "dataset median of finite positive values. The correlation uses every paired positive "
                "value, including any outside the display limits."
            )))
    return figures


def contaminant_figures(report, examples):
    from matplotlib.figure import Figure
    import numpy as np

    figures, messages = [], []
    if "fourier_rejected" in report[0]:
        count = np.array([r["fourier_rejected"] for r in report])
        total = np.array([r["fourier_supported"] for r in report])
        fig = Figure(figsize=(6, 3.5), constrained_layout=True)
        ax = fig.subplots()
        ax.hist(100 * count / total, bins=min(35, max(5, len(report))), color="#3c7992")
        ax.set(xlabel="Excluded Fourier coefficients per micrograph (%)", ylabel="Micrographs")
        fig.suptitle("Fourier support used for CTF estimation")
        caption = (f"Excluded {count.sum():,} of {total.sum():,} supported Fourier coefficients "
                   f"({100*count.sum()/total.sum():.4f}%). Counts include specified rings and isolated spikes.")
        figures.append((fig, caption))
        messages.append(caption)
    if "compact_inspected" in report[0]:
        inspected, tried, accepted, skipped = (sum(r[name] for r in report) for name in
            ("compact_inspected", "compact_retried", "compact_accepted", "compact_insufficient_shells"))
        messages.append(f"Inspected {inspected:,} poor first fits, detected and retried {tried:,} compact-object crops, "
                        f"and accepted {accepted:,} retries. {skipped:,} rows had too few withheld shells for a retry.")
    if examples:
        from matplotlib.patches import Rectangle

        fig = Figure(figsize=(10, 2.75 * len(examples)), constrained_layout=True)
        axes = fig.subplots(len(examples), 4, squeeze=False)
        for row, example in enumerate(examples):
            before, after = example["before"], example["after"]
            context = example["context"]
            low, high = np.percentile(context, [1., 99.])
            axes[row, 0].imshow(context, cmap="gray", vmin=low, vmax=high)
            x, y, width, height = example["rectangle"]
            axes[row, 0].add_patch(Rectangle((x, y), width, height, fill=False, edgecolor="#ffa34e", lw=1.7))
            limits = np.percentile(before, [1., 99.])
            for axis, image in zip(axes[row, 1:3], (before, after)):
                axis.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1])
            axes[row, 3].imshow(example["difference"], cmap="magma")
            axes[row, 0].set_ylabel(f'UID {example["uid"]}', fontsize=8)
            for axis in axes[row]:
                axis.set_xticks([])
                axis.set_yticks([])
            status = "Accepted" if example["accepted"] else "First fit kept"
            axes[row, 1].set_xlabel(f'{before.shape[1]*example["pixel"]:.0f} Å wide')
            axes[row, 3].set_xlabel(f'{status} · {100*example["fraction"]:.2f}% of crop')
        for axis, title in zip(axes[0], ("Training image", "Region before", "Temporary replacement", "Absolute pixel change")):
            axis.set_title(title)
        fig.suptitle("Compact-object retries")
        figures.append((fig, "The outlined region is enlarged in the remaining panels. Before and after use identical "
                        "contrast and a 2.5 Å Gaussian display blur. The difference shows the unsmoothed pixel changes. "
                        "Withheld frequencies were removed before detection. The CTF was scored on the original image."))
    return figures, " ".join(messages)


def adaptive_window_figure(windows, shifts, report, start, cap):
    import numpy as np

    figure = _figure((9.4, 3.9))
    left, right = figure.subplots(1, 2)
    figure.suptitle("Adaptive mean-defocus search", color=INK, fontweight="bold")
    fit = np.asarray(windows) > 0
    values = np.asarray(windows)[fit]
    _format_axis(left, "Particle search windows", "Selected half-width (Å)", "Particles")
    if len(values):
        widths, counts = np.unique(values, return_counts=True)
        if len(widths) < 16:
            left.bar(np.arange(len(widths)), counts, color=BLUE, width=.66)
            left.set_xticks(np.arange(len(widths)), [f"{v:g}" for v in widths])
        else:
            left.hist(values, bins=25, color=BLUE)
    else:
        _empty_panel(left, "No active mean-defocus fits")
    _format_axis(right, "Expansion by micrograph", "Incoming defocus 95th − 5th percentile (Å)",
                 "Particles with wider windows (%)")
    active = [r for r in report if r["defocus_scope"] != "fixed"]
    if active:
        x = np.array([r["defocus_incoming_p95_minus_p05_A"] for r in active])
        y = np.array([100*r["defocus_window_expanded"]/r["particles"] for r in active])
        if len(active) > 400:
            right.hexbin(x, y, gridsize=35, mincnt=1, bins="log", cmap="Blues")
        else:
            right.scatter(x, y, s=18, color=BLUE, alpha=.65)
        right.set_ylim(min(-2, y.min()-2), min(103, max(5, y.max()+3)))
    else:
        _empty_panel(right, "No eligible micrographs")
    expanded = int(np.count_nonzero(values > start))
    outside = int(np.count_nonzero(np.abs(shifts[fit]) > start+.05))
    hits = sum(r["defocus_at_hard_cap"] for r in report)
    return figure, (f"Starting window ±{start:g} Å, hard cap ±{cap:g} Å. Expanded {expanded:,} of {len(values):,} "
                    f"particle windows. {outside:,} fitted corrections exceeded the starting window and {hits:,} "
                    "reached the hard cap. Incoming within-exposure spread is shown for comparison.")


# CTF impact plots


_MARKER_RESOLUTIONS = (2.5, 2.2, 1.8)
_DISPLAY = {
    "defocus": ("Mean defocus", BLUE, "-", "o"),
    "astigmatism": ("Astigmatism", ORANGE, "--", "s"),
    "joint": ("Joint", GREEN, "-.", "D"),
}
_EXTRAPOLATION = "#edf0f3"


def _active_coordinates(defocus_scope, astigmatism_scope):
    coordinates = []
    if defocus_scope != "fixed":
        coordinates.append("defocus")
    if astigmatism_scope != "fixed":
        coordinates.append("astigmatism")
    if len(coordinates) == 2:
        coordinates.append("joint")
    return coordinates


def _phase_evidence(split_summary, coordinates):
    import numpy as np

    evidence = {}
    if split_summary is None:
        return evidence
    for coordinate in coordinates:
        item = split_summary.get(coordinate)
        if not item or item.get("phase_moment_A4") is None:
            continue
        moment = float(item["phase_moment_A4"])
        if not math.isfinite(moment):
            continue
        bounds = item.get("phase_moment_CI95_A4")
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[1] < bounds[0]:
                bounds = None
        evidence[coordinate] = (moment, bounds)
    return evidence


def _resolution_ticks(lower, upper, markers):
    # Reserve the requested resolution labels first, then fill gaps with
    # familiar coarse-to-fine values. The chart itself is linear in frequency.
    span = upper - lower
    ticks = [s for s in markers if lower <= s <= upper]
    for resolution in (20, 5, 3, 4, 10, 8, 6, 2.8, 1.5, 1.3, 1.0, .8, .6, .5, 30, 50, 75, 100):
        frequency = 1. / resolution
        if lower <= frequency <= upper and all(abs(frequency - t) >= 0.13 * span for t in ticks):
            ticks.append(frequency)
    if not ticks:
        ticks.extend([lower, upper])
    elif min(ticks) - lower > .16 * span:
        ticks.append(lower)
    if upper - max(ticks) > .16 * span:
        ticks.append(upper)
    ticks.sort()
    return ticks, [f"{1 / frequency:.2f}".rstrip("0").rstrip(".") for frequency in ticks]


def _decorate_band(axis, lower, upper, fitted_lower, fitted_upper, markers):
    # Record the fitted-frequency limits even when both are outside the
    # displayed particle sampling range.
    if fitted_lower > lower:
        axis.axvspan(lower, min(upper, fitted_lower), color=_EXTRAPOLATION, zorder=0)
    if lower < fitted_upper < upper:
        axis.axvspan(fitted_upper, upper, color=_EXTRAPOLATION, zorder=0)
        axis.axvline(fitted_upper, color=GRAY, linestyle="--", linewidth=1, zorder=1)
        if upper - fitted_upper > 0.145 * (upper - lower):
            axis.text(upper - .025 * (upper - lower), .97, "Finer than fit",
                      transform=axis.get_xaxis_transform(), color=GRAY, fontsize=8,
                      ha="right", va="top")
    elif fitted_upper <= lower:
        axis.axvspan(lower, upper, color=_EXTRAPOLATION, zorder=0)
    for point in markers:
        axis.axvline(point, color=GRAY, linewidth=.65, linestyle=":", alpha=.60, zorder=1)
    ticks, labels = _resolution_ticks(lower, upper, markers)
    axis.set_xticks(ticks, labels)
    axis.set_xlim(lower, upper)


def _line(axis, frequencies, values, coordinate, markers=(), *, suffix="", centered=False):
    import numpy as np

    label, color, style, marker = _DISPLAY[coordinate]
    axis.plot(frequencies, values, label=label + suffix, color=color, linestyle=":" if centered else style,
              linewidth=1.65 if centered else 2.15, zorder=3)
    if len(markers):
        indices = np.searchsorted(frequencies, markers)
        axis.plot(markers, values[indices], color=color, marker=marker, linestyle="none",
                  markersize=4.5, markeredgecolor="white", markeredgewidth=.55, zorder=4, clip_on=False)


def _legend(axis, columns=1):
    axis.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK, handlelength=2.3,
                ncols=columns, columnspacing=1.05)


def _power_losses(deltas, voltage_kv, frequencies, coordinates):
    import numpy as np

    curves, bounds = transfer_curves(deltas, voltage_kv, frequencies, defocus_active="defocus" in coordinates,
                                     astigmatism_active="astigmatism" in coordinates, return_error_bounds=True)
    losses = {coordinate: 100. * (1. - np.clip(curves[coordinate]**2, 0., 1.)) for coordinate in coordinates}
    # Both mean amplitudes are bounded by one, so squaring can at most double
    # the absolute amplitude error.
    return losses, 200. * max(bounds[coordinate] for coordinate in coordinates)


def impact_figure(deltas, voltage_kv, pixel_sizes_A, min_fit_resolution_A, max_fit_resolution_A,
                  defocus_scope, astigmatism_scope, split_summary=None, *, within_deltas=None):
    """Return a figure and caption for CTF impact through common native Nyquist.

    Deltas are mean defocus and two Cartesian astigmatism components in Å.
    Split evidence is optional. Each supplied coordinate in split_summary
    carries phase_moment_A4, its optional phase_moment_CI95_A4, and optional
    within_rms_A. The phase moment is an azimuth-averaged cross moment of
    delta defocus times electron wavelength across independent shell fits.
    Optional within_deltas contains the particle-specific changes relative
    to the micrograph-wide correction, with the same rows and coordinates.
    """
    import numpy as np

    from matplotlib.ticker import MaxNLocator

    deltas = np.asarray(deltas, dtype=float)
    if deltas.ndim != 2 or deltas.shape[1] != 3:
        raise ValueError("Expected CTF changes with shape (particles, 3)")
    pixels = np.asarray(pixel_sizes_A, dtype=float)
    if pixels.ndim > 1 or pixels.size not in (1, len(deltas)) or not pixels.size:
        raise ValueError("Expected a shared particle pixel size or one pixel size per particle")
    if not np.isfinite(pixels).all() or np.any(pixels <= 0):
        raise ValueError("Particle pixel sizes must be finite and positive")
    min_fit, max_fit = float(min_fit_resolution_A), float(max_fit_resolution_A)
    if not math.isfinite(min_fit) or not math.isfinite(max_fit) or not 0 < max_fit <= min_fit:
        raise ValueError("Expected ordered positive coarse and fine fit resolutions")

    coordinates = _active_coordinates(defocus_scope, astigmatism_scope)
    centered = [name for name, scope in (("defocus", defocus_scope), ("astigmatism", astigmatism_scope))
                if scope == "particle" and within_deltas is not None and len(deltas)]
    if centered:
        within_deltas = np.asarray(within_deltas, dtype=float)
        if within_deltas.shape != deltas.shape:
            raise ValueError("Within-micrograph offsets must match the shape of the applied offsets")
    evidence = _phase_evidence(split_summary, coordinates)
    figure = _figure((11.7, 4.5) if evidence else (6.8, 4.4))
    panel_count = 2 if evidence else 1
    axes = np.atleast_1d(figure.subplots(1, panel_count))
    figure.suptitle("CTF impact by resolution", fontsize=15, fontweight="bold", color=INK)
    upper = 0.5 / float(pixels.max())
    fit_lower, fit_upper = 1.0 / min_fit, 1.0 / max_fit
    markers = np.array(sorted(1 / resolution for resolution in _MARKER_RESOLUTIONS if 1 / resolution <= upper))
    lower = min(fit_lower, upper * 0.7, markers[0] if markers.size else fit_lower)
    frequencies = np.unique(np.r_[np.linspace(lower, upper, 181), markers])

    power = axes[0]
    _format_axis(power, "If the full fitted changes were true", "Resolution (Å)", "Modeled coherent power loss (%)")
    _decorate_band(power, lower, upper, fit_lower, fit_upper, markers)
    power.yaxis.set_major_locator(MaxNLocator(nbins=6))
    numerical_bound = 0.
    if coordinates and len(deltas):
        losses, numerical_bound = _power_losses(deltas, voltage_kv, frequencies, coordinates)
        if centered:
            within_losses, within_bound = _power_losses(within_deltas, voltage_kv, frequencies, centered)
            numerical_bound = max(numerical_bound, within_bound)
        else:
            within_losses = {}
        maximum = max(float(np.max(loss)) for loss in [*losses.values(), *within_losses.values()])
        for coordinate, loss in losses.items():
            _line(power, frequencies, loss, coordinate, markers)
        for coordinate, loss in within_losses.items():
            _line(power, frequencies, loss, coordinate, suffix=" · within micrograph", centered=True)
        power.set_ylim(0., max(1., min(110., 1.12 * maximum)))
        _legend(power, columns=2 if centered else 1)
    else:
        power.set_ylim(0., 1.)
        power.text(.5, .5, "No fitted coordinate changes", transform=power.transAxes,
                   ha="center", va="center", color=GRAY)

    unresolved = []
    if evidence:
        phase_axis = axes[1]
        _format_axis(phase_axis, "Repeatable phase from separate shell fits", "Resolution (Å)", "Angular RMS phase (°)")
        _decorate_band(phase_axis, lower, upper, fit_lower, fit_upper, markers)
        phase_axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        phase_scale = 180.0 * frequencies**2
        maximum = 0.
        for coordinate, (moment, bounds) in evidence.items():
            limited = moment <= 0 or (bounds is not None and bounds[0] <= 0)
            if limited:
                unresolved.append(_DISPLAY[coordinate][0])
            values = phase_scale * math.sqrt(max(moment, 0.0))
            maximum = max(maximum, float(values[-1]))
            if bounds is not None:
                low, high = np.sqrt(np.maximum(bounds, 0.0))[:, None] * phase_scale
                phase_axis.fill_between(frequencies, low, high, color=_DISPLAY[coordinate][1], alpha=.13, zorder=2)
                maximum = max(maximum, float(high[-1]))
            _line(phase_axis, frequencies, values, coordinate, markers, suffix=" · unresolved" if limited else "")
        phase_axis.set_ylim(0., max(1., 1.12 * maximum))
        _legend(phase_axis)

    caption = (
        "If fitted offsets represent true CTF errors, the power curves estimate the effect of leaving those "
        "errors uncorrected. The calculation averages each applied change at its native accelerating voltage. "
        "Coherent power is the square of the mean signed transfer, including at frequencies with phase reversal. "
        f"The fitted band is {min_fit:.2f}–{max_fit:.2f} Å and the common particle Nyquist limit is {1 / upper:.2f} Å. "
        "Shading marks frequencies outside the fit band. The curves are physical impact estimates, "
        "and FSC determines map resolution independently."
    )
    if centered:
        caption += " Dotted coordinate curves show the particle-specific offsets remaining relative to a micrograph-wide correction."
    if numerical_bound:
        caption += f" Numerical binning bounds the plotted power error by {numerical_bound:.3g} percentage points."
    if evidence:
        particles, micrographs = split_summary.get("particles"), split_summary.get("micrographs")
        if particles is not None and micrographs is not None:
            caption += f" The right panel uses {particles:,} particles from {micrographs:,} micrographs."
        caption += " Bands show 95% micrograph bootstrap intervals where available."
        if micrographs is not None and micrographs < 10:
            caption += " Few sampled micrographs limit the repeatability estimate."
        if unresolved:
            caption += " Unresolved phase estimates have nonpositive cross moments or intervals reaching zero."
        within = []
        for coordinate in ("defocus", "astigmatism"):
            if coordinate not in evidence:
                continue
            item = split_summary.get(coordinate) or {}
            value = item.get("within_rms_A")
            if value is not None and math.isfinite(float(value)):
                name = "mean defocus" if coordinate == "defocus" else "Cartesian astigmatism"
                within.append(f"{float(value):.1f} Å for {name}")
        if within:
            caption += " Within-micrograph particle-specific RMS is " + " and ".join(within) + "."
    return figure, caption


# Micrograph display and coordinate conversion


def normalize_text(value) -> str:
    import numpy as np

    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def infer_display_micrograph_pixel_size_A(
    *,
    file_pixel_size_A: Optional[float],
    dataset_psize_A: Optional[float],
    source_pixel_size_A: Optional[float],
    source_shape: Optional[Sequence[int]],
    display_shape: Sequence[int],
) -> float:
    if dataset_psize_A is not None and float(dataset_psize_A) > 0:
        return float(dataset_psize_A)
    if file_pixel_size_A is not None and float(file_pixel_size_A) > 0:
        return float(file_pixel_size_A)
    if (
        source_pixel_size_A is not None
        and float(source_pixel_size_A) > 0
        and source_shape is not None
        and len(source_shape) >= 2
    ):
        source_shape_y = float(source_shape[0])
        source_shape_x = float(source_shape[1])
        display_shape_y = float(display_shape[0])
        display_shape_x = float(display_shape[1])
        if source_shape_y > 0 and source_shape_x > 0 and display_shape_y > 0 and display_shape_x > 0:
            scale_y = source_shape_y / display_shape_y
            scale_x = source_shape_x / display_shape_x
            return float(source_pixel_size_A) * 0.5 * (scale_x + scale_y)
    raise RuntimeError("Could not determine the visualization micrograph pixel size")


def smooth_lowpass_filter(image: np.ndarray, pixel_size_A: float, resolution_A: float) -> np.ndarray:
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    if resolution_A <= 0 or pixel_size_A <= 0:
        return image

    cutoff = 1.0 / float(resolution_A)
    nyquist = 1.0 / (2.0 * float(pixel_size_A))
    if cutoff >= nyquist:
        return image

    fy = np.fft.fftfreq(image.shape[0], d=float(pixel_size_A))
    fx = np.fft.rfftfreq(image.shape[1], d=float(pixel_size_A))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)

    transition_fraction = 0.15
    low_edge = cutoff * max(0.0, 1.0 - transition_fraction)
    high_edge = min(nyquist, cutoff * (1.0 + transition_fraction))

    response = np.ones_like(radius, dtype=np.float32)
    if high_edge <= low_edge:
        response[radius > cutoff] = 0.0
    else:
        response[radius >= high_edge] = 0.0
        mid = (radius > low_edge) & (radius < high_edge)
        response[mid] = 0.5 * (
            1.0 + np.cos(np.pi * (radius[mid] - low_edge) / (high_edge - low_edge))
        )

    filtered_fft = np.fft.rfftn(image) * response
    filtered = np.fft.irfftn(filtered_fft, s=image.shape, axes=(0, 1)).real
    return np.asarray(filtered, dtype=np.float32)


def smooth_highpass_filter(image: np.ndarray, pixel_size_A: float, resolution_A: Optional[float]) -> np.ndarray:
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    if resolution_A is None or resolution_A <= 0 or pixel_size_A <= 0:
        return image

    cutoff = 1.0 / float(resolution_A)
    nyquist = 1.0 / (2.0 * float(pixel_size_A))
    if cutoff <= 0 or cutoff >= nyquist:
        return image

    fy = np.fft.fftfreq(image.shape[0], d=float(pixel_size_A))
    fx = np.fft.rfftfreq(image.shape[1], d=float(pixel_size_A))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)

    transition_fraction = 0.15
    low_edge = cutoff * max(0.0, 1.0 - transition_fraction)
    high_edge = min(nyquist, cutoff * (1.0 + transition_fraction))

    response = np.ones_like(radius, dtype=np.float32)
    if high_edge <= low_edge:
        response[radius < cutoff] = 0.0
    else:
        response[radius <= low_edge] = 0.0
        mid = (radius > low_edge) & (radius < high_edge)
        response[mid] = 0.5 * (
            1.0 - np.cos(np.pi * (radius[mid] - low_edge) / (high_edge - low_edge))
        )

    filtered_fft = np.fft.rfftn(image) * response
    filtered = np.fft.irfftn(filtered_fft, s=image.shape, axes=(0, 1)).real
    return np.asarray(filtered, dtype=np.float32)


def bin_image(image: np.ndarray, bin_factor: int) -> np.ndarray:
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    if int(bin_factor) <= 1:
        return image

    try:
        from scipy.ndimage import zoom

        return np.asarray(
            zoom(
                image,
                zoom=1.0 / float(bin_factor),
                order=1,
                mode="nearest",
                prefilter=False,
            ),
            dtype=np.float32,
        )
    except Exception:
        target_h = max(1, int(round(image.shape[0] / float(bin_factor))))
        target_w = max(1, int(round(image.shape[1] / float(bin_factor))))
        y_edges = np.linspace(0, image.shape[0], target_h + 1, dtype=int)
        x_edges = np.linspace(0, image.shape[1], target_w + 1, dtype=int)
        result = np.zeros((target_h, target_w), dtype=np.float32)
        for iy in range(target_h):
            y0, y1 = y_edges[iy], y_edges[iy + 1]
            for ix in range(target_w):
                x0, x1 = x_edges[ix], x_edges[ix + 1]
                patch = image[y0:y1, x0:x1]
                result[iy, ix] = float(np.mean(patch)) if patch.size else 0.0
        return result


def histogram_adjust_image(
    image: np.ndarray,
    low_percentile: float = 0.20,
    high_percentile: float = 99.80,
    equalize_blend: float = 0.10,
) -> np.ndarray:
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image, dtype=np.float32)

    low_percentile = float(np.clip(low_percentile, 0.0, 49.0))
    high_percentile = float(np.clip(high_percentile, 51.0, 100.0))
    equalize_blend = float(np.clip(equalize_blend, 0.0, 1.0))

    lo = float(np.percentile(finite, low_percentile))
    hi = float(np.percentile(finite, high_percentile))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(image, dtype=np.float32)

    normalized = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
    hist, bin_edges = np.histogram(normalized[np.isfinite(normalized)], bins=256, range=(0.0, 1.0))
    cdf = np.cumsum(hist, dtype=np.float64)
    if cdf[-1] <= 0:
        return normalized.astype(np.float32, copy=False)
    cdf /= cdf[-1]
    adjusted = np.interp(normalized.ravel(), bin_edges[1:], cdf).reshape(normalized.shape)
    blended = (1.0 - equalize_blend) * normalized + equalize_blend * adjusted
    return np.asarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)


def border_region(image: np.ndarray, border_fraction: float = 0.18) -> np.ndarray:
    import numpy as np

    height, width = image.shape
    border_y = max(1, int(round(height * border_fraction)))
    border_x = max(1, int(round(width * border_fraction)))
    mask = np.ones((height, width), dtype=bool)
    mask[border_y : max(border_y, height - border_y), border_x : max(border_x, width - border_x)] = False
    values = image[mask]
    return values if values.size else image.reshape(-1)


def suppress_background_pedestal(image: np.ndarray, floor_sigma: float = -1.0) -> np.ndarray:
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    border = border_region(image)
    finite_border = border[np.isfinite(border)]
    if finite_border.size == 0:
        return image
    baseline = float(np.median(finite_border))
    shifted = np.asarray(image - baseline, dtype=np.float32)
    if not np.any(np.isfinite(shifted)):
        return image
    if float(np.nanmax(shifted)) <= 0.0:
        return image
    if float(floor_sigma) < 0.0:
        return shifted
    mad = float(np.median(np.abs(finite_border - baseline)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 0.0:
        floor_value = 0.0
    else:
        floor_value = -float(floor_sigma) * sigma
    return np.asarray(np.clip(shifted, floor_value, None), dtype=np.float32)


def render_preserve_particle_polarity_on_gray(
    image: np.ndarray,
    *,
    low_percentile: float = 0.20,
    high_percentile: float = 99.80,
    equalize_blend: float = 0.10,
    dark_range: float = 0.88,
    gamma: float = 0.98,
    suppress_pedestal: bool = True,
    pedestal_floor_sigma: float = -1.0,
    background_level: float = 0.86,
) -> np.ndarray:
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    if suppress_pedestal:
        image = suppress_background_pedestal(image, floor_sigma=pedestal_floor_sigma)
    normalized = histogram_adjust_image(
        image,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
        equalize_blend=equalize_blend,
    )
    density = np.asarray(np.clip(1.0 - normalized, 0.0, 1.0), dtype=np.float32)
    density = np.power(density, max(float(gamma), 1.0e-6))
    display = float(background_level) - float(dark_range) * density
    return np.asarray(np.clip(display, 0.0, 1.0), dtype=np.float32)


def prepare_display_image(
    image: np.ndarray,
    pixel_size_A: float,
    lowpass_resolution_A: Optional[float],
    bin_factor: int,
    highpass_resolution_A: Optional[float] = None,
    contrast_dark_range: float = 0.88,
) -> np.ndarray:
    import numpy as np

    highpassed = smooth_highpass_filter(
        image,
        pixel_size_A=pixel_size_A,
        resolution_A=highpass_resolution_A,
    )
    if lowpass_resolution_A is None or float(lowpass_resolution_A) <= 0:
        filtered = np.asarray(highpassed, dtype=np.float32)
    else:
        filtered = smooth_lowpass_filter(
            highpassed,
            pixel_size_A=pixel_size_A,
            resolution_A=float(lowpass_resolution_A),
        )
    binned = bin_image(filtered, bin_factor=bin_factor)
    return render_preserve_particle_polarity_on_gray(binned, dark_range=contrast_dark_range)


def map_particle_coordinates_variant(
    center_x_frac: np.ndarray,
    center_y_frac: np.ndarray,
    width_px: float,
    height_px: float,
    variant: str,
) -> Tuple[np.ndarray, np.ndarray]:
    import numpy as np

    width_px = float(width_px)
    height_px = float(height_px)
    x_frac = np.asarray(center_x_frac, dtype=np.float32)
    y_frac = np.asarray(center_y_frac, dtype=np.float32)
    eps = np.finfo(np.float32).eps
    x = x_frac * width_px
    y = y_frac * height_px

    if variant == "current":
        return x, y
    if variant == "shape_minus_1":
        return x_frac * max(width_px - 1.0, 0.0), y_frac * max(height_px - 1.0, 0.0)
    if variant == "minus_half_px":
        return x - 0.5, y - 0.5
    if variant == "plus_half_px":
        return x + 0.5, y + 0.5
    if variant == "flip_x":
        return width_px - x, y
    if variant == "flip_y":
        return x, height_px - y

    x_norm = x / max(width_px, eps)
    y_norm = y / max(height_px, eps)
    if variant == "transpose":
        return y_norm * width_px, x_norm * height_px
    if variant == "anti_transpose":
        return (1.0 - y_norm) * width_px, (1.0 - x_norm) * height_px
    if variant == "rot90":
        return (1.0 - y_norm) * width_px, x_norm * height_px
    if variant == "rot270":
        return y_norm * width_px, (1.0 - x_norm) * height_px
    raise ValueError(f"Unsupported coordinate convention variant: {variant}")


def marker_area_from_deviation(abs_deviation_A: np.ndarray, size_limit_A: float) -> np.ndarray:
    import numpy as np

    safe_limit = max(float(size_limit_A), np.finfo(np.float32).eps)
    scaled = np.clip(np.asarray(abs_deviation_A, dtype=np.float32) / safe_limit, 0.0, 1.0)
    return 36.0 + scaled * (256.0 - 36.0)


def nice_scale_bar_length(total_width_A: float) -> float:
    if total_width_A <= 0:
        return 100.0

    target = total_width_A * 0.18
    candidates: List[float] = []
    exponent = math.floor(math.log10(target)) if target > 0 else 0
    for exponent_offset in (-1, 0, 1):
        base = 10.0 ** (exponent + exponent_offset)
        for multiplier in (1.0, 2.0, 2.5, 5.0):
            candidates.append(multiplier * base)
    candidates = sorted(candidate for candidate in candidates if candidate > 0)

    not_exceeding = [candidate for candidate in candidates if candidate <= target]
    if not_exceeding:
        return not_exceeding[-1]
    return candidates[0]


def format_angstrom(value: float) -> str:
    value = float(value)
    abs_value = abs(value)
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if abs_value >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def build_colorblind_diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "okabe_ito_diverging",
        [
            "#0072B2",
            "#E9EEF2",
            "#D55E00",
        ],
        N=256,
    )


def auto_size_limit(deviation_A: np.ndarray, mode: str) -> float:
    import numpy as np

    values = np.asarray(deviation_A, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0

    mode = normalize_text(mode).lower()
    if mode == "maxabs":
        return float(np.max(np.abs(finite)))
    if mode == "2sdev":
        return float(2.0 * np.std(finite))
    if mode == "p98abs":
        return float(np.percentile(np.abs(finite), 98.0))
    raise ValueError(f"Unsupported size limit mode: {mode}")


# Particle overlays on micrographs


_MAX_DISPLAY_SIDE = 2048
_AREA_BIN_ROWS = 128


@dataclass(frozen=True)
class MicrographOverlay:
    """Native upper-left coordinates and applied mean, cosine and sine changes in Å."""

    uid: int
    x_frac: np.ndarray
    y_frac: np.ndarray
    deltas_A: np.ndarray
    shape: tuple[int, int] | None = None
    pixel_size_A: float | None = None
    image_path: str | Path | None = None
    defocus_scope: str | None = None
    astigmatism_scope: str | None = None


def _site_values(example, active_components):
    import numpy as np

    x = np.asarray(example.x_frac, dtype=float)
    y = np.asarray(example.y_frac, dtype=float)
    values = np.asarray(example.deltas_A, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or values.shape != (len(x), 3):
        raise ValueError("A micrograph overlay needs X/Y fractions and three CTF changes for each particle")
    xy = np.column_stack((x, y))
    valid = ((xy >= 0) & (xy <= 1)).all(axis=1) & np.isfinite(values[:, active_components]).all(axis=1)
    sites, groups, counts = np.unique(xy[valid], axis=0, return_inverse=True, return_counts=True)
    means = np.zeros((len(sites), 3))
    for component in active_components:
        means[:, component] = np.bincount(groups.ravel(), weights=values[valid, component], minlength=len(sites)) / counts
    return sites, means, int(valid.sum())


def _bin_mapped_micrograph(image, bin_factor):
    """Area-average mapped pixel blocks before allocating any Fourier grids."""
    import numpy as np

    height, width = image.shape
    factor = max(bin_factor, math.ceil(max(image.shape) / _MAX_DISPLAY_SIDE))
    target = tuple(max(1, round(size / factor)) for size in image.shape)
    y_edges, x_edges = (np.linspace(0, full, binned + 1, dtype=np.intp)
                       for full, binned in zip((height, width), target))
    binned = np.zeros(target, dtype=np.float32)
    coverage = np.zeros(target, dtype=np.int32)
    x_widths = np.diff(x_edges)
    for start in range(0, height, _AREA_BIN_ROWS):
        stop = min(height, start + _AREA_BIN_ROWS)
        first = np.searchsorted(y_edges, start, side="right")
        last = np.searchsorted(y_edges, stop, side="left")
        boundaries = np.r_[start, y_edges[first:last], stop]
        boundary_rows = boundaries[:-1] - start
        output_rows = slice(first - 1, last)
        block = np.asarray(image[start:stop], dtype=np.float32)
        finite = np.isfinite(block)
        if finite.all():
            counts = np.diff(boundaries)[:, None] * x_widths
        else:
            block = np.where(finite, block, 0.)
            count_x = np.add.reduceat(finite, x_edges[:-1], axis=1, dtype=np.int32)
            counts = np.add.reduceat(count_x, boundary_rows, axis=0)
        sum_x = np.add.reduceat(block, x_edges[:-1], axis=1, dtype=np.float32)
        binned[output_rows] += np.add.reduceat(sum_x, boundary_rows, axis=0, dtype=np.float32)
        coverage[output_rows] += counts
    finite = coverage > 0
    if not finite.any():
        raise ValueError("The micrograph image has no finite pixels")
    np.divide(binned, coverage, out=binned, where=finite)
    if not finite.all():
        binned[~finite] = np.median(binned[finite])
    return binned


def _display_image(example, bin_factor, lowpass_A):
    import numpy as np

    shape = example.shape
    if shape is not None:
        shape = tuple(shape)
        if len(shape) != 2 or not np.isfinite(shape).all() or min(shape) <= 0:
            shape = None
    pixel = example.pixel_size_A
    if pixel is not None and (not np.isfinite(pixel) or pixel <= 0):
        pixel = None
    fallback = (None, shape, pixel) if shape is not None else (None, (1, 1), None)
    if example.image_path is not None:
        import mrcfile

        try:
            with mrcfile.mmap(Path(example.image_path), mode="r", permissive=True) as handle:
                image = handle.data
                if image is not None and image.ndim == 3 and image.shape[0] == 1:
                    image = image[0]
                if image is None or image.ndim != 2 or not image.size or image.dtype.kind not in "ifu":
                    return (*fallback, "The display file does not contain a single micrograph image.")
                map_axes = tuple(int(getattr(handle.header, name)) for name in ("mapc", "mapr", "maps"))
                if map_axes != (1, 2, 3):
                    return (*fallback, "The MRC column, row and section axes do not match the native image order.")
                image_shape = image.shape
                file_sampling = np.array([handle.voxel_size.y, handle.voxel_size.x], dtype=float)
                header_has_sampling = (np.isfinite(file_sampling) & (file_sampling > 0)).all()
                file_pixel = float(file_sampling[1]) if header_has_sampling else None
                if shape is not None:
                    height, width = image_shape
                    pick_aspect = shape[0] / shape[1]
                    if abs(height - pick_aspect * width) > max(1., pick_aspect):
                        return (*fallback, "The image aspect ratio disagrees with the pick coordinates.")
                    if pixel is not None and header_has_sampling:
                        pick_fov = np.asarray(shape) * pixel
                        image_fov = np.asarray(image_shape) * file_sampling
                        rounding_A = np.maximum(pixel, file_sampling)
                        if np.any(np.abs(image_fov - pick_fov) > rounding_A + 1e-5 * pick_fov):
                            return (*fallback, "The image field of view disagrees with the pick coordinates.")
                binned = _bin_mapped_micrograph(image, bin_factor)
        except (OSError, RuntimeError, TypeError, ValueError):
            return (*fallback, "The micrograph image could not be read.")
        else:
            try:
                display_pixel = infer_display_micrograph_pixel_size_A(
                    file_pixel_size_A=file_pixel, dataset_psize_A=pixel if shape in (None, image_shape) else None,
                    source_pixel_size_A=pixel, source_shape=shape, display_shape=image_shape,
                )
            except RuntimeError:
                display_pixel = None
            scale = float(np.mean(np.divide(image_shape, binned.shape)))
            processed = prepare_display_image(binned, pixel_size_A=(display_pixel or 0.) * scale,
                                              lowpass_resolution_A=lowpass_A, bin_factor=1)
            return processed, image_shape, display_pixel, ""
    return (*fallback, "The input has no micrograph image path.")


def _directors(x, y, a, b, length):
    import numpy as np

    magnitude = 2 * np.hypot(a, b)
    valid = magnitude > 0
    angle = .5 * np.arctan2(b[valid], a[valid])
    direction = .5 * length * np.column_stack((np.cos(angle), np.sin(angle)))
    center = np.column_stack((x[valid], y[valid]))
    return np.stack((center - direction, center + direction), axis=1), magnitude, valid


def _image_panel(axis, image, shape, pixel_size_A):
    from matplotlib import patheffects

    height, width = shape
    if image is not None:
        pixel_y, pixel_x = height / image.shape[0], width / image.shape[1]
        extent = (-.5 * pixel_x, width - .5 * pixel_x, height - .5 * pixel_y, -.5 * pixel_y)
        axis.imshow(image, cmap="gray", origin="upper", vmin=0., vmax=1., extent=extent)
    else:
        axis.set_facecolor("#e9edef")
        axis.text(.025, .97, "Particle positions only · no micrograph image", transform=axis.transAxes,
                  fontsize=8, color="#25374b", va="top", zorder=5,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": .97, "pad": 3})
    axis.set(xlim=(0., width), ylim=(height, 0.))
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#b5c4ce")
        spine.set_linewidth(.6)
    if pixel_size_A is not None:
        bar_A = nice_scale_bar_length(width * pixel_size_A)
        x_end, bar_y = .955 * width, .948 * height
        x_start = x_end - bar_A / pixel_size_A
        stroke = [patheffects.withStroke(linewidth=4.6, foreground="white")]
        axis.plot((x_start, x_end), (bar_y, bar_y), color="#17212a", linewidth=2.2, solid_capstyle="butt",
                  path_effects=stroke, zorder=6)
        axis.annotate(f"{format_angstrom(bar_A)} Å", ((x_start + x_end) / 2, bar_y), xytext=(0, 5),
                      textcoords="offset points", ha="center", va="bottom", color="#17212a", fontsize=8,
                      path_effects=[patheffects.withStroke(linewidth=2.8, foreground="white")], zorder=6)


def _colorbar(figure, axis, *, norm, cmap, ticks, label, extend):
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import FuncFormatter

    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis,
                          orientation="horizontal", shrink=.80, aspect=30, pad=.085, ticks=ticks, extend=extend)
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_angstrom(value)))
    bar.ax.tick_params(labelsize=9, length=3)
    bar.set_label(label, fontsize=9)


def _held_fixed(axis):
    axis.text(.5, .5, "Held fixed for this micrograph", transform=axis.transAxes,
              ha="center", va="center", fontsize=10, color="#25374b", zorder=5,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .96, "pad": 4})


def micrograph_ctf_figures(examples, *, defocus_scope, astigmatism_scope, bin_factor=4, lowpass_A=15.,
                           panel_width_in=5.):
    """Yield a figure and caption per micrograph, using shared scales over plotted sites."""
    import numpy as np

    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.figure import Figure

    if defocus_scope == astigmatism_scope == "fixed":
        return
    plot_data = []
    for example in examples:
        local_df = example.defocus_scope or defocus_scope
        local_astig = example.astigmatism_scope or astigmatism_scope
        active = ([0] if local_df != "fixed" else []) + ([1, 2] if local_astig != "fixed" else [])
        sites, values, rows = _site_values(example, active)
        if rows:
            plot_data.append((example, sites, values, rows, local_df, local_astig))
    dvalues = [values[:, 0] for _, _, values, _, local_df, _ in plot_data if local_df != "fixed"]
    avalues = [2. * np.hypot(values[:, 1], values[:, 2])
               for _, _, values, _, _, local_astig in plot_data if local_astig != "fixed"]
    if not dvalues and not avalues:
        return
    if not isinstance(bin_factor, (int, np.integer)) or bin_factor < 1 or not np.isfinite(panel_width_in) or panel_width_in <= 0:
        raise ValueError("Micrograph display binning and panel width must be positive")
    all_defocus = np.concatenate(dvalues) if dvalues else np.zeros(1)
    dmax = float(np.max(np.abs(all_defocus)))
    defocus_limit = auto_size_limit(all_defocus, "2sdev") or dmax or 1.
    all_magnitude = np.concatenate(avalues) if avalues else np.zeros(1)
    amax = float(np.max(all_magnitude))
    astig_limit = auto_size_limit(all_magnitude, "p98abs") or amax or 1.
    dnorm = TwoSlopeNorm(vmin=-defocus_limit, vcenter=0., vmax=defocus_limit)
    anorm = Normalize(0., astig_limit, clip=True)
    dcmap = build_colorblind_diverging_cmap()
    acmap = colormaps["viridis"]
    scopes = {"particle": "Per particle", "micrograph": "Shared micrograph", "fixed": "Held fixed"}

    for example, sites, values, rows, local_df, local_astig in plot_data:
        image, shape, pixel, fallback_reason = _display_image(example, bin_factor, lowpass_A)
        height, width = shape
        x, y = map_particle_coordinates_variant(sites[:, 0], sites[:, 1], width, height, "current")
        panels = int(bool(dvalues)) + int(bool(avalues))
        panel_height = panel_width_in * np.clip(height / width, .48, 1.15) + .85
        figure = Figure(figsize=(panels * panel_width_in, panel_height), dpi=145, layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        axes = iter(np.atleast_1d(figure.subplots(1, panels)))
        figure.suptitle(f"Micrograph {example.uid} · {rows:,} particles at {len(sites):,} sites", fontsize=13, fontweight="bold")
        if dvalues:
            axis = next(axes)
            _image_panel(axis, image, shape, pixel)
            axis.set_title(f"Mean defocus · {scopes.get(local_df, local_df)}", loc="left", fontsize=10)
            if local_df == "fixed":
                _held_fixed(axis)
            else:
                area = .57 * marker_area_from_deviation(np.abs(values[:, 0]), defocus_limit)
                axis.scatter(x, y, s=area, c=values[:, 0], cmap=dcmap, norm=dnorm, edgecolor="#26353d",
                             linewidth=.5, alpha=.87, zorder=3)
            _colorbar(figure, axis, norm=dnorm, cmap=dcmap, ticks=np.linspace(-defocus_limit, defocus_limit, 5),
                      label="Signed change in mean defocus (Å)", extend="both" if dmax > defocus_limit else "neither")
        if avalues:
            axis = next(axes)
            _image_panel(axis, image, shape, pixel)
            axis.set_title(f"Astigmatism · {scopes.get(local_astig, local_astig)}", loc="left", fontsize=10)
            if local_astig == "fixed":
                _held_fixed(axis)
            else:
                lines, magnitude, nonzero = _directors(x, y, values[:, 1], values[:, 2], .047 * min(width, height))
                axis.add_collection(LineCollection(lines, linewidths=3.7, colors="#1c2630", zorder=3, capstyle="round"))
                axis.add_collection(LineCollection(lines, linewidths=2.3, colors=acmap(anorm(magnitude[nonzero])), zorder=4,
                                                   capstyle="round"))
                axis.scatter(x[~nonzero], y[~nonzero], s=12., facecolor="none", edgecolor="#26353d", linewidth=.8, zorder=4)
            _colorbar(figure, axis, norm=anorm, cmap=acmap, ticks=np.linspace(0., astig_limit, 5),
                      label="Peak-to-peak astigmatism change (Å)", extend="max" if amax > astig_limit else "neither")
        caption = ("Scales are shared across the selected micrographs. Coincident picks are shown as one site, "
                   "using the average applied defocus and Cartesian astigmatism changes before display.")
        if local_astig != "fixed":
            caption += " Lines show the axis of the astigmatism change. Open circles indicate zero change."
        for name, requested, applied in (("Mean defocus", defocus_scope, local_df), ("Astigmatism", astigmatism_scope, local_astig)):
            if requested != applied:
                caption += f" {name} requested as {scopes.get(requested, requested).lower()}, applied as {scopes.get(applied, applied).lower()}."
        if fallback_reason:
            caption += f" {fallback_reason} The overlay uses the recorded particle coordinates."
        yield figure, caption


if __name__ == "__main__":
    raise SystemExit(main())
