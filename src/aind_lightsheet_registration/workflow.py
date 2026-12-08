"""Register a stitched fusion to a template, guided or constrained by traced segments, and place CCF on the brain.

Results go under one directory: ``prepared/`` (the brain at the working resolution), ``registration/`` (ANTs's
inputs, warped images and log), ``<transforms_name>/`` (the transforms and their sidecar, under the names IBL ephys
alignment preprocessing reads), ``label/`` (both sides of each label term), ``exclude/``, ``ccf_annotation/`` (CCF
structures on the template and the brain, and on the brain with paint segments applied) and ``run.json``. A brain with
normalize segments adds ``normalization/`` (the fit of ``N`` and its Jacobian) and ``prepared_normalized/`` (the brain
resampled through ``N``, which the second registration registers); its IBL pair has ``N`` folded into both warps.

A tracing's segments each trace CCF structures in the brain; :mod:`~aind_lightsheet_registration.segments` reads the
label map naming them. A segment's template side is the union of its structures' subtrees in the lateralized CCF
annotation, moved onto the template by the template -> CCF registration, and SyN matches the two sides.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import numpy as np
import SimpleITK as sitk
from aind_ants_transform_sidecar import Chain, StepAffine, StepField
from aind_atlas_terminology import Terminology
from aind_registration_utils.ants_cli import RegistrationConfig, SynRegistrationResult

from aind_lightsheet_registration.ccf import (
    ANNOTATION_BRAIN,
    ANNOTATION_BRAIN_PAINTED,
    ANNOTATION_TEMPLATE,
    COLOR_TABLE,
    CcfAtlas,
    check_hemispheres,
    compact_on,
    grid_like,
    mean_x,
    paint,
    signed_ids,
    write_color_table,
)
from aind_lightsheet_registration.frames import move_image, pipeline_to_zarr_transform
from aind_lightsheet_registration.normalize import (
    TRIM_MM,
    NormalizationError,
    ShapeNormalization,
    fit_normalization,
    through,
    trim_target,
)
from aind_lightsheet_registration.prepare import Normalization, brain_mask
from aind_lightsheet_registration.register import (
    SIDECAR_NAME,
    WORKING_SPACING_MM,
    LabelTerm,
    PreparedBrain,
    Template,
    prepare_brain,
    register_to_template,
    registration_config,
)
from aind_lightsheet_registration.segments import (
    Segment,
    Side,
    choose_hemisphere,
    left_fraction,
    match_segments,
    read_label_map,
    segment_masks,
    structure,
    template_side,
    tissue_fraction,
)

Frame = Literal["pipeline", "zarr"]
# a traced segment agrees with its structure after an unguided registration when its surface lies this close and
# they overlap at least this much; a small structure can sit within the distance at poor overlap
AGREE_MM = 0.1
AGREE_DICE = 0.7
# quantile of the surface distances compared with it
AGREE_QUANTILE = 0.9
# as write_label_terms requires of label terms; a bleed lies in tissue
MIN_EXCLUDE_IN_TISSUE = 0.5
# IBL preprocessing finds the brain -> template transforms by these names
IBL_NAMES = {
    "affine": ("reg_0GenericAffine.mat", "ls_to_template_SyN_0GenericAffine.mat"),
    "warp": ("reg_1Warp.nii.gz", "ls_to_template_SyN_1Warp.nii.gz"),
    "inverse_warp": ("reg_1InverseWarp.nii.gz", "ls_to_template_SyN_1InverseWarp.nii.gz"),
}
# a normalized brain's second registration maps the normalized brain, not the brain; it keeps these names, and IBL's
# names get the brain's own pair, with N folded into the warps
NORMALIZED_NAMES = {
    "affine": ("reg_0GenericAffine.mat", "normalized_to_template_SyN_0GenericAffine.mat"),
    "warp": ("reg_1Warp.nii.gz", "normalized_to_template_SyN_1Warp.nii.gz"),
    "inverse_warp": ("reg_1InverseWarp.nii.gz", "normalized_to_template_SyN_1InverseWarp.nii.gz"),
}
NORMALIZED_SIDECAR = "normalized_to_template_transform_information.json"
NORMALIZATION_WARP = "ls_normalization_Warp.nii.gz"
NORMALIZATION_INVERSE_WARP = "ls_normalization_InverseWarp.nii.gz"
CHAIN = "ls_to_template_transform_chain.json"


# a normalize target's weight beside the image metric's 1, apart from the trace terms' share: the target only
# repeats where the unguided registration put the structure, so it need not yield to traces of other structures
NORMALIZE_WEIGHT = 0.5


class InputError(ValueError):
    """The run's inputs contradict each other or the data; raised before preparing the brain where it can be."""


@dataclass(frozen=True)
class Tracing:
    """A label image of segments traced in the brain, and the structures they trace.

    Attributes
    ----------
    image : Path
        A Slicer ``.seg.nrrd`` or any label volume.
    label_map : Path or None
        CSV naming each segment's structures and role; see :mod:`~aind_lightsheet_registration.segments`.
    structures : tuple of str
        Without a label map, the structures the whole image traces: acronyms, MBA ids or annotation values.
    weight : float
        The label terms' weight together, beside the image metric's 1: ANTs scales each metric's gradient to unit
        length before weighting, so the terms take ``weight / (1 + weight)`` of every SyN update however close
        they already fit. A label map's weights split it between segments.
    agree_mm : float
        A segment whose surface lies within this of its structure's after an unguided registration, at a Dice of
        at least ``agree_dice``, gets no term; 0 gives every segment one.
    agree_dice : float
        The overlap a segment within ``agree_mm`` needs to get no term; 0 judges by distance alone.
    """

    image: Path
    label_map: Path | None = None
    structures: tuple[str, ...] = ()
    weight: float = 0.3
    agree_mm: float = AGREE_MM
    agree_dice: float = AGREE_DICE


def label_segments(tracing: Tracing | None, terminology: Terminology) -> tuple[list[Segment], dict[str, sitk.Image]]:
    """Read a tracing's segments and their masks, checking the map against the image.

    Raises
    ------
    InputError
        If the map and image disagree, a structure does not resolve, or neither a map nor structures are given.
    """
    if tracing is None:
        return [], {}
    if tracing.label_map is not None and tracing.structures:
        raise InputError("give a label map or structures, not both")
    image = sitk.ReadImage(str(tracing.image))
    try:
        if tracing.label_map is not None:
            segments = read_label_map(tracing.label_map, terminology)
            masks = segment_masks(image)
            match_segments(segments, masks)
            return segments, masks
        if not tracing.structures:
            raise InputError("a tracing needs a label map or structures")
        terms = tuple(structure(terminology, t) for t in tracing.structures)
    except (LookupError, ValueError) as err:
        raise InputError(str(err)) from err
    name = "+".join(t.abbreviation for t in terms)
    single = image if image.GetNumberOfComponentsPerPixel() == 1 else segment_any(image)
    return [Segment(name, terms)], {name: sitk.Cast(single != 0, sitk.sitkUInt8)}


def segment_any(image: sitk.Image) -> sitk.Image:
    """Return where any layer of a multi-layer label image is nonzero."""
    layers = [sitk.VectorIndexSelectionCast(image, i) != 0 for i in range(image.GetNumberOfComponentsPerPixel())]
    union: sitk.Image = layers[0]
    for layer in layers[1:]:
        union = union | layer
    return union


def to_zarr_frame(image: sitk.Image, frame: Frame, zarr_uri: str, nd_metadata: dict[str, Any]) -> sitk.Image:
    """Move an image drawn in ``frame`` into the Zarr frame."""
    if frame == "zarr":
        return image
    return move_image(image, pipeline_to_zarr_transform(zarr_uri, nd_metadata, nd_metadata["processing"]))


def tissue_midline(mask_path: Path) -> float:
    """Return the physical x of a tissue mask's centroid, the brain's left-right midline."""
    mask = sitk.ReadImage(str(mask_path))
    return mean_x(mask, sitk.GetArrayViewFromImage(mask) != 0)


def label_terms(
    segments: list[Segment],
    masks: dict[str, sitk.Image],
    out: Path,
    *,
    atlas: CcfAtlas,
    template_ccf: sitk.Image,
    midline_x: float,
) -> tuple[list[LabelTerm], dict[str, Side]]:
    """Write both sides of each traced segment's term into ``out``; return the terms and each one's hemisphere.

    Each term's weight is its segment's relative weight; :func:`share_weight` turns them into ANTs weights.

    ``masks`` are in the Zarr frame. A segment lying on one side of the brain's midline traces one hemisphere, so
    its template side keeps only that one.
    """
    out.mkdir(parents=True, exist_ok=True)
    signed_image = signed_ids(template_ccf, atlas.values)
    check_hemispheres(signed_image)
    signed = sitk.GetArrayFromImage(signed_image)
    terms, sides = [], {}
    for segment in segments:
        if segment.role != "trace":
            continue
        mask = masks[segment.name]
        side = choose_hemisphere(segment, left_fraction(mask, midline_x))
        inside = template_side(signed, atlas.terminology, segment, side)
        structures = ", ".join(t.abbreviation for t in segment.structures)
        print(f"segment {segment.name}: {structures}, {side}", flush=True)
        brain_side = out / f"{segment.slug}_brain_zarr_frame.nii.gz"
        sitk.WriteImage(mask, str(brain_side), useCompression=True)
        structure_image = sitk.GetImageFromArray(inside.astype(np.uint8))
        structure_image.CopyInformation(template_ccf)
        template_path = out / f"{segment.slug}_template.nii.gz"
        sitk.WriteImage(structure_image, str(template_path), useCompression=True)
        terms.append(LabelTerm(segment.slug, template_path, brain_side, weight=segment.weight or 1.0))
        sides[segment.name] = side
    return terms, sides


@dataclass(frozen=True)
class Agreement:
    """How closely a traced segment fits its structure through a registration.

    Attributes
    ----------
    surface_mm : float
        The :data:`AGREE_QUANTILE` quantile of the distances from each one's surface to the other's.
    dice : float
        Overlap of the two on the template's annotation grid.
    """

    surface_mm: float
    dice: float

    def agrees(self, tracing: Tracing) -> bool:
        """Whether the fit is close enough, by ``tracing``'s thresholds, that a term would only push noise."""
        return self.surface_mm <= tracing.agree_mm and self.dice >= tracing.agree_dice


def measure_agreement(term: LabelTerm, result: SynRegistrationResult, *, ants_path: Path | None = None) -> Agreement:
    """Move a term's brain side onto its template side through ``result`` and compare their surfaces."""
    exe = str(ants_path / "antsApplyTransforms") if ants_path else "antsApplyTransforms"
    with tempfile.TemporaryDirectory() as tmp:
        moved = Path(tmp) / "brain_side_on_template.nii.gz"
        args = [exe, "-d", "3", "-i", str(term.brain), "-r", str(term.template), "-o", str(moved), "-n", "Linear"]
        # the template is fixed, so the forward chain resamples the brain onto it
        subprocess.run([*args, "-t", str(result.warp), "-t", str(result.affine)], check=True)
        brain = sitk.ReadImage(str(moved), sitk.sitkFloat32) >= 0.5
    template = sitk.ReadImage(str(term.template), sitk.sitkUInt8) != 0
    both = sitk.GetArrayFromImage(brain | template)
    window = [(int(h.min()), int(h.max())) for h in np.nonzero(both)]
    if not window:
        return Agreement(surface_mm=float("inf"), dice=0.0)
    pad = 8
    start = [max(lo - pad, 0) for lo, _ in window[::-1]]
    stop = [min(hi + pad + 1, n) for (_, hi), n in zip(window[::-1], template.GetSize(), strict=True)]
    size = [b - a for a, b in zip(start, stop, strict=True)]
    brain, template = (sitk.RegionOfInterest(m, size, start) for m in (brain, template))
    a, b = (sitk.GetArrayFromImage(m).astype(bool) for m in (brain, template))
    if not a.any():
        return Agreement(surface_mm=float("inf"), dice=0.0)
    distances = []
    for mask, other in ((brain, template), (template, brain)):
        surface = sitk.GetArrayFromImage(sitk.LabelContour(sitk.Cast(mask, sitk.sitkUInt8))) != 0
        to_other = sitk.SignedMaurerDistanceMap(
            other, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
        )
        distances.append(np.abs(sitk.GetArrayViewFromImage(to_other)[surface]))
    surface_mm = float(np.quantile(np.concatenate(distances), AGREE_QUANTILE))
    dice = float(2 * (a & b).sum() / (a.sum() + b.sum()))
    return Agreement(surface_mm=surface_mm, dice=dice)


def share_weight(terms: list[LabelTerm], weight: float) -> list[LabelTerm]:
    """Split ``weight`` between terms in proportion to their relative weights, so more terms take no more share."""
    total = sum(t.weight for t in terms)
    return [replace(t, weight=weight * t.weight / total) for t in terms]


def excluded_tissue(named: dict[str, sitk.Image], out: Path, tissue: sitk.Image) -> Path | None:
    """Write the union of masks of tissue no metric may sample, in the Zarr frame; ``None`` if there are none.

    Each mask must lie mostly in tissue: one in the wrong frame would otherwise exclude nothing, or the wrong place,
    without failing.

    Raises
    ------
    InputError
        Naming every mask mostly outside tissue.
    """
    if not named:
        return None
    check_in_tissue({f"exclude {name}": part for name, part in named.items()}, tissue)
    parts = list(named.values())
    union = parts[0]
    for part in parts[1:]:
        # masks from different files may sit on different grids
        union = union | sitk.Resample(part, union, sitk.Transform(), sitk.sitkNearestNeighbor)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "exclude_zarr_frame.nii.gz"
    sitk.WriteImage(union, str(path), useCompression=True)
    return path


def check_in_tissue(named: dict[str, sitk.Image], tissue: sitk.Image) -> None:
    """Refuse masks lying mostly outside tissue, as one drawn in another frame does.

    Raises
    ------
    InputError
        Naming every such mask.
    """
    errors = []
    for name, part in named.items():
        fraction = tissue_fraction(part, tissue)
        if fraction < MIN_EXCLUDE_IN_TISSUE:
            errors.append(f"{name} has {fraction:.0%} of its voxels in tissue; was it drawn in this frame?")
    if errors:
        raise InputError("; ".join(errors))


def x_coordinate(image: sitk.Image) -> np.ndarray:
    """Return each voxel's physical x as a zyx array, broadcast along axes x does not depend on."""
    direction = np.reshape(image.GetDirection(), (3, 3))
    x: np.ndarray = np.full((1, 1, 1), image.GetOrigin()[0])
    for axis, size in enumerate(image.GetSize()):
        step = direction[0, axis] * image.GetSpacing()[axis]
        if abs(step) > 1e-12:
            shape = [1, 1, 1]
            shape[2 - axis] = size
            x = x + step * np.arange(size).reshape(shape)
    return x


def paint_annotation(
    brain_ccf: sitk.Image,
    segments: list[Segment],
    masks: dict[str, sitk.Image],
    atlas: CcfAtlas,
    midline_x: float,
) -> tuple[sitk.Image, list[dict[str, Any]]]:
    """Paint each paint segment's structure over the brain's CCF annotation; return it and what each changed.

    A segment on one side of the midline paints that hemisphere, as the label map may also say; a segment spanning
    both paints each voxel by the side it lies on.
    """
    compact = sitk.GetArrayFromImage(brain_ccf)
    x = x_coordinate(brain_ccf)
    spacing = brain_ccf.GetSpacing()[0]
    records = []
    for segment in segments:
        if segment.role != "paint":
            continue
        (term,) = segment.structures
        mask = masks[segment.name]
        side = choose_hemisphere(segment, left_fraction(mask, midline_x))
        left = x > midline_x if side == "both" else np.array(side == "left")
        fraction = sitk.Resample(
            sitk.Cast(mask != 0, sitk.sitkFloat32), brain_ccf, sitk.Transform(), sitk.sitkLinear, 0.0
        )
        inside = sitk.GetArrayViewFromImage(fraction) >= 0.5
        if not inside.any():
            raise InputError(f"segment {segment.name!r} covers no voxel of the brain's annotation grid")
        changed = paint(compact, inside, left, atlas, term, spacing_mm=spacing)
        print(f"segment {segment.name}: painted {term.abbreviation}, {side}", flush=True)
        records.append(
            {
                "segment": segment.name,
                "structure": term.identifier,
                "hemisphere": side,
                "voxels_painted": changed.painted,
                "voxels_vacated": changed.vacated,
            }
        )
    painted = sitk.GetImageFromArray(compact)
    painted.CopyInformation(brain_ccf)
    return painted, records


def move_to_ibl_layout(
    registration: Path,
    out: Path,
    names: dict[str, tuple[str, str]] = IBL_NAMES,
    sidecar_name: str = SIDECAR_NAME,
) -> None:
    """Move the transforms and their sidecar into ``out``, by default under IBL's names."""
    out.mkdir(parents=True, exist_ok=True)
    sidecar = json.loads((registration / SIDECAR_NAME).read_text())
    for stage, (old, new) in names.items():
        if sidecar["transform"][stage] != old:
            raise ValueError(f"{SIDECAR_NAME} names {sidecar['transform'][stage]}")
        (registration / old).rename(out / new)
        sidecar["transform"][stage] = new
    (out / sidecar_name).write_text(json.dumps(sidecar))
    (registration / SIDECAR_NAME).unlink()


def brain_to_template_args(transforms: Path) -> list[str]:
    """Return the ``-t`` arguments mapping brain points to template points; the template is fixed, so inverted."""
    return [f"[{transforms / IBL_NAMES['affine'][1]},1]", str(transforms / IBL_NAMES["inverse_warp"][1])]


def deliver_transforms(
    registration: Path, transforms: Path, fit: ShapeNormalization | None, *, ants_path: Path | None = None
) -> None:
    """Move the final registration's transforms into ``transforms`` under IBL's names.

    A normalized brain's registration maps the normalized brain, so it is kept under :data:`NORMALIZED_NAMES` beside
    ``N`` and a chain, and IBL's names get the brain's own pair: the same affine ``A`` with ``N`` folded into each
    warp. Brain points then go ``A⁻¹`` then ``W⁻¹ ∘ A⁻¹ ∘ N⁻¹ ∘ A``, the chain ``N⁻¹, A⁻¹, W⁻¹`` exactly up to
    resampling the fields once, so readers of the plain pair need no change.
    """
    if fit is None:
        move_to_ibl_layout(registration, transforms)
        return
    move_to_ibl_layout(registration, transforms, NORMALIZED_NAMES, NORMALIZED_SIDECAR)
    shutil.copy(fit.warp, transforms / NORMALIZATION_WARP)
    shutil.copy(fit.inverse_warp, transforms / NORMALIZATION_INVERSE_WARP)
    write_chain(transforms)
    affine, warp, inverse = (transforms / NORMALIZED_NAMES[k][1] for k in ("affine", "warp", "inverse_warp"))
    n_warp, n_inverse = transforms / NORMALIZATION_WARP, transforms / NORMALIZATION_INVERSE_WARP
    shutil.copy(affine, transforms / IBL_NAMES["affine"][1])
    # antsApplyTransforms applies its -t arguments left to right; each warp keeps its own grid
    compose_field(transforms / IBL_NAMES["warp"][1], warp, [warp, affine, n_warp, f"[{affine},1]"], ants_path)
    compose_field(
        transforms / IBL_NAMES["inverse_warp"][1], inverse, [affine, n_inverse, f"[{affine},1]", inverse], ants_path
    )
    sidecar = json.loads((transforms / NORMALIZED_SIDECAR).read_text())
    # N resampled the brain onto its own grid, so the normalized brain's domain is the brain's
    for stage, (_, name) in IBL_NAMES.items():
        sidecar["transform"][stage] = name
    (transforms / SIDECAR_NAME).write_text(json.dumps(sidecar))


def compose_field(out: Path, reference: Path, steps: list[str | Path], ants_path: Path | None = None) -> Path:
    """Write ``steps``, in ``antsApplyTransforms`` order, as one displacement field on ``reference``'s grid."""
    exe = str(ants_path / "antsApplyTransforms") if ants_path else "antsApplyTransforms"
    args = [exe, "-d", "3", "-r", str(reference), "-o", f"[{out},1]"]
    subprocess.run([*args, *(a for step in steps for a in ("-t", str(step)))], check=True, stdout=subprocess.DEVNULL)
    return out


def write_chain(transforms: Path) -> Path:
    """Write the two point maps of a normalized brain, each in ``antsApplyTransforms`` order (first applied first).

    ``template_to_brain`` resamples a brain image onto the template; ``brain_to_template`` carries brain points, and
    the CCF annotation onto the brain.
    """
    affine, warp, inverse = (NORMALIZED_NAMES[k][1] for k in ("affine", "warp", "inverse_warp"))
    chains = {
        "template_to_brain": Chain(
            steps=[
                StepField(file=warp, role="forward"),
                StepAffine(file=affine),
                StepField(file=NORMALIZATION_WARP, role="forward"),
            ]
        ),
        "brain_to_template": Chain(
            steps=[
                StepField(file=NORMALIZATION_INVERSE_WARP, role="inverse"),
                StepAffine(file=affine, invert=True),
                StepField(file=inverse, role="inverse"),
            ]
        ),
    }
    path = transforms / CHAIN
    record = {"frame": "LPS", "units": "mm", **{k: c.model_dump() for k, c in chains.items()}}
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


@dataclass(frozen=True)
class NormalizedBrain:
    """What the second registration reads: the brain resampled through ``N`` if there is one, else as prepared."""

    fit: ShapeNormalization | None
    prepared: PreparedBrain
    exclude: Path | None
    terms: list[LabelTerm]
    targets: list[LabelTerm]
    records: list[dict[str, Any]]


def normalize_brain(
    segments: list[Segment],
    masks: dict[str, sitk.Image],
    prepared: PreparedBrain,
    unguided: Path,
    out: Path,
    *,
    atlas: CcfAtlas | None,
    exclude: Path | None,
    terms: list[LabelTerm],
    template_ccf: sitk.Image | None = None,
    threads: int | None = None,
    ants_path: Path | None = None,
) -> NormalizedBrain:
    """Fit ``N`` to the normalize segments and resample the brain, the exclusion mask and label terms through it.

    Without normalize segments everything passes through unchanged. Each segment's target is its structures in the
    CCF that the unguided registration in ``unguided`` places on the brain, on the annotation's grid; ``masks`` are in
    the Zarr frame. Each target also becomes a label term against its structures on ``template_ccf``, at the
    segment's relative weight: the image metric alone fits a normal-sized structure to the normalized brain, which
    gives back the part of the target the unguided registration had already stretched toward the damage.
    """
    if not any(s.role == "normalize" for s in segments):
        return NormalizedBrain(None, prepared, exclude, terms, [], [])
    if atlas is None:
        raise InputError("normalize segments need the CCF atlas")
    if template_ccf is None:
        raise InputError("normalize segments need the CCF annotation on the template")
    template_signed = sitk.GetArrayFromImage(signed_ids(template_ccf, atlas.values))
    grid = grid_like(prepared.corrected, atlas.spacing_mm)
    to_template = [f"[{unguided / 'reg_0GenericAffine.mat'},1]", str(unguided / "reg_1InverseWarp.nii.gz")]
    placed = compact_on(atlas, grid, to_template, ants_path=ants_path)
    signed = sitk.GetArrayFromImage(signed_ids(placed, atlas.values))
    midline = tissue_midline(prepared.mask)
    fit_dir = out / "normalization"
    fit_dir.mkdir(parents=True, exist_ok=True)
    voxel_mm3 = float(np.prod(grid.GetSpacing()))
    pairs, records, target_terms = [], [], []
    for segment in segments:
        if segment.role != "normalize":
            continue
        mask = masks[segment.name]
        side = choose_hemisphere(segment, left_fraction(mask, midline))
        target = sitk.GetImageFromArray(template_side(signed, atlas.terminology, segment, side).astype(np.uint8))
        target.CopyInformation(grid)
        fraction = sitk.Resample(sitk.Cast(mask != 0, sitk.sitkFloat32), grid, sitk.Transform(), sitk.sitkLinear, 0.0)
        source = sitk.Cast(fraction >= 0.5, sitk.sitkUInt8)
        volumes = {
            k: float(sitk.GetArrayViewFromImage(m).sum()) * voxel_mm3
            for k, m in (("source", source), ("target", target))
        }
        if not volumes["source"] or not volumes["target"]:
            empty = "segment" if not volumes["source"] else "its structures' CCF on the brain"
            raise InputError(f"normalize segment {segment.name!r}: {empty} is empty on the annotation grid")
        sitk.WriteImage(source, str(fit_dir / f"{segment.slug}_source.nii.gz"), useCompression=True)
        sitk.WriteImage(target, str(fit_dir / f"{segment.slug}_target.nii.gz"), useCompression=True)
        structure = sitk.GetImageFromArray(
            template_side(template_signed, atlas.terminology, segment, side).astype(np.uint8)
        )
        structure.CopyInformation(template_ccf)
        sitk.WriteImage(structure, str(fit_dir / f"{segment.slug}_template.nii.gz"), useCompression=True)
        target_path, template_path = (fit_dir / f"{segment.slug}_{k}.nii.gz" for k in ("target", "template"))
        target_terms.append(
            LabelTerm(f"{segment.slug}_target", template_path, target_path, weight=segment.weight or 1.0)
        )
        trimmed = sitk.Cast((target != 0) & (trim_target(source, target) == 0), sitk.sitkUInt8)
        volumes["trimmed"] = float(sitk.GetArrayViewFromImage(trimmed).sum()) * voxel_mm3
        if volumes["trimmed"] >= volumes["target"]:
            raise InputError(
                f"normalize segment {segment.name!r}: no CCF voxel lies within {TRIM_MM} mm of the traced segment"
            )
        if volumes["trimmed"]:
            sitk.WriteImage(trimmed, str(fit_dir / f"{segment.slug}_trimmed.nii.gz"), useCompression=True)
            target = sitk.Cast((target != 0) & (trimmed == 0), sitk.sitkUInt8)
        print(f"segment {segment.name}: normalize {volumes['source']:.2f} mm3 to {volumes['target']:.2f} mm3, {side}; "
              f"{volumes['trimmed']:.3f} mm3 of target trimmed, farther than {TRIM_MM} mm from the trace",
              flush=True)  # fmt: skip
        pairs.append((source, target))
        records.append(
            {
                "segment": segment.name,
                "structures": [t.identifier for t in segment.structures],
                "hemisphere": side,
                "source_mm3": round(volumes["source"], 3),
                "target_mm3": round(volumes["target"], 3),
                "trimmed_mm3": round(volumes["trimmed"], 4),
            }
        )
    try:
        fit = fit_normalization(pairs, fit_dir, threads=threads, ants_path=ants_path)
    except NormalizationError as err:
        raise InputError(f"{err}; check the normalize segments against {fit_dir}") from err
    print(f"normalization: {json.dumps(fit.record())}", flush=True)
    moved = out / "prepared_normalized"
    corrected = through(prepared.corrected, fit.warp, moved / "brain_n4.nii.gz", label=False, ants_path=ants_path)
    normalized = PreparedBrain(
        downsampled=corrected,
        corrected=corrected,
        normalized=through(
            prepared.normalized, fit.warp, moved / "brain_normalized.nii.gz", label=False, ants_path=ants_path
        ),
        mask=through(prepared.mask, fit.warp, moved / "brain_mask.nii.gz", label=True, ants_path=ants_path),
        front_end=moved / "front_end.json",
    )
    shutil.copy(prepared.front_end, normalized.front_end)
    moved_exclude = None
    if exclude is not None:
        moved_exclude = through(exclude, fit.warp, exclude.with_name("exclude_normalized_zarr_frame.nii.gz"),
                                label=True, ants_path=ants_path)  # fmt: skip
    moved_terms = [
        replace(
            t,
            brain=through(
                t.brain,
                fit.warp,
                t.brain.with_name(f"{t.name}_brain_normalized.nii.gz"),
                label=True,
                ants_path=ants_path,
            ),
        )
        for t in terms
    ]
    return NormalizedBrain(fit, normalized, moved_exclude, moved_terms, target_terms, records)


def register_fusion(
    zarr_uri: str,
    nd_metadata: dict[str, Any],
    out: Path,
    *,
    template_image: Path,
    template_normalization: Normalization = "percentile",
    atlas: CcfAtlas | None = None,
    tracing: Tracing | None = None,
    exclude_mask: Path | None = None,
    frame: Frame = "pipeline",
    config: RegistrationConfig | None = None,
    write_annotation: bool = True,
    orientation_check: bool = True,
    transforms_name: str = "ccf",
    threads: int | None = None,
    ants_path: Path | None = None,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare a fused channel, register it to a template, and write CCF on the brain.

    Parameters
    ----------
    zarr_uri : str
        Path or URI of the fused OME-Zarr channel.
    nd_metadata : dict
        Asset metadata holding ``acquisition`` and, for pipeline-frame masks, ``processing``.
    out : Path
        Directory for every output; created if missing.
    template_image : Path
        Template at :data:`~aind_lightsheet_registration.register.WORKING_SPACING_MM`; its tissue mask is Otsu's.
    template_normalization : {"iqr", "percentile"}
        The template's intensity convention.
    atlas : CcfAtlas or None
        CCF annotation and template -> CCF registration; needed by a traced segment and the CCF annotation output.
    tracing : Tracing or None
        Segments traced in the brain.
    exclude_mask : Path or None
        Mask of tissue no metric may sample, e.g. a bleed.
    frame : {"pipeline", "zarr"}
        Frame ``tracing`` and ``exclude_mask`` were drawn in: the pipeline's prep_n4bias, or this package's.
    config : RegistrationConfig or None
        ANTs settings; ``None`` uses :func:`~aind_lightsheet_registration.register.registration_config`.
    write_annotation : bool
        Write ``ccf_annotation/``: CCF on the template and on the brain, with a 3D Slicer color table.
    orientation_check : bool
        Refuse a brain that fits the template far better under another axis rotation of its directions.
    transforms_name : str
        Directory under ``out`` for the transforms, e.g. ``ccf_<channel>`` as IBL expects.
    threads : int or None
        ITK and dask thread count; ``None`` leaves the defaults.
    ants_path : Path or None
        Directory holding the ANTs binaries.
    record : dict or None
        Merged into ``run.json``.

    Returns
    -------
    dict
        What ``run.json`` holds.

    Raises
    ------
    InputError
        If the inputs contradict each other or the data, before the brain is prepared where possible.
    """
    if config is None:
        config = registration_config()
    terminology = atlas.terminology if atlas is not None else None
    if tracing is not None and terminology is None:
        raise InputError("a tracing needs the CCF atlas")
    segments, masks = label_segments(tracing, terminology) if terminology is not None else ([], {})
    traced = [s for s in segments if s.role == "trace"]
    painting = [s for s in segments if s.role == "paint"]
    normalizing = [s for s in segments if s.role == "normalize"]
    if painting and not write_annotation:
        raise InputError("paint segments edit the CCF annotation on the brain, which write_annotation turns off")
    out.mkdir(parents=True, exist_ok=True)

    # the template is shipped without a tissue mask; Otsu is what registrations to it used
    template_mask = out / "template_mask.nii.gz"
    sitk.WriteImage(
        brain_mask(sitk.ReadImage(str(template_image), sitk.sitkFloat32), method="otsu"), str(template_mask)
    )
    template = Template(template_image, template_mask, normalization=template_normalization)
    compute = {"num_workers": threads} if threads else None
    prepared = prepare_brain(
        zarr_uri,
        nd_metadata,
        out / "prepared",
        target_spacing_mm=WORKING_SPACING_MM,
        normalization=template_normalization,
        compute_kwargs=compute,
    )
    template_ccf = None
    if atlas is not None and (traced or normalizing or write_annotation):
        template_ccf = compact_on(atlas, grid_like(template_image, atlas.spacing_mm), ants_path=ants_path)
    masks = {name: to_zarr_frame(mask, frame, zarr_uri, nd_metadata) for name, mask in masks.items()}
    labels: list[LabelTerm] = []
    sides: dict[str, Side] = {}
    painted_records: list[dict[str, Any]] = []
    if traced:
        assert atlas is not None and template_ccf is not None and tracing is not None
        try:
            labels, sides = label_terms(
                segments,
                masks,
                out / "label",
                atlas=atlas,
                template_ccf=template_ccf,
                midline_x=tissue_midline(prepared.mask),
            )
        except (LookupError, ValueError) as err:
            raise InputError(str(err)) from err
    excluded = {f"segment {s.name!r}": masks[s.name] for s in segments if s.role == "exclude"}
    if exclude_mask is not None:
        excluded[exclude_mask.name] = sitk.Cast(
            to_zarr_frame(sitk.ReadImage(str(exclude_mask)), frame, zarr_uri, nd_metadata) != 0, sitk.sitkUInt8
        )
    tissue = sitk.ReadImage(str(prepared.mask), sitk.sitkUInt8)
    check_in_tissue({f"segment {s.name!r}": masks[s.name] for s in painting + normalizing}, tissue)
    exclude = excluded_tissue(excluded, out / "exclude", tissue)

    def register(
        terms: list[LabelTerm], check: bool, brain: PreparedBrain = prepared, excluded: Path | None = exclude
    ) -> SynRegistrationResult:
        return register_to_template(
            brain,
            template,
            out / "registration",
            config=config,
            labels=terms,
            exclude=excluded,
            orientation_check=check,
            threads=threads,
            ants_path=ants_path,
        )

    # a term on a segment the image metric already fits would only push noise, so terms go to the misfit ones
    result = register([], orientation_check)
    durations = [result.duration_seconds]
    agreement = {term.name: measure_agreement(term, result, ants_path=ants_path) for term in labels}
    misfit = {name for name, fit in agreement.items() if tracing is None or not fit.agrees(tracing)}
    for segment, term in zip(traced, labels, strict=True):
        fit = agreement[term.name]
        verdict = "misfit, term added" if term.name in misfit else "agrees, no term"
        print(f"segment {segment.name}: surface {fit.surface_mm:.2f} mm, Dice {fit.dice:.2f}, {verdict}", flush=True)
    kept = [t for t in labels if t.name in misfit]
    weights: dict[str, float] = {}
    second: NormalizedBrain | None = None
    if kept or normalizing:
        shutil.move(out / "registration", out / "registration_unguided")
        second = normalize_brain(
            segments,
            masks,
            prepared,
            out / "registration_unguided",
            out,
            atlas=atlas,
            exclude=exclude,
            terms=kept,
            template_ccf=template_ccf,
            threads=threads,
            ants_path=ants_path,
        )
        shared = share_weight(second.terms, tracing.weight) if tracing else []
        shared += share_weight(second.targets, NORMALIZE_WEIGHT)
        weights = {t.name: t.weight for t in shared}
        # the unguided registration checked the axes
        result = register(shared, False, second.prepared, second.exclude)
        durations.append(result.duration_seconds)
    shape_fit = None if second is None else second.fit
    transforms = out / transforms_name
    deliver_transforms(out / "registration", transforms, shape_fit, ants_path=ants_path)
    if atlas is not None and template_ccf is not None and write_annotation:
        annotation = out / "ccf_annotation"
        annotation.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(template_ccf, str(annotation / ANNOTATION_TEMPLATE), useCompression=True)
        brain_grid = grid_like(prepared.corrected, atlas.spacing_mm)
        to_template = brain_to_template_args(transforms)
        brain_ccf = compact_on(atlas, brain_grid, to_template, ants_path=ants_path)
        sitk.WriteImage(brain_ccf, str(annotation / ANNOTATION_BRAIN), useCompression=True)
        write_color_table(atlas, annotation / COLOR_TABLE)
        if painting:
            try:
                painted, painted_records = paint_annotation(
                    brain_ccf, segments, masks, atlas, tissue_midline(prepared.mask)
                )
            except (LookupError, ValueError) as err:
                raise InputError(str(err)) from err
            sitk.WriteImage(painted, str(annotation / ANNOTATION_BRAIN_PAINTED), useCompression=True)

    full_record = {
        **(record or {}),
        "template": str(template_image),
        "template_normalization": template_normalization,
        "label_mask": None if tracing is None else str(tracing.image),
        "label_map": None if tracing is None or tracing.label_map is None else str(tracing.label_map),
        "label_weight": None if tracing is None else tracing.weight,
        "labels": [
            {
                "segment": s.name,
                "structures": [t.identifier for t in s.structures],
                "hemisphere": sides[s.name],
                "unguided_surface_mm": _finite(agreement[term.name].surface_mm),
                "unguided_dice": round(agreement[term.name].dice, 3),
                "weight": weights.get(term.name),
            }
            for s, term in zip(traced, labels, strict=True)
        ],
        "excluded_segments": [s.name for s in segments if s.role == "exclude"],
        "painted": painted_records,
        "normalized": [] if second is None else second.records,
        "normalization": None if shape_fit is None else shape_fit.record(),
        "exclude_mask": None if exclude_mask is None else str(exclude_mask),
        "ccf_terminology": None if terminology is None else terminology.version,
        "syn_update_field_variance": None if config.syn is None else config.syn.update_field_variance,
        "syn_total_field_variance": None if config.syn is None else config.syn.total_field_variance,
        "label_frame": frame if traced or exclude or painting or normalizing else None,
        "ccf_annotation": template_ccf is not None and write_annotation,
        "aind_lightsheet_registration": version("aind-lightsheet-registration"),
        "aind_atlas_terminology": version("aind-atlas-terminology"),
        "duration_minutes": round(sum(durations) / 60, 1),
    }
    (out / "run.json").write_text(json.dumps(full_record, indent=2) + "\n")
    return full_record


def _finite(value: float) -> float | None:
    return round(value, 3) if np.isfinite(value) else None
