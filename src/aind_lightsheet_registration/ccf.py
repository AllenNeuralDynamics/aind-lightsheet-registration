"""Place the lateralized CCF annotation on a template and, through a registration, on a brain.

The annotation is compacted: its voxels hold indices into a table of CCF annotation values, negated in the left
hemisphere, stored beside it as ``<stem>_unique_vals.npz``.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from aind_atlas_terminology import Term, Terminology, lateral
from aind_atlas_terminology.export import slicer_color_table
from scipy import ndimage

ANNOTATION_TEMPLATE = "ccf_annotation_template.nii.gz"
ANNOTATION_BRAIN = "ccf_annotation_brain_zarr_frame.nii.gz"
COLOR_TABLE = "ccf_annotation.ctbl"
ANNOTATION_BRAIN_PAINTED = "ccf_annotation_brain_zarr_frame_painted.nii.gz"
# how far from a painted segment the structure's own CCF voxels are given to their neighbors
PAINT_RADIUS_MM = 0.5


@dataclass(frozen=True)
class CcfAtlas:
    """A compacted lateralized CCF annotation and the template -> CCF registration.

    Attributes
    ----------
    annotation : Path
        Compacted annotation, named ``*_compact.nrrd`` beside its ``*_unique_vals.npz`` table.
    template_to_ccf : Path
        Directory holding ``syn_0GenericAffine.mat`` and ``syn_1InverseWarp.nii.gz``, CCF fixed.
    terminology : Terminology
        Terminology whose annotation values the table holds.
    """

    annotation: Path
    template_to_ccf: Path
    terminology: Terminology

    @cached_property
    def values(self) -> np.ndarray:
        """Signed CCF annotation value of each compact index; index 0 is background."""
        table = self.annotation.with_name(self.annotation.name.replace("_compact.nrrd", "_unique_vals.npz"))
        values: np.ndarray = np.load(table)["unique_labels"]
        return values

    @cached_property
    def spacing_mm(self) -> float:
        """Spacing of the annotation."""
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(self.annotation))
        reader.ReadImageInformation()
        return float(reader.GetSpacing()[0])


def grid_like(image_path: Path, spacing_mm: float) -> sitk.Image:
    """Return an empty grid over ``image_path``'s extent at ``spacing_mm``, sharing its origin."""
    image = sitk.ReadImage(str(image_path))
    factor = image.GetSpacing()[0] / spacing_mm
    grid = sitk.Image([round(n * factor) for n in image.GetSize()], sitk.sitkUInt16)
    grid.SetSpacing([spacing_mm] * 3)
    grid.SetDirection(image.GetDirection())
    # a pyramid's resolutions share an origin, so this is the finer template's grid
    grid.SetOrigin(image.GetOrigin())
    return grid


def compact_on(
    atlas: CcfAtlas, grid: sitk.Image, to_template: Sequence[str] = (), *, ants_path: Path | None = None
) -> sitk.Image:
    """Sample the compact annotation on ``grid``.

    Parameters
    ----------
    atlas : CcfAtlas
        Annotation and template -> CCF registration.
    grid : sitk.Image
        Reference grid.
    to_template : sequence of str
        ``-t`` arguments mapping ``grid``'s points to template points; empty when ``grid`` is on the template.
    ants_path : Path or None
        Directory holding ``antsApplyTransforms``; ``None`` finds it on ``PATH``.

    Returns
    -------
    sitk.Image
        Compact indices on ``grid``.
    """
    transforms = [
        *to_template,
        f"[{atlas.template_to_ccf / 'syn_0GenericAffine.mat'},1]",
        str(atlas.template_to_ccf / "syn_1InverseWarp.nii.gz"),
    ]
    exe = str(ants_path / "antsApplyTransforms") if ants_path else "antsApplyTransforms"
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "grid.nii.gz"
        moved = Path(tmp) / "ccf_compact_on_grid.nii.gz"
        sitk.WriteImage(grid, str(reference))
        # grid points -> template points -> CCF points, so CCF labels land on the grid
        args = [exe, "-d", "3", "-i", str(atlas.annotation), "-r", str(reference), "-o", str(moved)]
        args += ["-n", "GenericLabel", *(a for t in transforms for a in ("-t", t))]
        subprocess.run(args, check=True)
        return sitk.ReadImage(str(moved), sitk.sitkUInt16)


def signed_ids(compact: sitk.Image, values: np.ndarray) -> sitk.Image:
    """Return CCF annotation values, negative on the left, from compact indices."""
    signed = sitk.GetImageFromArray(values[sitk.GetArrayViewFromImage(compact)].astype(np.int64))
    signed.CopyInformation(compact)
    return signed


def mean_x(image: sitk.Image, voxels: np.ndarray) -> float:
    """Return the physical x of the centroid of a boolean zyx array, without listing voxels."""
    xyz = [
        np.average(np.arange(n), weights=voxels.sum(axis=tuple({0, 1, 2} - {a})))
        for a, n in zip((2, 1, 0), voxels.shape[::-1], strict=True)
    ]
    return float(image.TransformContinuousIndexToPhysicalPoint(xyz)[0])


def check_hemispheres(template_signed: sitk.Image) -> None:
    """Refuse an annotation whose left hemisphere does not lie at +x (LPS left), as a flipped x would put it.

    Raises
    ------
    ValueError
        If the left hemisphere's centroid is not left of the right's.
    """
    signed = sitk.GetArrayViewFromImage(template_signed)
    if mean_x(template_signed, signed < 0) <= mean_x(template_signed, signed > 0):
        raise ValueError("left-hemisphere CCF ids do not lie at +x on the template")


def write_color_table(atlas: CcfAtlas, path: Path) -> None:
    """Write a 3D Slicer color table naming the compact annotation's indices."""
    slicer_color_table(atlas.terminology, atlas.values.tolist(), path, lateralized=True)


@dataclass(frozen=True)
class Painted:
    """What painting one segment changed.

    Attributes
    ----------
    painted : int
        Voxels set to the structure.
    vacated : int
        Voxels of the structure's subtree near the segment, given to the nearest other region.
    """

    painted: int
    vacated: int


def paint(
    compact: np.ndarray,
    segment: np.ndarray,
    left: np.ndarray,
    atlas: CcfAtlas,
    term: Term,
    *,
    spacing_mm: float,
    radius_mm: float = PAINT_RADIUS_MM,
) -> Painted:
    """Override a compact annotation in place so ``term`` covers ``segment`` and only that near it.

    Inside the segment every annotated voxel becomes ``term`` on its side. Voxels of ``term``'s subtree outside the
    segment but within ``radius_mm`` of it become the nearest annotated voxel outside the subtree; the subtree's
    voxels farther away are left alone, so a segment tracing part of a structure edits only that part.

    Parameters
    ----------
    compact : numpy.ndarray
        Compact annotation indices, changed in place.
    segment : numpy.ndarray
        Boolean segment on the same grid.
    left : numpy.ndarray
        Boolean, broadcastable to ``compact``: voxels to paint as the left hemisphere.
    atlas : CcfAtlas
        Supplies the index of each signed annotation value.
    term : Term
        Structure to paint; its own annotation value must occur in the annotation on each side painted.
    spacing_mm : float
        Isotropic spacing of the grid.
    radius_mm : float
        Reach of the vacating around the segment.

    Returns
    -------
    Painted
        Voxel counts.

    Raises
    ------
    LookupError
        If the annotation has no index for ``term`` on a side the segment covers.
    """
    value = term.annotation_value
    if value is None:
        raise LookupError(f"{term.abbreviation} has no annotation value to paint")
    index = {int(v): i for i, v in enumerate(atlas.values)}
    subtree = np.isin(np.abs(atlas.values), sorted(atlas.terminology.annotation_values(term)))
    subtree[0] = False
    # donors to vacated voxels lie within the radius plus a margin, so the distance maps need only this window
    window = _around(segment, int(np.ceil((radius_mm + 1.0) / spacing_mm)))
    view, segment, left = compact[window], segment[window], np.broadcast_to(left, compact.shape)[window]
    annotated = view != 0
    inside = segment & annotated
    sides = {"left": inside & left, "right": inside & ~left}
    for side, voxels in sides.items():
        if voxels.any() and lateral.signed(value, side) not in index:  # type: ignore[arg-type]
            raise LookupError(f"the annotation has no {side} {term.abbreviation} to paint")
    near = ndimage.distance_transform_edt(~segment, sampling=spacing_mm) <= radius_mm
    vacate = near & ~segment & subtree[view]
    if vacate.any():
        donors = annotated & ~subtree[view] & ~segment
        if not donors.any():
            raise LookupError(f"no region outside {term.abbreviation} is near the segment to take its voxels")
        nearest = ndimage.distance_transform_edt(~donors, return_distances=False, return_indices=True)
        view[vacate] = view[tuple(axis[vacate] for axis in nearest)]
    for side, voxels in sides.items():
        view[voxels] = index.get(lateral.signed(value, side), 0)  # type: ignore[arg-type]
    return Painted(painted=int(inside.sum()), vacated=int(vacate.sum()))


def _around(mask: np.ndarray, margin: int) -> tuple[slice, ...]:
    """Return the slices of a mask's bounding box grown by ``margin`` voxels, clipped to the array."""
    if not mask.any():
        return tuple(slice(0, 0) for _ in mask.shape)
    bounds = []
    for axis in range(mask.ndim):
        hits = np.flatnonzero(mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis)))
        bounds.append(slice(max(int(hits[0]) - margin, 0), min(int(hits[-1]) + margin + 1, mask.shape[axis])))
    return tuple(bounds)
