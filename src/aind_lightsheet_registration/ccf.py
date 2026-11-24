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
from aind_atlas_terminology import Terminology
from aind_atlas_terminology.export import slicer_color_table

ANNOTATION_TEMPLATE = "ccf_annotation_template.nii.gz"
ANNOTATION_BRAIN = "ccf_annotation_brain_zarr_frame.nii.gz"
COLOR_TABLE = "ccf_annotation.ctbl"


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
