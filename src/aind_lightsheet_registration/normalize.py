"""Deform a brain near a structure that changed size, so intensity registration does not have to.

A structure such as an enlarged ventricle has no counterpart of its size in the template, and an image metric fills
the excess with neighboring structures. A normalize segment traces the structure's extent in the brain; its target is
the same structures' CCF voxels placed on the brain by an unguided registration. :func:`fit_normalization` fits a
diffeomorphism ``N`` taking points of the normalized brain to brain points, so resampling the brain through ``N``
moves each traced wall onto its target. The normalized brain is then registered to the template, and brain points
reach the template through ``N⁻¹`` first.

``N`` is SyN between the two masks' distance maps, one mean-squares metric per segment and no image metric, which
leaves nothing for the maps to compete with. It acts in a crop around the segments and is zero at the crop's border.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from aind_lightsheet_registration.prepare import signed_distance_map

WARP = "normalization_Warp.nii.gz"
INVERSE_WARP = "normalization_InverseWarp.nii.gz"
JACOBIAN = "normalization_jacobian.nii.gz"
# Jacobian below which brain tissue counts as collapsed into a sliver of the normalized brain
COLLAPSED_JACOBIAN = 0.1
# Farthest a target voxel may lie from its source and still be fitted; farther, the trace is missing there
TRIM_MM = 0.1


class NormalizationError(ValueError):
    """The fitted ``N`` folds, or reaches the crop's border so its cut-off would leave a seam."""


@dataclass(frozen=True)
class ShapeNormalization:
    """A fitted ``N`` and how well it behaves.

    Attributes
    ----------
    warp : Path
        ``N``, mapping normalized-brain points to brain points; resamples the brain into its normalized shape.
    inverse_warp : Path
        ``N⁻¹``, mapping brain points to normalized-brain points.
    jacobian : Path
        Determinant of ``N``'s Jacobian on its grid.
    jacobian_min : float
        Smallest determinant; positive unless ``N`` folds.
    collapsed_mm3 : float
        Volume of the normalized brain where the determinant is below :data:`COLLAPSED_JACOBIAN`: brain tissue
        squeezed nearly to nothing, as where a traced segment has no target.
    round_trip_q999_voxels, round_trip_max_voxels : float
        Distance a point lands from itself through ``N`` then ``N⁻¹``, in voxels of ``N``'s grid.
    border_mm : float
        Largest displacement on the faces of the crop inside the image, where ``N`` is cut off.
    """

    warp: Path
    inverse_warp: Path
    jacobian: Path
    jacobian_min: float
    collapsed_mm3: float
    round_trip_q999_voxels: float
    round_trip_max_voxels: float
    border_mm: float

    def record(self) -> dict[str, float]:
        """Return the fit's measures, rounded for ``run.json``."""
        return {
            "jacobian_min": round(self.jacobian_min, 4),
            "collapsed_mm3": round(self.collapsed_mm3, 4),
            "round_trip_q999_voxels": round(self.round_trip_q999_voxels, 3),
            "round_trip_max_voxels": round(self.round_trip_max_voxels, 3),
            "border_mm": round(self.border_mm, 5),
        }


def crop(images: Sequence[sitk.Image], margin_mm: float) -> tuple[list[int], list[int]]:
    """Return the index start and size of the box around every nonzero voxel of ``images``, grown by ``margin_mm``.

    Raises
    ------
    ValueError
        If every image is empty.
    """
    union = np.zeros(sitk.GetArrayViewFromImage(images[0]).shape, bool)
    for image in images:
        union |= sitk.GetArrayViewFromImage(image) != 0
    if not union.any():
        raise ValueError("the normalize segments and their targets are empty")
    reference = images[0]
    pad = [int(np.ceil(margin_mm / s)) for s in reference.GetSpacing()]
    # zyx bounds reversed to xyz, as SimpleITK indexes
    bounds = [(int(h.min()), int(h.max())) for h in np.nonzero(union)][::-1]
    start = [max(lo - p, 0) for (lo, _), p in zip(bounds, pad, strict=True)]
    stop = [min(hi + p + 1, n) for (_, hi), p, n in zip(bounds, pad, reference.GetSize(), strict=True)]
    return start, [b - a for a, b in zip(start, stop, strict=True)]


def trim_target(source: sitk.Image, target: sitk.Image, reach_mm: float = TRIM_MM) -> sitk.Image:
    """Return ``target`` without its voxels farther than ``reach_mm`` from ``source``.

    Target with no source within reach is where the trace misses part of the structure. Fitting it would have ``N``
    crush that target onto source other target already covers, distorting the brain where the trace says nothing;
    trimmed, it stays where the unguided registration put it. Target that survives outside the source must still be
    squeezed onto the source's wall, so the reach suits a structure that grew, not one that shrank.
    """
    outside = sitk.SignedMaurerDistanceMap(
        sitk.Cast(source != 0, sitk.sitkUInt8), insideIsPositive=False, squaredDistance=False, useImageSpacing=True
    )
    trimmed: sitk.Image = sitk.Cast((target != 0) & (outside <= reach_mm), sitk.sitkUInt8)
    return trimmed


def fit_normalization(
    pairs: Sequence[tuple[sitk.Image, sitk.Image]],
    out: Path,
    *,
    margin_mm: float = 1.5,
    scale_mm: float = 0.05,
    field_variance: float = 0.5,
    threads: int | None = None,
    ants_path: Path | None = None,
) -> ShapeNormalization:
    """Fit ``N`` so each pair's source, resampled through it, matches its target.

    Parameters
    ----------
    pairs : sequence of (sitk.Image, sitk.Image)
        ``(source, target)`` masks on one grid in the brain's frame: a traced segment and where it belongs.
    out : Path
        Directory for ``N``, ``N⁻¹``, the Jacobian and ANTs's inputs and log; created if missing.
    margin_mm : float
        Margin of the crop ``N`` lives in beyond the masks; its border must stay still.
    scale_mm : float
        Saturation distance of the distance maps. Mean squares between two maps also matches their level sets away
        from the walls, which a change of size cannot satisfy, so a long distance stops the walls short; the
        pyramid's coarse levels give a short one its reach.
    field_variance : float
        SyN's smoothing of the accumulated field, in voxels squared; without it, a grid field can fold where ``N``
        stretches a thin target across a wide trace.
    threads : int or None
        ITK thread count; ``None`` leaves ITK's default.
    ants_path : Path or None
        Directory holding the ANTs binaries, ahead of ``PATH``.

    Returns
    -------
    ShapeNormalization
        ``N``, ``N⁻¹`` and their measures.

    Raises
    ------
    NormalizationError
        If ``N`` folds, or moves its crop's border by more than half a voxel.
    """
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs"
    inputs.mkdir(exist_ok=True)
    start, size = crop([m for pair in pairs for m in pair], margin_mm)
    metrics = []
    for i, (source, target) in enumerate(pairs):
        maps = []
        for side, mask in (("target", target), ("source", source)):
            path = inputs / f"pair{i + 1}_{side}_sdm.nii.gz"
            sitk.WriteImage(signed_distance_map(sitk.RegionOfInterest(mask, size, start), scale_mm), str(path))
            maps.append(path)
        # fixed = target, moving = source: the forward point map takes target points to source points, which is N
        metrics += ["--metric", f"MeanSquares[{maps[0]},{maps[1]},1]"]
    identity = inputs / "identity.mat"
    sitk.WriteTransform(sitk.AffineTransform(3), str(identity))
    prefix = inputs / "N_"
    env = dict(os.environ)
    if threads is not None:
        env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    with open(out / "normalization.log", "w") as log:
        subprocess.run(
            [_exe(ants_path, "antsRegistration"), "--dimensionality", "3", "--float", "1", "--output", f"[{prefix}]",
             "--initial-moving-transform", str(identity), "--transform", f"SyN[0.25,3,{field_variance}]", *metrics,
             "--convergence", "[100x100x100x60,1e-9,10]", "--shrink-factors", "8x4x2x1",
             "--smoothing-sigmas", "4x2x1x0vox",
             "--collapse-output-transforms", "1", "--verbose", "1"],
            check=True, stdout=log, stderr=subprocess.STDOUT, env=env,
        )  # fmt: skip
    affine = sitk.ReadTransform(str(inputs / "N_0GenericAffine.mat"))
    if not np.allclose(affine.GetParameters(), sitk.AffineTransform(3).GetParameters(), atol=1e-6):
        raise NormalizationError("antsRegistration moved the identity it started from; N would not be the warp alone")
    warp, inverse = out / WARP, out / INVERSE_WARP
    shutil.move(inputs / "N_1Warp.nii.gz", warp)
    shutil.move(inputs / "N_1InverseWarp.nii.gz", inverse)
    full = pairs[0][0].GetSize()
    # a face on the image's own edge cuts nothing off, so only faces inside the image must stay still
    cut = [(a > 0, a + n < f) for a, n, f in zip(start, size, full, strict=True)]
    return measure(warp, inverse, out, cut_faces=cut, ants_path=ants_path)


def measure(
    warp: Path,
    inverse: Path,
    out: Path,
    *,
    cut_faces: Sequence[tuple[bool, bool]] | None = None,
    ants_path: Path | None = None,
) -> ShapeNormalization:
    """Measure ``N``'s Jacobian, round trip and border, writing the Jacobian into ``out``.

    ``cut_faces`` says, per x, y, z axis, whether the low and high faces of ``N``'s grid lie inside the image ``N`` is
    applied to; ``None`` treats every face as inside.

    Raises
    ------
    NormalizationError
        If ``N`` folds, or moves a face in ``cut_faces`` by more than half a voxel.
    """
    field = sitk.ReadImage(str(warp))
    determinant = jacobian_determinant(field)
    jacobian = out / JACOBIAN
    image = sitk.GetImageFromArray(determinant)
    image.CopyInformation(field)
    sitk.WriteImage(image, str(jacobian), useCompression=True)
    spacing = field.GetSpacing()
    displacement = np.linalg.norm(sitk.GetArrayViewFromImage(field), axis=-1)
    faces = cut_faces if cut_faces is not None else [(True, True)] * 3
    # displacement is zyx, faces xyz
    border = max(
        [float(np.moveaxis(displacement, 2 - axis, 0)[end].max()) for axis, pair in enumerate(faces)
         for end, inside in zip((0, -1), pair, strict=True) if inside] or [0.0]
    )  # fmt: skip
    round_trip = out / "inputs" / "round_trip.nii.gz"
    round_trip.parent.mkdir(exist_ok=True)
    # a point through N, then N⁻¹; antsApplyTransforms applies its -t arguments left to right
    subprocess.run(
        [_exe(ants_path, "antsApplyTransforms"), "-d", "3", "-r", str(warp), "-o", f"[{round_trip},1]",
         "-t", str(warp), "-t", str(inverse)],
        check=True, stdout=subprocess.DEVNULL,
    )  # fmt: skip
    residual = np.linalg.norm(sitk.GetArrayFromImage(sitk.ReadImage(str(round_trip))), axis=-1) / spacing[0]
    round_trip.unlink()
    result = ShapeNormalization(
        warp=warp,
        inverse_warp=inverse,
        jacobian=jacobian,
        jacobian_min=float(determinant.min()),
        collapsed_mm3=float((determinant < COLLAPSED_JACOBIAN).sum() * np.prod(spacing)),
        round_trip_q999_voxels=float(np.quantile(residual, 0.999)),
        round_trip_max_voxels=float(residual.max()),
        border_mm=border,
    )
    if result.jacobian_min <= 0:
        raise NormalizationError(f"N folds: its Jacobian reaches {result.jacobian_min:.3g}; see {jacobian}")
    if border > spacing[0] / 2:
        raise NormalizationError(f"N moves its crop's border by {border:.3f} mm; widen the margin")
    return result


def jacobian_determinant(field: sitk.Image) -> np.ndarray:
    """Return the signed determinant of ``x -> x + u(x)``'s Jacobian for a displacement field ``u``, as a zyx array.

    ANTs's ``CreateJacobianDeterminantImage`` clamps a fold's negative determinant to 0, or reports magnitudes, so it
    cannot tell a fold from a collapse. Derivatives are taken in physical space, through the grid's direction.
    """
    displacement = sitk.GetArrayFromImage(field).astype(np.float32)  # z, y, x, physical component
    to_index = np.linalg.inv(np.reshape(field.GetDirection(), (3, 3)) @ np.diag(field.GetSpacing()))
    # derivative of each component along index x, y, z, the zyx array's last three axes reversed
    by_index = np.stack(np.gradient(displacement, axis=(2, 1, 0)), axis=-1)
    jacobian = np.eye(3, dtype=np.float32) + by_index @ to_index.astype(np.float32)
    determinant: np.ndarray = np.linalg.det(jacobian).astype(np.float32)
    return determinant


def through(image: Path, warp: Path, out: Path, *, label: bool, ants_path: Path | None = None) -> Path:
    """Resample ``image`` through ``warp`` onto its own grid, so voxels beyond the warp's reach keep their values."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [_exe(ants_path, "antsApplyTransforms"), "-d", "3", "-i", str(image), "-r", str(image), "-o", str(out),
         "-n", "GenericLabel" if label else "Linear", "-t", str(warp)],
        check=True, stdout=subprocess.DEVNULL,
    )  # fmt: skip
    return out


def _exe(ants_path: Path | None, name: str) -> str:
    return str(ants_path / name) if ants_path else name
