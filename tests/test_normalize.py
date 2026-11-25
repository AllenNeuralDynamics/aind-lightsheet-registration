"""Tests for fitting the deformation that normalizes a structure's size."""

import numpy as np
import pytest
import SimpleITK as sitk

from aind_lightsheet_registration.normalize import (
    NormalizationError,
    crop,
    fit_normalization,
    jacobian_determinant,
    measure,
    through,
)
from tests.test_register import ANTS_PATH, _ellipsoid, needs_ants

SHAPE = (56, 60, 64)  # z, y, x at 25 µm


def _mask(radii, shape=SHAPE) -> sitk.Image:
    image = sitk.GetImageFromArray(_ellipsoid(shape, [n / 2 for n in shape], radii).astype(np.uint8))
    image.SetSpacing([0.025] * 3)
    return image


def test_crop_grows_the_masks_box_by_the_margin_and_stops_at_the_image():
    mask = sitk.Image(20, 20, 20, sitk.sitkUInt8)
    mask.SetSpacing([0.025] * 3)
    mask[5, 6, 7] = 1
    start, size = crop([mask], margin_mm=0.1)
    assert start == [1, 2, 3] and size == [9, 9, 9]
    start, size = crop([mask], margin_mm=1.0)
    assert start == [0, 0, 0] and size == [20, 20, 20]


def test_crop_refuses_empty_masks():
    with pytest.raises(ValueError, match="empty"):
        crop([sitk.Image(4, 4, 4, sitk.sitkUInt8)], margin_mm=0.1)


@needs_ants
def test_an_inflated_structure_is_shrunk_onto_its_target(tmp_path):
    target, source = _mask([6, 7, 8]), _mask([9, 10, 11])
    fit = fit_normalization([(source, target)], tmp_path / "fit", margin_mm=0.3, threads=2, ants_path=ANTS_PATH)

    assert fit.jacobian_min > 0 and fit.round_trip_q999_voxels < 0.1 and fit.border_mm < 0.0125
    sitk.WriteImage(source, str(tmp_path / "source.nii.gz"))
    moved = through(tmp_path / "source.nii.gz", fit.warp, tmp_path / "moved.nii.gz", label=True, ants_path=ANTS_PATH)
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(moved))) > 0
    b = sitk.GetArrayFromImage(target) > 0
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.95
    # N maps normalized points outward to the brain's wall, so it stretches the brain's ventricle into the target
    assert fit.record()["collapsed_mm3"] == 0


def test_the_jacobian_is_signed_and_physical():
    # a flipped, anisotropic grid with u = -2x along physical x: the map's x-derivative is 1 - 2 = -1
    field = np.zeros((6, 7, 8, 3))
    image = sitk.GetImageFromArray(field, isVector=True)
    image.SetSpacing([0.02, 0.03, 0.04])
    image.SetDirection([-1, 0, 0, 0, 1, 0, 0, 0, -1])
    x = np.array([image.TransformIndexToPhysicalPoint((i, 0, 0))[0] for i in range(8)])
    field[..., 0] = -2 * x[None, None, :]
    image = sitk.GetImageFromArray(field, isVector=True)
    image.SetSpacing([0.02, 0.03, 0.04])
    image.SetDirection([-1, 0, 0, 0, 1, 0, 0, 0, -1])
    assert np.allclose(jacobian_determinant(image), -1, atol=1e-5)


@needs_ants
def test_a_folding_field_is_refused(tmp_path):
    # x displacement -2x across the middle: the map's x-derivative is 1 - 2 < 0
    shape = (12, 12, 12)
    x = (np.arange(shape[2]) - shape[2] / 2) * 0.025
    field = np.zeros((*shape, 3))
    field[..., 0] = np.where(np.abs(x) < 0.1, -2 * x, 0)[None, None, :]
    image = sitk.GetImageFromArray(field, isVector=True)
    image.SetSpacing([0.025] * 3)
    sitk.WriteImage(image, str(tmp_path / "warp.nii.gz"))
    sitk.WriteImage(image, str(tmp_path / "inverse.nii.gz"))
    with pytest.raises(NormalizationError, match="folds"):
        measure(tmp_path / "warp.nii.gz", tmp_path / "inverse.nii.gz", tmp_path, ants_path=ANTS_PATH)
