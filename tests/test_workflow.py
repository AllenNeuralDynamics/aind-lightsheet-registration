"""Tests for registering a fused channel end to end, with segments and the CCF annotation."""

import json

import numpy as np
import pytest
import SimpleITK as sitk
from aind_atlas_terminology import load
from aind_registration_utils.ants_cli import LinearConfig, RegistrationConfig, SynConfig

from aind_lightsheet_registration.ccf import (
    ANNOTATION_BRAIN,
    ANNOTATION_BRAIN_PAINTED,
    ANNOTATION_TEMPLATE,
    COLOR_TABLE,
    CcfAtlas,
)
from aind_lightsheet_registration.reader import finish_downsampling, read_level
from aind_lightsheet_registration.register import SIDECAR_NAME
from aind_lightsheet_registration.workflow import (
    CHAIN,
    IBL_NAMES,
    NORMALIZATION_INVERSE_WARP,
    NORMALIZATION_WARP,
    NORMALIZED_NAMES,
    Agreement,
    InputError,
    Tracing,
    compose_field,
    register_fusion,
)
from tests.conftest import ND_METADATA, write_pyramid
from tests.test_register import ANTS_PATH, _ellipsoid, needs_ants

TERMINOLOGY = load("2017")
CP = TERMINOLOGY.term("CP").annotation_value
ACB = TERMINOLOGY.term("ACB").annotation_value
SHAPE_50 = (24, 28, 32)  # z, y, x of the template and the brain at 50 µm
FAST = RegistrationConfig(
    linear=LinearConfig(iterations=[50, 20], shrink_factors=[2, 1], smoothing_sigmas=[1.0, 0.0]),
    syn=SynConfig(iterations=[10, 5], shrink_factors=[2, 1], smoothing_sigmas=[1.0, 0.0]),
    random_seed=1,
)


def _brain_array(shape, core: float = 0.15) -> np.ndarray:
    """A bright ellipsoid with a darker core ``core`` of its shape across, so the images have structure to match."""
    center = [n / 2 for n in shape]
    outer = _ellipsoid(shape, center, [n * 0.4 for n in shape])
    inner = _ellipsoid(shape, center, [n * core for n in shape])
    return np.where(inner, 600.0, np.where(outer, 2000.0, 50.0))


def _fusion(tmp_path, core: float = 0.15) -> str:
    """A fused channel at 25 µm whose level 1 is the 50 µm working grid."""
    base = _brain_array(tuple(2 * n for n in SHAPE_50), core).astype(np.uint16)
    path = tmp_path / "channel.ome.zarr"
    write_pyramid(path, base, 2, base_spacing_um=(25.0, 25.0, 25.0))
    return str(path)


def _atlas(tmp_path, template: sitk.Image, cp: float = 0.3) -> CcfAtlas:
    """CP in both hemispheres inside ACB on the template at 25 µm, with an identity template -> CCF registration."""
    shape = tuple(2 * n for n in SHAPE_50)
    compact = np.zeros(shape, np.uint16)
    core = _ellipsoid(shape, [n / 2 for n in shape], [n * cp for n in shape])
    x_index = np.indices(shape)[2]
    left_is_high_index = template.GetDirection()[0] > 0  # LPS +x is left
    left = (x_index >= shape[2] / 2) if left_is_high_index else (x_index < shape[2] / 2)
    shell = _ellipsoid(shape, [n / 2 for n in shape], [n * 0.4 for n in shape]) & ~core
    compact[core & left] = 1
    compact[core & ~left] = 2
    compact[shell & left] = 3
    compact[shell & ~left] = 4
    annotation = sitk.GetImageFromArray(compact)
    annotation.SetSpacing([0.025] * 3)
    annotation.SetDirection(template.GetDirection())
    annotation.SetOrigin(template.GetOrigin())
    path = tmp_path / "ccf_25_lateralized_compact.nrrd"
    sitk.WriteImage(annotation, str(path))
    np.savez(tmp_path / "ccf_25_lateralized_unique_vals.npz", unique_labels=np.array([0, -CP, CP, -ACB, ACB]))
    to_ccf = tmp_path / "template_to_ccf"
    to_ccf.mkdir()
    sitk.WriteTransform(sitk.AffineTransform(3), str(to_ccf / "syn_0GenericAffine.mat"))
    field = sitk.Image(annotation.GetSize(), sitk.sitkVectorFloat64, 3)
    field.CopyInformation(annotation)
    sitk.WriteImage(field, str(to_ccf / "syn_1InverseWarp.nii.gz"))
    return CcfAtlas(path, to_ccf, TERMINOLOGY)


def _inputs(tmp_path, brain_core: float = 0.15, cp: float = 0.3):
    uri = _fusion(tmp_path, brain_core)
    # the template is the brain at 50 µm in the frame the reader gives it
    grid = finish_downsampling(read_level(uri, ND_METADATA, 0.05).image, 0.05)
    template = sitk.GetImageFromArray(_brain_array(SHAPE_50).astype(np.float32))
    template.CopyInformation(grid)
    template_path = tmp_path / "template_50.nii.gz"
    sitk.WriteImage(template, str(template_path))
    return uri, template_path, _atlas(tmp_path, template, cp), grid


@needs_ants
def test_a_traced_segment_becomes_a_one_sided_term_and_ccf_lands_on_the_brain(tmp_path):
    uri, template_path, atlas, grid = _inputs(tmp_path)
    # the left half of the brain's core, traced on the brain's own frame
    traced = sitk.Image(grid.GetSize(), sitk.sitkUInt8)
    traced.CopyInformation(grid)
    array = sitk.GetArrayFromImage(traced)
    core = _ellipsoid(SHAPE_50, [n / 2 for n in SHAPE_50], [n * 0.3 for n in SHAPE_50])
    x = np.array([grid.TransformIndexToPhysicalPoint((i, 0, 0))[0] for i in range(SHAPE_50[2])])
    array[core & (x > np.median(x))[None, None, :]] = 1
    tracing_path = tmp_path / "tracing.nii.gz"
    tracing_image = sitk.GetImageFromArray(array)
    tracing_image.CopyInformation(grid)
    sitk.WriteImage(tracing_image, str(tracing_path))

    out = tmp_path / "out"
    record = register_fusion(
        uri,
        ND_METADATA,
        out,
        template_image=template_path,
        atlas=atlas,
        tracing=Tracing(tracing_path, structures=("CP",)),
        frame="zarr",
        config=FAST,
        orientation_check=False,
        transforms_name="ccf_test",
        threads=1,
        ants_path=ANTS_PATH,
        record={"asset": "synthetic"},
    )

    assert record["asset"] == "synthetic"
    (label,) = record["labels"]
    assert label["hemisphere"] == "left" and label["structures"] == ["MBA:672"]
    # brain and template are the same shape, so the segment already fits and gets no term
    assert label["unguided_surface_mm"] <= 0.1 and label["unguided_dice"] >= 0.7 and label["weight"] is None
    assert not (out / "registration_unguided").exists()
    template_side = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "label" / "CP_template.nii.gz")))
    assert template_side.sum() == (sitk.GetArrayFromImage(sitk.ReadImage(str(atlas.annotation))) == 1).sum()
    for _, name in IBL_NAMES.values():
        assert (out / "ccf_test" / name).is_file()
    assert (out / "ccf_test" / SIDECAR_NAME).is_file()
    brain_ccf = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "ccf_annotation" / ANNOTATION_BRAIN)))
    assert set(np.unique(brain_ccf)) == {0, 1, 2, 3, 4}
    assert (out / "ccf_annotation" / ANNOTATION_TEMPLATE).is_file()
    assert (out / "ccf_annotation" / COLOR_TABLE).is_file()
    assert json.loads((out / "run.json").read_text()) == record


@pytest.mark.parametrize(
    ("surface_mm", "dice", "agrees"),
    [(0.09, 0.8, True), (0.09, 0.62, False), (0.2, 0.9, False)],
)
def test_a_segment_agrees_only_when_close_and_overlapping(tmp_path, surface_mm, dice, agrees):
    tracing = Tracing(tmp_path / "tracing.nii.gz")
    assert Agreement(surface_mm, dice).agrees(tracing) is agrees


def test_a_zero_dice_floor_judges_by_distance_alone(tmp_path):
    assert Agreement(0.09, 0.3).agrees(Tracing(tmp_path / "tracing.nii.gz", agree_dice=0))


def test_a_tracing_without_structures_is_refused_before_any_work(tmp_path):
    image = sitk.Image(4, 4, 4, sitk.sitkUInt8)
    sitk.WriteImage(image, str(tmp_path / "t.nii.gz"))
    atlas = CcfAtlas(tmp_path / "missing_compact.nrrd", tmp_path, TERMINOLOGY)
    with pytest.raises(InputError, match="label map or structures"):
        register_fusion("unused", {}, tmp_path / "out", template_image=tmp_path, atlas=atlas,
                        tracing=Tracing(tmp_path / "t.nii.gz"))  # fmt: skip
    assert not (tmp_path / "out").exists()


@needs_ants
def test_a_paint_segment_edits_only_the_painted_annotation(tmp_path):
    uri, template_path, atlas, grid = _inputs(tmp_path)
    # value 1: a blob straddling CP's edge on the right, painted as CP
    array = np.zeros(SHAPE_50, np.uint8)
    array[10:14, 12:16, 2:8] = 1
    tracing_image = sitk.GetImageFromArray(array)
    tracing_image.CopyInformation(grid)
    sitk.WriteImage(tracing_image, str(tmp_path / "tracing.nii.gz"))
    (tmp_path / "map.csv").write_text("segment,structure,weight\n1,CP,paint\n")

    out = tmp_path / "out"
    record = register_fusion(
        uri,
        ND_METADATA,
        out,
        template_image=template_path,
        atlas=atlas,
        tracing=Tracing(tmp_path / "tracing.nii.gz", label_map=tmp_path / "map.csv"),
        frame="zarr",
        config=FAST,
        orientation_check=False,
        threads=1,
        ants_path=ANTS_PATH,
    )

    (painted,) = record["painted"]
    assert painted["structure"] == "MBA:672" and painted["voxels_painted"] > 0
    assert record["labels"] == [] and not (out / "registration" / "inputs" / "label_1_brain_sdm.nii.gz").exists()
    plain = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "ccf_annotation" / ANNOTATION_BRAIN)))
    edited = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "ccf_annotation" / ANNOTATION_BRAIN_PAINTED)))
    changed = plain != edited
    assert 0 < changed.sum() <= painted["voxels_painted"] + painted["voxels_vacated"]


@needs_ants
def test_misfit_segments_share_the_label_weight_in_a_second_registration(tmp_path):
    uri, template_path, atlas, grid = _inputs(tmp_path)
    array = np.zeros(SHAPE_50, np.uint8)
    core = _ellipsoid(SHAPE_50, [n / 2 for n in SHAPE_50], [n * 0.3 for n in SHAPE_50])
    array[core] = 1
    array[core & (np.indices(SHAPE_50)[0] > SHAPE_50[0] / 2)] = 2
    tracing_image = sitk.GetImageFromArray(array)
    tracing_image.CopyInformation(grid)
    sitk.WriteImage(tracing_image, str(tmp_path / "tracing.nii.gz"))
    # two halves of CP each traced as all of CP fit badly, so both get terms
    (tmp_path / "map.csv").write_text("segment,structure,weight\n1,CP,3\n2,CP,\n")

    out = tmp_path / "out"
    record = register_fusion(
        uri,
        ND_METADATA,
        out,
        template_image=template_path,
        atlas=atlas,
        tracing=Tracing(tmp_path / "tracing.nii.gz", label_map=tmp_path / "map.csv", weight=0.4),
        frame="zarr",
        config=FAST,
        orientation_check=False,
        threads=1,
        ants_path=ANTS_PATH,
    )

    weights = [label["weight"] for label in record["labels"]]
    assert weights == pytest.approx([0.3, 0.1])
    assert all(label["unguided_surface_mm"] > 0.1 for label in record["labels"])
    assert (out / "registration_unguided").is_dir()
    inputs = json.loads((out / "registration" / "inputs.json").read_text())
    assert [t["weight"] for t in inputs["labels"]] == pytest.approx([0.3, 0.1])


@needs_ants
def test_a_normalize_segment_deforms_the_brain_and_delivers_a_chain(tmp_path):
    # CP is the template's dark core; the brain's dark core is enlarged past what the unguided SyN stretches CP to,
    # and traced as such; CP spans several distance-map scales, or the term cannot be told from noise
    uri, template_path, atlas, grid = _inputs(tmp_path, brain_core=0.36, cp=0.2)
    enlarged = _ellipsoid(SHAPE_50, [n / 2 for n in SHAPE_50], [n * 0.36 for n in SHAPE_50]).astype(np.uint8)
    tracing_image = sitk.GetImageFromArray(enlarged)
    tracing_image.CopyInformation(grid)
    sitk.WriteImage(tracing_image, str(tmp_path / "tracing.nii.gz"))
    (tmp_path / "map.csv").write_text("segment,structure,weight\n1,CP,normalize\n")

    out = tmp_path / "out"
    record = register_fusion(
        uri,
        ND_METADATA,
        out,
        template_image=template_path,
        atlas=atlas,
        tracing=Tracing(tmp_path / "tracing.nii.gz", label_map=tmp_path / "map.csv"),
        frame="zarr",
        config=FAST,
        orientation_check=False,
        transforms_name="ccf_test",
        threads=1,
        ants_path=ANTS_PATH,
    )

    (normalized,) = record["normalized"]
    assert normalized["structures"] == ["MBA:672"] and normalized["source_mm3"] > normalized["target_mm3"]
    # the template's core lies inside the enlarged tracing, so nothing is beyond the trim's reach
    assert normalized["trimmed_mm3"] == 0 and record["normalization"]["jacobian_min"] > 0
    transforms = out / "ccf_test"
    for _, name in (*IBL_NAMES.values(), *NORMALIZED_NAMES.values()):
        assert (transforms / name).is_file()
    assert (transforms / SIDECAR_NAME).is_file()
    # IBL's pair folds N into its warps, so it moves points as the chain does, both ways
    affine, warp, inverse = (str(transforms / NORMALIZED_NAMES[k][1]) for k in ("affine", "warp", "inverse_warp"))
    ibl_affine, ibl_warp, ibl_inverse = (str(transforms / name) for _, name in IBL_NAMES.values())
    n_warp, n_inverse = str(transforms / NORMALIZATION_WARP), str(transforms / NORMALIZATION_INVERSE_WARP)
    pairs = {
        "brain_to_template": ([n_inverse, f"[{affine},1]", inverse], [f"[{ibl_affine},1]", ibl_inverse]),
        "template_to_brain": ([warp, affine, n_warp], [ibl_warp, ibl_affine]),
    }
    for direction, (chain_steps, pair_steps) in pairs.items():
        fields = [
            sitk.GetArrayFromImage(
                sitk.ReadImage(str(compose_field(tmp_path / f"{direction}_{k}.nii.gz", tmp_path / "tracing.nii.gz",
                                                 steps, ANTS_PATH)))
            )
            for k, steps in (("chain", chain_steps), ("pair", pair_steps))
        ]  # fmt: skip
        error_mm = np.linalg.norm(fields[0] - fields[1], axis=-1)
        # resampling the folded field once costs under a 50 µm voxel at q99 on this coarse synthetic
        assert np.quantile(error_mm, 0.99) < 0.05 and error_mm.max() < 0.1, direction
    chain = json.loads((transforms / CHAIN).read_text())
    assert [s["file"] for s in chain["brain_to_template"]["steps"]] == [
        NORMALIZATION_INVERSE_WARP,
        NORMALIZED_NAMES["affine"][1],
        NORMALIZED_NAMES["inverse_warp"][1],
    ]
    assert (out / "registration_unguided").is_dir() and (out / "prepared_normalized" / "brain_mask.nii.gz").is_file()
    # normalized, CP grows from where the unguided registration left it into the enlarged core the image shows
    brain_annotation = sitk.ReadImage(str(out / "ccf_annotation" / ANNOTATION_BRAIN))
    cp = np.isin(sitk.GetArrayFromImage(brain_annotation), [1, 2])
    traced = sitk.GetArrayFromImage(
        sitk.Resample(tracing_image, brain_annotation, sitk.Transform(), sitk.sitkNearestNeighbor)
    ).astype(bool)
    assert cp.sum() * 0.025**3 > normalized["target_mm3"]
    assert 2 * (cp & traced).sum() / (cp.sum() + traced.sum()) > 0.85
