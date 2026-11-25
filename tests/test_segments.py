"""Label maps, segment masks, and how segments become label terms."""

import numpy as np
import pytest
import SimpleITK as sitk
from aind_atlas_terminology import load

from aind_lightsheet_registration.segments import (
    Segment,
    choose_hemisphere,
    left_fraction,
    match_segments,
    read_label_map,
    segment_masks,
    template_side,
    tissue_fraction,
)

CCF = load("2017")


def write_map(tmp_path, text, name="map.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_rows_of_a_segment_make_a_union(tmp_path):
    path = write_map(
        tmp_path,
        "segment,structure,weight\nSN,SNr,0.5\nSN,SNc,\nvisual thalamus,LGd,\nbleed,,exclude\n",
    )
    sn, lgd, bleed = read_label_map(path, CCF)
    assert [t.abbreviation for t in sn.structures] == ["SNr", "SNc"]
    assert sn.weight == 0.5
    assert lgd.weight is None and lgd.slug == "visual_thalamus"
    assert bleed.role == "exclude" and not bleed.structures


def test_a_normalize_segment_keeps_every_structure_and_its_hemisphere(tmp_path):
    path = write_map(tmp_path, "segment,structure,weight,hemisphere\nventricles,VL,normalize,\nventricles,V3,,\n")
    (ventricles,) = read_label_map(path, CCF)
    assert ventricles.role == "normalize" and ventricles.weight is None and ventricles.hemisphere is None
    assert [t.abbreviation for t in ventricles.structures] == ["VL", "V3"]


def test_a_paint_segment_names_one_structure(tmp_path):
    path = write_map(tmp_path, "segment,structure,weight,hemisphere\narms,aco,Paint,left\n")
    (arms,) = read_label_map(path, CCF)
    assert arms.role == "paint" and arms.hemisphere == "left"
    assert [t.abbreviation for t in arms.structures] == ["aco"]


def test_structures_name_their_subtree(tmp_path):
    (lgd,) = read_label_map(write_map(tmp_path, "segment,structure\nA,LGd\n"), CCF)
    values = CCF.annotation_values(lgd.structures[0])
    assert {CCF.term(s).annotation_value for s in ("LGd-sh", "LGd-co")} <= values


def test_identifiers_and_annotation_values_resolve(tmp_path):
    path = write_map(tmp_path, "segment,structure\nA,MBA:381\nA,381\nA,snr\n")
    (segment,) = read_label_map(path, CCF)
    assert [t.abbreviation for t in segment.structures] == ["SNr"]


def test_excel_byte_order_mark_and_hemisphere(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("segment,structure,hemisphere\nA,LGd,Left\n", encoding="utf-8-sig")
    (segment,) = read_label_map(path, CCF)
    assert segment.hemisphere == "left"


def test_every_unresolved_structure_is_reported(tmp_path):
    path = write_map(tmp_path, "segment,structure\nA,LGdd\nB,nope\nC,LGd\n")
    with pytest.raises(LookupError, match="'A'.*LGdd.*'B'.*nope"):
        read_label_map(path, CCF)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("segment,structure,hemisphre\nA,LGd,left\n", "columns"),
        ("segment,structure,weight\nA,LGd,0.1\nA,SNr,0.2\n", "several weights"),
        ("segment,structure,weight\nA,LGd,exclude\n", "excluded"),
        ("segment,structure,weight\nA,LGd,-1\n", "not positive"),
        ("segment,structure,weight\nA,LGd,high\n", "not positive"),
        ("segment,structure,weight\nA,aco,paint\nA,act,\n", "paints one structure"),
        ("segment,structure,hemisphere\nA,LGd,up\n", "hemisphere"),
        ("segment,structure\nA,\n", "without a structure"),
        ("segment,structure\nA b,LGd\nA/b,SNr\n", "distinct"),
    ],
)
def test_malformed_maps_are_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_label_map(write_map(tmp_path, text), CCF)


def slicer_segmentation(layers):
    """A segmentation shaped as Slicer writes one; ``layers`` holds zyx arrays."""
    image = sitk.Compose([sitk.GetImageFromArray(a.astype(np.uint8)) for a in layers])
    return image


def test_overlapping_segments_on_layers():
    first = np.zeros((4, 5, 6))
    first[1, 1:3, 1:3] = 1
    first[2, 2, 2] = 2
    second = np.zeros((4, 5, 6))
    second[1, 1, 1:4] = 1
    image = slicer_segmentation([first, second])
    for i, (name, value, layer) in enumerate([("SN", 1, 0), ("LGd", 2, 0), ("bleed", 1, 1)]):
        image.SetMetaData(f"Segment{i}_Name", name)
        image.SetMetaData(f"Segment{i}_LabelValue", str(value))
        image.SetMetaData(f"Segment{i}_Layer", str(layer))
    masks = segment_masks(image)
    counts = {k: int(sitk.GetArrayViewFromImage(m).sum()) for k, m in masks.items()}
    assert counts == {"SN": 4, "LGd": 1, "bleed": 3}


def test_a_slicer_file_round_trips(tmp_path):
    array = np.zeros((3, 4, 5), np.uint8)
    array[1, 1:3, 1:3] = 3
    image = sitk.GetImageFromArray(array)
    image.SetMetaData("Segment0_Name", "Segment_1")
    image.SetMetaData("Segment0_LabelValue", "3")
    image.SetMetaData("Segment0_Layer", "0")
    path = tmp_path / "x.seg.nrrd"
    sitk.WriteImage(image, str(path))
    masks = segment_masks(sitk.ReadImage(str(path)))
    assert list(masks) == ["Segment_1"]
    assert int(sitk.GetArrayViewFromImage(masks["Segment_1"]).sum()) == 4


def test_plain_label_images_name_segments_by_value():
    array = np.zeros((3, 4, 5), np.uint8)
    array[0, 0, 0] = 7
    array[2, 3, 4] = 2
    assert sorted(segment_masks(sitk.GetImageFromArray(array))) == ["2", "7"]


def test_a_named_segment_without_voxels_is_refused():
    image = sitk.GetImageFromArray(np.zeros((2, 2, 2), np.uint8))
    image.SetMetaData("Segment0_Name", "empty")
    with pytest.raises(ValueError, match="no voxel"):
        segment_masks(image)


def test_map_and_image_must_name_the_same_segments():
    masks = {"SN": sitk.Image(2, 2, 2, sitk.sitkUInt8)}
    with pytest.raises(ValueError, match=r"\['Segment_2'\].*\['SN'\]"):
        match_segments([Segment("Segment_2")], masks)


def lps_mask(columns):
    """A one-row mask in LPS whose x runs from -2 (right) to +2 (left)."""
    array = np.zeros((1, 1, 5), np.uint8)
    array[0, 0, columns] = 1
    image = sitk.GetImageFromArray(array)
    image.SetOrigin((-2.0, 0.0, 0.0))
    return image


def test_left_fraction_reads_lps_x():
    assert left_fraction(lps_mask([3, 4]), 0.0) == 1.0
    assert left_fraction(lps_mask([0, 4]), 0.0) == 0.5


@pytest.mark.parametrize(
    ("stated", "left", "kept"),
    [
        (None, 0.99, "left"),
        (None, 0.01, "right"),
        (None, 0.5, "both"),
        ("right", 0.6, "right"),
    ],
)
def test_hemisphere_is_detected_or_settled_by_the_map(stated, left, kept):
    assert choose_hemisphere(Segment("A", hemisphere=stated), left) == kept


@pytest.mark.parametrize("stated", ["right", "both"])
def test_the_map_cannot_contradict_a_one_sided_segment(stated):
    with pytest.raises(ValueError, match="99% in the left"):
        choose_hemisphere(Segment("A", hemisphere=stated), 0.99)


def test_template_side_keeps_the_chosen_hemisphere():
    snr, snc = CCF.term("SNr").annotation_value, CCF.term("SNc").annotation_value
    signed = np.array([-snr, snr, -snc, snc, 0])
    segment = Segment("SN", (CCF.term("SNr"), CCF.term("SNc")))
    assert template_side(signed, CCF, segment, "left").tolist() == [1, 0, 1, 0, 0]
    assert template_side(signed, CCF, segment, "both").tolist() == [1, 1, 1, 1, 0]


def test_a_structure_missing_on_a_kept_side_is_refused():
    snr = CCF.term("SNr").annotation_value
    segment = Segment("SN", (CCF.term("SNr"), CCF.term("SNc")))
    with pytest.raises(LookupError, match="SNc"):
        template_side(np.array([-snr, snr]), CCF, segment, "left")


def test_tissue_fraction_counts_touched_voxels_and_misses_off_the_grid():
    tissue = np.zeros((4, 4, 4), np.uint8)
    tissue[:2] = 1
    tissue_image = sitk.GetImageFromArray(tissue)
    mask = sitk.GetImageFromArray(np.ones((4, 4, 4), np.uint8))
    assert tissue_fraction(mask, tissue_image) == 0.5
    mask.SetOrigin((100.0, 0.0, 0.0))
    assert tissue_fraction(mask, tissue_image) == 0.0
