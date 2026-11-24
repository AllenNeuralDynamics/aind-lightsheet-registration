"""Tests for painting a traced structure over the CCF annotation."""

import numpy as np
import pytest
from aind_atlas_terminology import load

from aind_lightsheet_registration.ccf import CcfAtlas, paint

CCF = load("2017")
ACO, ACB = CCF.term("aco").annotation_value, CCF.term("ACB").annotation_value


@pytest.fixture
def atlas(tmp_path):
    """Compact indices 1 and 2 are right aco and ACB, 3 is left aco."""
    np.savez(tmp_path / "ccf_lateralized_unique_vals.npz", unique_labels=np.array([0, ACO, ACB, -ACO]))
    return CcfAtlas(tmp_path / "ccf_lateralized_compact.nrrd", tmp_path, CCF)


def _row(indices):
    return np.array(indices, np.uint16).reshape(1, 1, -1)


def test_split_arms_take_the_structure_and_the_gap_goes_to_the_neighbor(atlas):
    # CCF draws one aco bundle over x 2-5; the brain's two arms are x 2 and x 5, ventral striatum between them
    compact = _row([2, 2, 1, 1, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2])
    segment = np.zeros(compact.shape, bool)
    segment[..., [2, 5]] = True
    painted = paint(compact, segment, np.array(False), atlas, CCF.term("aco"), spacing_mm=0.1, radius_mm=0.15)
    assert compact[0, 0, :8].tolist() == [2, 2, 1, 2, 2, 1, 2, 2]
    assert painted.painted == 2 and painted.vacated == 2
    # aco beyond the radius is another part of the structure and stays
    assert (compact[0, 0, 12:20] == 1).all()


def test_left_voxels_take_the_left_value(atlas):
    compact = _row([2, 2, 2, 2])
    segment = np.zeros(compact.shape, bool)
    segment[..., 1:3] = True
    left = np.array([False, False, True, True]).reshape(1, 1, -1)
    paint(compact, segment, left, atlas, CCF.term("aco"), spacing_mm=0.1)
    assert compact.ravel().tolist() == [2, 1, 3, 2]


def test_a_structure_the_annotation_lacks_on_a_side_is_refused(atlas):
    compact = _row([2, 2])
    segment = np.ones(compact.shape, bool)
    with pytest.raises(LookupError, match="no left ACB"):
        paint(compact, segment, np.array(True), atlas, CCF.term("ACB"), spacing_mm=0.1)
