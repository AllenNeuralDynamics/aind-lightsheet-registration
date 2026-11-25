"""Segments of a label image and the CCF structures each one traces.

A label map is a CSV with one row per (segment, structure) pair; a segment's rows
make a union. Columns: ``segment`` (a Slicer segment name, or the label value of an
image without segment metadata), ``structure`` (an acronym, an ``MBA:`` identifier
or an annotation value, expanded to its whole subtree), and optionally ``weight``
and ``hemisphere`` (``left``, ``right``, ``both``, or blank to detect it from the
segment).

``weight`` sets the segment's role. A number, or blank for 1, makes it a label term the registration matches; the
numbers split the run's label weight between terms. ``exclude`` keeps every metric off its tissue; it takes no
structure. ``paint`` leaves the registration alone and overrides the CCF annotation on the brain: the segment becomes
its one structure, and that structure's voxels near the segment but outside it become the nearest other region.
Painting is for a structure whose shape the template lacks, such as a commissure split in two. ``normalize`` traces a
structure that changed size, such as an enlarged ventricle: the brain is deformed so the segment matches its
structures as an unguided registration places them, and the deformed brain is registered again (see
:mod:`~aind_lightsheet_registration.normalize`).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk
from aind_atlas_terminology import Term, Terminology, lateral

Side = Literal["left", "right", "both"]
Role = Literal["trace", "exclude", "paint", "normalize"]
SIDES: tuple[Side, ...] = ("left", "right", "both")
COLUMNS = {"segment", "structure", "weight", "hemisphere"}
# fraction of a segment's voxels on one side of the midline that makes it one-sided
ONE_SIDED = 0.95


@dataclass(frozen=True)
class Segment:
    """One segment and its role: a label term, tissue to exclude, a structure to paint, or one to normalize."""

    name: str
    structures: tuple[Term, ...] = ()
    weight: float | None = None
    """Share of the run's label weight relative to other terms; ``None`` is 1."""
    role: Role = "trace"
    hemisphere: Side | None = None
    """``None`` detects the hemisphere from the segment."""

    @property
    def slug(self) -> str:
        """The name made safe for file names."""
        return re.sub(r"[^A-Za-z0-9_-]+", "_", self.name).strip("_") or "segment"


def structure(terminology: Terminology, text: str) -> Term:
    """Resolve an acronym, name or identifier; digits are an annotation value."""
    if text.isdigit():
        try:
            return terminology.by_value(int(text))
        except KeyError:
            raise LookupError(
                f"no structure has annotation value {text} in {terminology.name} {terminology.version}"
            ) from None
    return terminology.term(text)


def _one(values: set[str], segment: str, column: str) -> str:
    """Return the single non-blank value a segment's rows give ``column``, or blank."""
    values = values - {""}
    if len(values) > 1:
        raise ValueError(f"segment {segment!r} has several {column}s: {sorted(values)}")
    return values.pop() if values else ""


def _segment(name: str, group: list[dict[str, str]], terminology: Terminology) -> tuple[Segment, list[str]]:
    """One segment from its rows, and any structure that did not resolve."""
    weight = _one({r.get("weight", "") for r in group}, name, "weight")
    side = _one({r.get("hemisphere", "") for r in group}, name, "hemisphere").lower()
    if side and side not in SIDES:
        raise ValueError(f"segment {name!r}: hemisphere {side!r} is not one of {SIDES}")
    texts = [r["structure"] for r in group]
    if weight.lower() == "exclude":
        if any(texts) or side:
            raise ValueError(f"segment {name!r} is excluded, so it takes no structure or hemisphere")
        return Segment(name, role="exclude"), []
    if not all(texts):
        raise ValueError(f"segment {name!r} has a row without a structure")
    terms, errors = [], []
    for text in dict.fromkeys(texts):
        try:
            terms.append(structure(terminology, text))
        except LookupError as err:
            errors.append(f"segment {name!r}: {err}")
    if weight.lower() == "paint":
        if len(terms) + len(errors) != 1:
            raise ValueError(f"segment {name!r} paints one structure, not {len(terms) + len(errors)}")
        return Segment(name, tuple(terms), role="paint", hemisphere=side or None), errors
    if weight.lower() == "normalize":
        return Segment(name, tuple(dict.fromkeys(terms)), role="normalize", hemisphere=side or None), errors
    number = None
    if weight:
        try:
            number = float(weight)
        except ValueError:
            number = 0.0
        if not number > 0:
            raise ValueError(f"segment {name!r}: weight {weight!r} is not positive, exclude, paint or normalize")
    hemisphere = side if side else None
    return Segment(name, tuple(dict.fromkeys(terms)), number, hemisphere=hemisphere), errors


def read_label_map(path: Path, terminology: Terminology) -> list[Segment]:
    """Read a label map, reporting every unresolved structure at once."""
    # utf-8-sig: Excel prefixes a byte-order mark
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = {c.strip() for c in reader.fieldnames or []}
        if not {"segment", "structure"} <= header or header - COLUMNS:
            raise ValueError(
                f"{path.name} has columns {sorted(header)}; it needs segment and "
                f"structure, and may add weight and hemisphere"
            )
        rows = [
            {k.strip(): (v or "").strip() for k, v in row.items()}
            for row in reader
            if any((v or "").strip() for v in row.values())
        ]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if not row["segment"]:
            raise ValueError(f"{path.name} has a row without a segment: {row}")
        grouped.setdefault(row["segment"], []).append(row)
    if not grouped:
        raise ValueError(f"{path.name} maps no segment")

    segments, errors = [], []
    for name, group in grouped.items():
        segment, problems = _segment(name, group, terminology)
        segments.append(segment)
        errors += problems
    if errors:
        raise LookupError("; ".join(errors))
    if len({s.slug for s in segments}) != len(segments):
        raise ValueError("segment names must stay distinct with spaces and symbols _")
    return segments


def segment_masks(image: sitk.Image) -> dict[str, sitk.Image]:
    """Each segment of a label image as a 0/1 mask, by name.

    A Slicer segmentation names its segments and may stack overlapping ones in
    layers; any other label image's segments are its nonzero values, named by value.
    """
    layers = image.GetNumberOfComponentsPerPixel()

    def layer(i: int) -> sitk.Image:
        return image if layers == 1 else sitk.VectorIndexSelectionCast(image, i)

    keys = set(image.GetMetaDataKeys())
    named = sorted(int(m.group(1)) for k in keys if (m := re.fullmatch(r"Segment(\d+)_Name", k)))
    found: dict[str, tuple[int, int]] = {}
    if named:
        for i in named:
            name = image.GetMetaData(f"Segment{i}_Name")
            get = image.GetMetaData
            value = int(get(f"Segment{i}_LabelValue")) if f"Segment{i}_LabelValue" in keys else 1
            index = int(get(f"Segment{i}_Layer")) if f"Segment{i}_Layer" in keys else i
            if name in found:
                raise ValueError(f"two segments are named {name!r}")
            found[name] = (index, value)
    else:
        if layers != 1:
            raise ValueError("a multi-layer label image needs Slicer segment names")
        values = np.unique(sitk.GetArrayViewFromImage(image))
        found = {str(int(v)): (0, int(v)) for v in values if v != 0}

    masks = {}
    for name, (index, value) in found.items():
        mask = sitk.Cast(layer(index) == value, sitk.sitkUInt8)
        if not np.any(sitk.GetArrayViewFromImage(mask)):
            raise ValueError(f"segment {name!r} has no voxel")
        masks[name] = mask
    return masks


def match_segments(segments: list[Segment], masks: dict[str, sitk.Image]) -> None:
    """Require the label map and the image to name the same segments."""
    unmapped = sorted(set(masks) - {s.name for s in segments})
    absent = sorted({s.name for s in segments} - set(masks))
    if unmapped or absent:
        raise ValueError(
            f"the label map and image disagree: image segments {unmapped} are not in "
            f"the map; map segments {absent} are not in the image "
            f"(it has {sorted(masks)})"
        )


def physical_x(image: sitk.Image, voxels: np.ndarray) -> np.ndarray:
    """Physical x (left-right in LPS) of the nonzero voxels of a boolean zyx array."""
    zyx = np.argwhere(voxels)
    direction = np.reshape(image.GetDirection(), (3, 3))
    step = direction[0] * np.asarray(image.GetSpacing())
    x: np.ndarray = image.GetOrigin()[0] + zyx[:, ::-1] @ step
    return x


def left_fraction(mask: sitk.Image, midline_x: float) -> float:
    """Fraction of a mask's voxels left of the midline; LPS +x is left."""
    x = physical_x(mask, sitk.GetArrayViewFromImage(mask) != 0)
    return float(np.mean(x > midline_x))


def tissue_fraction(mask: sitk.Image, tissue: sitk.Image) -> float:
    """Return the fraction of tissue-grid voxels a mask touches that are tissue; 0 if none, as in a wrong frame."""
    touched = sitk.Resample(
        sitk.Cast(mask != 0, sitk.sitkFloat32),
        tissue,
        sitk.Transform(),
        sitk.sitkLinear,
        0.0,
    )
    voxels = sitk.GetArrayViewFromImage(touched) > 0
    if not voxels.any():
        return 0.0
    inside = sitk.GetArrayViewFromImage(tissue) != 0
    return float((voxels & inside).sum() / voxels.sum())


def choose_hemisphere(segment: Segment, left: float) -> Side:
    """Return the hemisphere a segment traces: detected, or the map's where detection is unsure.

    A map contradicting a one-sided segment is an error, as a swapped left and right is the likelier mistake.
    """
    detected: Side = "both"
    if max(left, 1 - left) >= ONE_SIDED:
        detected = "left" if left > 0.5 else "right"
    stated = segment.hemisphere
    if stated is None or stated == detected:
        return detected
    if detected != "both":
        raise ValueError(
            f"segment {segment.name!r} lies {max(left, 1 - left):.0%} in the "
            f"{detected} hemisphere, but the label map says {stated}"
        )
    return stated


def template_side(signed: np.ndarray, terminology: Terminology, segment: Segment, side: Side) -> np.ndarray:
    """Voxels of a lateralized annotation in the segment's structures on ``side``.

    Every structure must label some voxel on each side kept, so a structure the
    annotation lacks fails here rather than adding nothing to the term.
    """
    sides: list[Literal["left", "right"]] = ["left", "right"] if side == "both" else [side]
    present = set(np.unique(signed).tolist())
    wanted, errors = set(), []
    for term in segment.structures:
        for s in sides:
            try:
                wanted |= set(lateral.values_present(terminology, term, present, s))
            except LookupError as err:
                errors.append(f"segment {segment.name!r}: {err}")
    if errors:
        raise LookupError("; ".join(errors))
    return np.isin(signed, sorted(wanted))
