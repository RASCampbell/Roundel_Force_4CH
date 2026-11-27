"""sax_prep.py — turn a picked SAX DICOM series (+ optional mask) into the
image___/masks___/saxdf___ files the app loads.

The image volume follows the Roundel convention: ``image[row, col, slice, time]``,
built from ``pixel_array`` with slices ordered by ``ImagePositionPatient[2]``
("slicelocation") and frames by ``TriggerTime``. Any pre-segmented mask must be
in that same layout.

The saxdf CSV keeps one row per DICOM (orientation/position/slicelocation/...),
which is also what align_4ch reads to place SAX slices on the 4CH view.
"""

import os

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from pydicom.errors import InvalidDicomError

# align_4ch reads this to match the overlay's slice order to the image volume.
# Volumes built here are never flipped.
SAX_SLICE_FLIP = False


# --------------------------------------------------------------------------
# Folder scan (headers only)
# --------------------------------------------------------------------------
def _read_header(path):
    """Header-only read. Files without the DICM preamble are only accepted when
    they have a .dcm extension (many exports omit the preamble)."""
    try:
        return pydicom.dcmread(path, stop_before_pixels=True)
    except InvalidDicomError:
        if path.lower().endswith(".dcm"):
            try:
                return pydicom.dcmread(path, stop_before_pixels=True, force=True)
            except Exception:
                return None
        return None
    except Exception:
        return None


def scan_dicom_folder(folder):
    """Walk ``folder`` recursively and group DICOM files by SeriesInstanceUID.

    Returns a list of dicts (sorted by series number) with keys: seriesuid,
    description, seriesnumber, patient, studydate, n_files, n_slices, files.
    """
    series = {}
    for root, _dirs, fnames in os.walk(folder):
        for fn in fnames:
            if fn.startswith("."):
                continue
            path = os.path.join(root, fn)
            ds = _read_header(path)
            uid = getattr(ds, "SeriesInstanceUID", None) if ds is not None else None
            if not uid:
                continue
            iop = getattr(ds, "ImageOrientationPatient", None)
            s = series.setdefault(uid, {
                "seriesuid": str(uid),
                "studyuid": str(getattr(ds, "StudyInstanceUID", "") or ""),
                "orientation": (tuple(round(float(v), 2) for v in iop)
                                if iop is not None else None),
                "size": (getattr(ds, "Rows", None), getattr(ds, "Columns", None)),
                "description": str(getattr(ds, "SeriesDescription", "") or ""),
                "seriesnumber": getattr(ds, "SeriesNumber", None),
                "patient": str(getattr(ds, "PatientID", "") or ""),
                "studydate": str(getattr(ds, "StudyDate", "") or ""),
                "files": [],
                "_positions": set(),
            })
            s["files"].append(path)
            ipp = getattr(ds, "ImagePositionPatient", None)
            if ipp is not None:
                s["_positions"].add(tuple(round(float(v), 2) for v in ipp))

    out = []
    for s in series.values():
        s["files"].sort()
        s["n_files"] = len(s["files"])
        s["n_slices"] = len(s.pop("_positions"))
        try:
            s["seriesnumber"] = int(s["seriesnumber"])
        except (TypeError, ValueError):
            s["seriesnumber"] = None
        out.append(s)
    out.sort(key=lambda s: (s["seriesnumber"] is None, s["seriesnumber"] or 0, s["description"]))
    return out


def group_into_stacks(series):
    """Group scanned series into candidate SAX stacks.

    Scanners store a SAX cine either as one multi-slice series or as one series
    per slice. Series that share study, description, orientation and image size
    are grouped together so the per-slice case can be loaded as a single stack.
    Returns a list of dicts: label, series (list), n_slices, n_files.
    """
    groups = {}
    for s in series:
        if s["orientation"] is None or s["n_slices"] == 0:
            continue                       # no geometry -> can't be stacked
        key = (s["studyuid"], s["description"], s["orientation"], s["size"])
        groups.setdefault(key, []).append(s)

    stacks = []
    for members in groups.values():
        n_slices = sum(m["n_slices"] for m in members)
        n_files = sum(m["n_files"] for m in members)
        nums = [m["seriesnumber"] for m in members if m["seriesnumber"] is not None]
        if not nums:
            num_txt = ""
        elif len(members) == 1:
            num_txt = f"series {nums[0]}"
        else:
            num_txt = f"series {min(nums)}–{max(nums)}"
        desc = members[0]["description"] or "(no description)"
        stacks.append({
            "label": f"{desc} · {n_slices} slice{'s' if n_slices != 1 else ''} · "
                     f"~{n_files // max(n_slices, 1)} frames · {num_txt}",
            "series": members,
            "n_slices": n_slices,
            "n_files": n_files,
        })
    # most slices first: the SAX stack is usually the largest group
    stacks.sort(key=lambda st_: (-st_["n_slices"], st_["label"]))
    return stacks


# --------------------------------------------------------------------------
# Series -> 4D volume
# --------------------------------------------------------------------------
def _float_or_nan(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def load_sax_series(files):
    """Read a SAX cine series and return ``(image, sax_df)``.

    image:  float32 array (rows, cols, slices, frames)
    sax_df: one row per used DICOM, ordered (slicelocation, triggertime)

    Raises ValueError with a readable message if the files don't form a
    regular slices x frames cine stack.
    """
    rows, images, skipped = [], [], 0
    for path in files:
        try:
            ds = pydicom.dcmread(path, force=True)
            px = ds.pixel_array
        except Exception:
            skipped += 1
            continue
        if (px.ndim != 2 or getattr(ds, "MRAcquisitionType", "") == "3D"
                or not all(hasattr(ds, t) for t in ("ImagePositionPatient",
                                                     "ImageOrientationPatient",
                                                     "PixelSpacing"))):
            skipped += 1
            continue

        ipp = [float(v) for v in ds.ImagePositionPatient]
        iop = [float(v) for v in ds.ImageOrientationPatient]
        thickness = _float_or_nan(getattr(ds, "SpacingBetweenSlices", None))
        if np.isnan(thickness):
            thickness = _float_or_nan(getattr(ds, "SliceThickness", None))
        rows.append({
            "uid": str(ds.SOPInstanceUID),
            "seriesuid": str(ds.SeriesInstanceUID),
            "file": path,
            "triggertime": _float_or_nan(getattr(ds, "TriggerTime", None)),
            "instancenumber": _float_or_nan(getattr(ds, "InstanceNumber", None)),
            "thickness": round(thickness, 3),
            "pixelspacing": round(float(ds.PixelSpacing[0]), 3),
            "orientation": [round(v, 3) for v in iop],
            "position": [round(v, 3) for v in ipp],
            "slicelocation": round(ipp[2], 3),
            "_img": len(images),
        })
        images.append(px)

    if not rows:
        raise ValueError("None of the selected files contain a decodable 2D image with "
                         "slice geometry (ImagePositionPatient/ImageOrientationPatient/PixelSpacing).")

    df = pd.DataFrame(rows)
    df["triggertime"] = df["triggertime"].round(1)

    # Slice order: z-position (Roundel convention). If two distinct slices share
    # a z (unusual oblique planning), order along the slice normal instead.
    n_positions = df["position"].apply(tuple).nunique()
    if df["slicelocation"].nunique() < n_positions:
        iop = np.asarray(df["orientation"].iloc[0])
        normal = np.cross(iop[:3], iop[3:])
        df["slicelocation"] = df["position"].apply(lambda p: round(float(np.dot(p, normal)), 3))

    # Frame order: TriggerTime when it's present and distinct within every slice
    # (gated cine). Real-time / ungated cines often repeat one TriggerTime for
    # every frame of a slice, so fall back to InstanceNumber there.
    tt_usable = (df["triggertime"].notna().all()
                 and not df.duplicated(["slicelocation", "triggertime"]).any())
    frame_col = "triggertime" if tt_usable else "instancenumber"
    df["frameorder"] = df[frame_col]
    if df["frameorder"].isna().any():
        raise ValueError("Can't order the cine frames: TriggerTime is missing or repeated "
                         "within a slice, and InstanceNumber is missing.")

    df = df.sort_values(["slicelocation", "frameorder"]).reset_index(drop=True)

    if df.duplicated(["slicelocation", "frameorder"]).any():
        raise ValueError(f"Some slices have more than one image with the same {frame_col} "
                         "(repeated acquisitions?). Deselect the duplicate series.")
    frames_per_slice = df.groupby("slicelocation").size()
    if frames_per_slice.nunique() != 1:
        raise ValueError("Slices have different numbers of frames: "
                         f"{frames_per_slice.value_counts().to_dict()} (frames: number of slices).")
    shapes = {images[i].shape for i in df["_img"]}
    if len(shapes) != 1:
        raise ValueError(f"Images in the series have different sizes: {sorted(shapes)}")

    image = np.stack(
        [np.stack([images[i] for i in g["_img"]], axis=-1)
         for _, g in df.groupby("slicelocation", sort=True)],
        axis=-2,
    ).astype(np.float32)

    if skipped:
        print(f"sax_prep: skipped {skipped} file(s) without a decodable 2D image")
    return image, df.drop(columns=["_img"])


# --------------------------------------------------------------------------
# Optional mask
# --------------------------------------------------------------------------
def _to_label_map(mask):
    """Accept a label map (X,Y,S,T) / (X,Y,S) or one-hot (X,Y,S,T,C) and return
    an (X,Y,S,T) uint8 label map."""
    mask = np.asarray(mask)
    if mask.ndim == 5:
        return np.argmax(mask, -1).astype(np.uint8)
    if mask.ndim == 4:
        return np.rint(mask).astype(np.uint8)
    if mask.ndim == 3:
        return np.rint(mask).astype(np.uint8)[..., np.newaxis]
    raise ValueError(f"Unexpected mask shape {mask.shape}")


def load_mask(mask_path, image_shape):
    """Load a pre-segmented mask (.nii/.nii.gz) and check it matches the image.

    Labels follow the app convention: 0 background, 1 myocardium, 2 blood pool.
    """
    labels = _to_label_map(nib.load(mask_path).dataobj)
    if labels.shape != tuple(image_shape):
        raise ValueError(f"Mask shape {labels.shape} doesn't match the image shape "
                         f"{tuple(image_shape)} (rows, cols, slices, frames).")
    if not labels.any():
        raise ValueError("The mask is empty (all background).")
    return labels


# --------------------------------------------------------------------------
# Build the case files the app loads
# --------------------------------------------------------------------------
def build_case(data_path, files, case_uid, mask_path=None):
    """Write image___/saxdf___ (and masks___ when a mask is given) for the
    stack into ``data_path`` under ``case_uid`` and return a dict describing
    the case.

    A stale masks___ file from an earlier load of the same case is removed
    when no mask is given, so the app runs the segmentation step instead.
    """
    image, sax_df = load_sax_series(files)
    uid = case_uid

    os.makedirs(data_path, exist_ok=True)
    img_path = os.path.join(data_path, f"image___{uid}.nii.gz")
    msk_path = os.path.join(data_path, f"masks___{uid}.nii.gz")
    csv_path = os.path.join(data_path, f"saxdf___{uid}.csv")

    labels = load_mask(mask_path, image.shape) if mask_path else None

    nib.save(nib.Nifti1Image(image, np.eye(4)), img_path)
    sax_df.to_csv(csv_path, index=False)
    if labels is not None:
        nib.save(nib.Nifti1Image(labels, np.eye(4)), msk_path)
    elif os.path.exists(msk_path):
        os.remove(msk_path)

    return {
        "seriesuid": uid,
        "image_shape": image.shape,
        "sax_csv": csv_path,
        "mask_source": os.path.abspath(mask_path) if mask_path else None,
    }
