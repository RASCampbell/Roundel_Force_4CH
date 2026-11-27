# Roundel App (SAX)

A Streamlit app for reviewing and correcting left-ventricle segmentations on cardiac MRI short-axis (SAX) cine stacks.

You load a SAX stack straight from DICOM and choose the end-diastolic (ED) and end-systolic (ES) frames. If you supply a mask, the app uses it. If you don't, a 3D UNet segments the two frames. You can then edit the masks slice by slice and save the corrected masks along with the volumes, ejection fraction and myocardial mass.

## Setup

### Dev container (recommended)

[.devcontainer/](.devcontainer/) builds a Python 3.10 image with all dependencies, including CPU-only PyTorch. Open the repo in VS Code and choose **Reopen in Container**.

`devcontainer.json` bind-mounts a lab data share (`/media/aviary-nas/...`). Edit or remove that mount if the path doesn't exist on your machine.

### Local virtual environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` pins the versions used in the dev container. The system packages `libopenexr-dev` and `fonts-dejavu-core` are only installed by the Dockerfile. Without the font, gif labels fall back to a smaller default font.

### Model weights

The segmentation model loads `models/initial_unet_model.pth`. The `models/` folder is not tracked in git, so copy the weights there before loading a series without a mask.

## Running

```bash
streamlit run roundel_app.py
```

Set `FORCE_DICOM_DIR` to pre-fill the DICOM folder box.

## Workflow

### 1. Load a series (sidebar)

1. Enter the path to a DICOM folder. It is searched recursively and scanned as soon as you enter it. Press **Scan folder** to pick up files added later.
2. Pick the **SAX stack**. Series that share study, description, orientation and image size are grouped. A stack may be stored as one multi-slice series or as one series per slice. If it has several series, you can deselect any that don't belong, such as repeats.
3. Optionally tick **I have a pre-segmented mask** and give the path to a `.nii` or `.nii.gz` file (see [Mask format](#mask-format)).
4. Press **Load**.

### 2. EDV/ESV Finder

Use the two sliders to choose the ED and ES frames. The cine shows every slice. Then press **Confirm EDV | ESV**.

- **No mask supplied:** the segmentation model runs on the two chosen frames, with a progress bar.
- **Mask supplied:** the sliders start at the frames with the largest and smallest blood-pool volume.

After confirming, the ED and ES images are shown with the mask overlaid. Check them before moving on. The frames can't be changed afterwards without reloading the case.

### 3. Mask Editor

The editor shows the ED or ES frame one slice at a time. You paint or erase **myocardium** and **blood pool** with thin, medium or thick brushes. Strokes are smoothed and hole-filled.

The right-hand panel has four views:

| View | Shows |
| --- | --- |
| Static | The edited mask across all slices |
| 3D | A surface render of the edited mask for the current frame |
| 4D | The original (unedited) segmentation across the cine |
| 4CH | The current SAX slice's position on a 4-chamber view (see [4CH cross-reference](#4ch-cross-reference)) |

Edits are cached as you go, so reloading the same case restores them. **Mark for Review** adds the case to `results/review.csv`.

### 4. Final Result

This tab shows the EDV, ESV, ejection fraction and myocardial mass. Each value also shows how much it changed from the original mask. **Save Masks and Metrics** writes:

| File | Contents |
| --- | --- |
| `results/masks/<series_uid>.nii.gz` | Full-size label map with the edited ED and ES frames |
| `results/edited_sax_df/<series_uid>.csv` | Frames, volumes, EF, mass, pixel spacing, thickness |
| `results/gifs/<series_uid>.gif` | Overlay of the final mask |

When a stack is made of several series, `<series_uid>` is the UID of the first one.

## Data conventions

### Image layout

Images are stored as `image[row, col, slice, frame]`, built from each DICOM's `pixel_array`. This matches the Roundel-Clinical pipeline, so masks from that pipeline line up.

- **Slice order:** ascending `ImagePositionPatient[2]`. If two slices share a z position, the app orders them along the slice normal instead.
- **Frame order:** `TriggerTime` when it is distinct within every slice. Otherwise `InstanceNumber`, because real-time or ungated cines often repeat one trigger time for every frame.
- **Pixel size:** `PixelSpacing[0]`.
- **Slice thickness:** `SpacingBetweenSlices`, falling back to `SliceThickness`.

Enhanced multi-frame DICOMs and 3D acquisitions aren't supported. Files without slice geometry (for example secondary captures) are skipped.

### Mask format

A pre-segmented mask must:

- have shape `(rows, cols, slices, frames)` matching the loaded stack (one-hot `(..., C)` is also accepted)
- use the labels 0 = background, 1 = myocardium, 2 = blood pool

The app reports a wrong shape or an empty mask when you press **Load**.

### Segmentation model

[segmentation.py](segmentation.py) wraps a 3D UNet ported from Roundel-Clinical. The model predicts five classes: background, LV, RV, LV myocardium and RV myocardium. RV labels are dropped and the rest are mapped to the app's labels.

Only the confirmed ED and ES frames are segmented. The entry point is:

```python
segment_sax(image, pixelspacing, thickness, frames, progress=None) -> uint8 label map
```

To swap in a different model, keep this signature and the label convention. The app checks the output's shape and labels before using it.

## 4CH cross-reference

The 4CH view draws the current SAX slice's position on a 4-chamber cine, using the SAX geometry saved when the stack is loaded. The 4CH DICOM folder isn't picked in the app yet. It comes from these environment variables:

| Variable | Purpose |
| --- | --- |
| `FORCE_4CH_DIR` | Folder containing the 4CH cine DICOMs |
| `FORCE_4CH_LOC_INDEX` | Which 4CH slice to show if the folder has several (default: the one with the most frames) |
| `FORCE_WINDOW_PCT_LOW`, `FORCE_WINDOW_PCT_HIGH` | Percentile contrast stretch for the 4CH image (default 1 / 99) |
| `FORCE_USE_STORED_WINDOW` | Set to `1` to use the DICOM's stored window instead |

## Files

| Path | Purpose |
| --- | --- |
| [roundel_app.py](roundel_app.py) | Streamlit entry point: sidebar loader, tabs, Final Result |
| [roundel_utils.py](roundel_utils.py) | App state, EDV/ESV Finder, Mask Editor, 3D/4D rendering, metrics |
| [sax_prep.py](sax_prep.py) | DICOM folder scan, stack grouping, volume building, mask loading |
| [segmentation.py](segmentation.py) | Segmentation entry point (`segment_sax`) |
| [UNet.py](UNet.py), [layer_util.py](layer_util.py), [model_utils.py](model_utils.py), [sliding_window_inference.py](sliding_window_inference.py) | Model definition, pre/post-processing and inference |
| [align_4ch.py](align_4ch.py) | 4CH cross-reference view |
| [clear_cache.py](clear_cache.py) | Clears cached and output files between test runs |

### Generated folders

None of these are tracked in git:

- **`data/case/`:** image, mask and geometry files built from the loaded DICOMs
- **`cache/`:** in-progress edits, the ED/ES selection, and model-generated masks for each case
- **`results/`:** saved outputs and temporary gifs

To reset between test runs:

```bash
python clear_cache.py            # lists the files, then asks before deleting
python clear_cache.py --yes      # deletes without asking
python clear_cache.py --dry-run  # only lists
```

The script keeps the folders themselves, so it is safe to run with the app open. Afterwards, refresh the page or press **Load** again.
