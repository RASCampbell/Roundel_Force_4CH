# --------------------------------------------------------------
# Configure Streamlit page
# --------------------------------------------------------------
from roundel_utils import *
import hashlib
import os
import sax_prep
st.set_page_config(page_title="Roundel", page_icon="⭕️", layout='wide')

# -----------------------------
# Pick a SAX cine stack from a DICOM folder (+ optional pre-segmented mask)
# -----------------------------
data_path = 'data/case'


@st.cache_data(show_spinner="Scanning DICOM folder...")
def scan_stacks(folder, _rescan):
    return sax_prep.group_into_stacks(sax_prep.scan_dicom_folder(folder))


def _fmt_date(d):
    return f"{d[6:8]}-{d[4:6]}-{d[:4]}" if len(d) == 8 and d.isdigit() else (d or "unknown")


with st.sidebar:
    st.header("Load SAX series")
    folder = st.text_input("DICOM folder", value=os.environ.get("FORCE_DICOM_DIR", ""),
                           placeholder="path/to/dicom/folder",
                           help="Searched recursively. Series that share study, description, "
                                "orientation and image size are grouped into one stack.")
    if st.button("Scan folder", use_container_width=True):
        st.session_state["rescan"] = st.session_state.get("rescan", 0) + 1

    stacks = []
    if folder and not os.path.isdir(folder):
        st.error("Folder not found.")
    elif folder:
        stacks = scan_stacks(folder, st.session_state.get("rescan", 0))
        if not stacks:
            st.warning("No DICOM images with slice geometry found in this folder.")

    if stacks:
        stack_idx = st.selectbox("SAX stack", range(len(stacks)), format_func=lambda i: stacks[i]["label"])
        series = stacks[stack_idx]["series"]
        if len(series) > 1:
            by_uid = {s["seriesuid"]: s for s in series}
            picked = st.multiselect(
                "Series in stack", list(by_uid), default=list(by_uid),
                format_func=lambda u: f"{by_uid[u]['seriesnumber']} · {by_uid[u]['n_files']} images",
                help="Deselect any series that shouldn't be part of the stack (e.g. repeats).")
            series = [by_uid[u] for u in picked]

        use_mask = st.checkbox("I have a pre-segmented mask")
        mask_path = st.text_input(
            "Mask file (.nii / .nii.gz)", disabled=not use_mask,
            help="Shape (rows, cols, slices, frames) matching the stack; labels "
                 "0 background, 1 myocardium, 2 blood pool. Without a mask the "
                 "segmentation model runs once ED/ES are confirmed.")

        if st.button("Load", type="primary", use_container_width=True, disabled=not series):
            mask_path = mask_path.strip() if use_mask else ""
            if use_mask and not os.path.isfile(mask_path):
                st.error("Mask file not found.")
            else:
                files = [f for s in series for f in s["files"]]
                case_uid = series[0]["seriesuid"]
                try:
                    with st.spinner("Reading DICOMs..."):
                        case = sax_prep.build_case(data_path, files, case_uid, mask_path or None)
                except ValueError as e:
                    st.error(str(e))
                else:
                    # cached edits are keyed on the exact inputs, so a different
                    # series selection or mask never picks up the wrong edits
                    sig = "\n".join(sorted(files) + [case["mask_source"] or "model"])
                    case.update({
                        "case_key": f"{case_uid}__{hashlib.sha1(sig.encode()).hexdigest()[:10]}",
                        "patient": series[0]["patient"] or "unknown",
                        "study_date": _fmt_date(series[0]["studydate"]),
                        "description": series[0]["description"],
                        "n_series": len(series),
                    })
                    st.session_state["case"] = case
                    st.rerun()

case = st.session_state.get("case")
st.write('# Roundel App (SAX)')
if case is None:
    st.info("Enter the path to a DICOM folder in the sidebar, check the DICOM series it finds and select the ones belonging to the SAX stack, then press **Load**.")
    st.stop()

sax_series_uid = case["seriesuid"]
patient, study_date, description = case["patient"], case["study_date"], case["description"]
# align_4ch reads the SAX slice geometry from this CSV
st.session_state["force_sax_csv"] = case["sax_csv"]

initialize_app(data_path, patient, study_date, sax_series_uid, case_key=case["case_key"], preprocess=True)
pixelspacing, thickness = st.session_state.raw['pixelspacing'], st.session_state.raw['thickness']
mask_txt = "pre-segmented" if case["mask_source"] else "segmentation model"

# Display metadata in the app
uid_txt = sax_series_uid if case["n_series"] == 1 else f"{sax_series_uid} (+{case['n_series'] - 1} more series)"
st.markdown(f"**SAX Series UID:** {uid_txt} | **Patient:** {patient} | **Study Date:** {study_date}")
st.markdown(f"**Description:** {description} | **Pixel Size**: {pixelspacing} x {pixelspacing}mm | "
            f"**Slice Thickness**: {thickness} mm | **Mask**: {mask_txt}")

# --------------------------------------------------------------
# App
# --------------------------------------------------------------

view = st.segmented_control(
    "Tab",
    options=["EDV/ESV Finder 🔍", "Mask Editor 📝", "Final Result ✅"],
    default = "EDV/ESV Finder 🔍",
    label_visibility='hidden'
)
st.divider()

# --------------------------------------------------------------
# EDV/ESV Finder 
# --------------------------------------------------------------
if view == "EDV/ESV Finder 🔍":
    edv_esv_view()


# --------------------------------------------------------------
# Mask Editor 
# --------------------------------------------------------------


if view == "Mask Editor 📝":
    # try:
    mask_editor_view()
    # except:
    #     st.rerun()

# --------------------------------------------------------------
# Final Result
# --------------------------------------------------------------

if view == "Final Result ✅":
    if not st.session_state.edv_esv_selected["confirmed"]:
        st.error("Select and confirm EDV/ESV first.")
        st.stop()

    raw = st.session_state.raw
    preprocessed = st.session_state.preprocessed

    raw_image = raw["image"]
    raw_mask = raw["mask"]
    raw_edv = raw["raw_edv"]
    raw_esv = raw["raw_esv"]
    raw_mass = raw["raw_mass"]
    raw_ef = raw["raw_ef"]
    preprocessed_image = preprocessed["image"]
    H, W, D, T, N = [preprocessed[k] for k in ["H","W","D","T","N"]]

    edited_mask=st.session_state['edited_mask']
    x_min, y_min, x_max, y_max = preprocessed['crop_box']
    dia_idx=st.session_state.edv_esv_selected['dia_idx']
    sys_idx=st.session_state.edv_esv_selected['sys_idx']

    edited_mask = cv_zoom(edited_mask, 
                          zoom = [1/st.session_state['subpixel_resolution'],1/st.session_state['subpixel_resolution'],1,1], 
                          interpolation=cv2.INTER_NEAREST)

    final_gif_path = f'results/gifs/{sax_series_uid}.gif'
    # Compute metrics
    volume, masses, edv, esv, sv, ef, mass = calculate_sax_metrics(
        edited_mask, pixelspacing, thickness, dia_idx, sys_idx)

    # Create full-size arrays
    final_mask_2d = np.zeros(raw_mask.shape, dtype=raw_mask.dtype)
    final_mask_2d[y_min:y_max, x_min:x_max, :, [dia_idx, sys_idx], 1:] = edited_mask[:, :, :, [dia_idx, sys_idx], 1:]
    final_mask_2d = np.argmax(final_mask_2d, -1)
    
    make_video(
        preprocessed_image,
        edited_mask,
        mask_frames=[dia_idx, sys_idx],
        save_file=edited_gif_path
    )

    make_video(
        raw_image,
        np.eye(N, dtype=np.uint8)[final_mask_2d],
        save_file=final_gif_path, 
        mask_frames=[dia_idx, sys_idx],
        scale = 1.5
    )

    col1, _, col2, col3 = st.columns([0.08, 0.05,0.2, 0.3])
    with col1:
        st.caption('Metrics')
        st.metric("End-Diastolic Volume", f"{edv:.1f} mL",
                  delta=None if edv==raw_edv else f"{edv-raw_edv:.1f} mL")
        st.metric("End-Systolic Volume", f"{esv:.1f} mL",
                  delta=None if esv==raw_esv else f"{esv-raw_esv:.1f} mL")
        st.metric("Ejection Fraction", f"{ef:.1f} %",
                  delta=None if round(ef,1)==round(raw_ef,1) else f"{ef-raw_ef:.1f} %")
        st.metric("Myocardial Mass", f"{mass:.1f} g",
                  delta=None if mass==raw_mass else f"{mass-raw_mass:.1f} g")


        if st.button('Save Masks and Metrics', type='primary', use_container_width=True):
            st.success('Masks and Metrics Saved!')
            save_mask(final_mask_2d, f'results/masks/{sax_series_uid}.nii.gz')
            
            if os.path.exists(st.session_state['cache_mask_path']):
                os.remove(st.session_state['cache_mask_path'])

            df = pd.DataFrame({
                "sax_series_uid": [sax_series_uid],
                "edv_frame": [dia_idx],
                "esv_frame": [sys_idx],

                "edv": [edv],
                "esv": [esv],
                "stroke_volume": [sv],
                "ejection_fraction": [ef],
                "mass": [mass],

                "pixelspacing": [pixelspacing],
                "thickness": [thickness],

                "num_slices": [edited_mask.shape[2]],
                "num_frames": [edited_mask.shape[3]],
                }).to_csv(f'results/edited_sax_df/{sax_series_uid}.csv', index = False)

    with col2:
        st.caption('Final Cropped Mask')
        st.image(edited_gif_path)
    

    with col3:
        st.caption('Final Full-Sized Mask')
        st.image(final_gif_path)