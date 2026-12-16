"""Handwritten Notes to Digital Text Converter (Streamlit)."""
import hashlib

import streamlit as st

from utils.image_utils import load_image, preprocess_image
from utils.ocr_utils import (clean_text, create_reader, create_trocr, extract_lines,
                             extract_lines_trocr, get_logger, save_text)

st.set_page_config(page_title="Handwritten Notes to Text", page_icon="📝", layout="wide")
logger = get_logger()


@st.cache_resource(show_spinner="Loading OCR model (first run downloads it)...")
def load_reader():
    return create_reader()


@st.cache_resource(show_spinner="Loading handwriting model (first run downloads it)...")
def load_trocr():
    return create_trocr()


st.title("Handwritten notes to digital text")
st.write("Upload a clear photo or scan of your notes, then convert it to editable text.")

engine = st.sidebar.radio("Recognition engine", ["EasyOCR (fast)", "TrOCR (better handwriting)"])
threshold = st.sidebar.checkbox("Apply thresholding", value=False)
st.sidebar.caption("Thresholding can help with shadows or a dull background.")

uploaded = st.file_uploader("Handwritten image", type=["png", "jpg", "jpeg", "bmp"])
if uploaded is None:
    st.info("Choose an image to begin.")
    st.stop()

data = uploaded.getvalue()
# A new image or setting must never show the previous result.
key = (hashlib.sha256(data).hexdigest(), uploaded.name, threshold, engine)

try:
    image = load_image(data)
except ValueError as error:
    st.error(str(error))
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("Original")
    st.image(image, channels="BGR")

with right:
    st.subheader("Result")
    if st.button("Convert to text", type="primary"):
        try:
            with st.spinner("Reading handwriting..."):
                processed = preprocess_image(image, threshold)
                if engine.startswith("TrOCR"):
                    lines = extract_lines_trocr(load_reader(), load_trocr(), processed)
                    confidence = None
                else:
                    lines, confidence = extract_lines(load_reader(), processed)
                text = clean_text(lines)
                path = save_text(text, uploaded.name) if text else None
            st.session_state.result = (key, processed, text, confidence, path)
            logger.info("Converted %s with %s", uploaded.name, engine)
        except Exception as error:  # show the problem instead of crashing
            logger.exception("Conversion failed for %s", uploaded.name)
            st.error(f"Conversion failed: {error}")

    result = st.session_state.get("result")
    if result and result[0] == key:
        _, processed, text, confidence, path = result
        if not text:
            st.warning("No text found. Try a sharper image or turn thresholding off.")
        else:
            if confidence is not None:
                st.metric("OCR confidence", f"{confidence:.0%}")
            edited = st.text_area("Check and correct the text", text, height=200, key=path.name)
            st.code(edited, language=None, wrap_lines=True)  # has a copy button
            if edited != text:
                path.write_text(edited + "\n", encoding="utf-8")
            st.download_button("Download text file", edited, file_name=path.name)
            st.success(f"Saved to outputs/text_files/{path.name}")
        with st.expander("Preprocessed image"):
            st.image(processed)
