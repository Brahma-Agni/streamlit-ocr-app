import streamlit as st
import cv2
import numpy as np
import pytesseract

st.set_page_config(page_title="OCR Extractor", page_icon="📝")

st.title("📝 OCR Text Extractor")
st.write("Upload an image below, and the AI will extract any text it finds.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Load image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # 2. Pre-processing for better accuracy
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    processed_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    # 3. Extract text
    with st.spinner("Extracting text... please wait."):
        text = pytesseract.image_to_string(processed_img)
    
    # 4. Display results side-by-side using columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Image")
        st.image(img, use_container_width=True)
        
    with col2:
        st.subheader("Extracted Text")
        if text.strip():
            st.text_area("Result:", value=text, height=300)
            st.download_button("Download Text", text, file_name="extracted_text.txt")
        else:
            st.warning("No text could be found in this image.")
