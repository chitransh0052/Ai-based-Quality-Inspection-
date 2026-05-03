import streamlit as st
import requests
from PIL import Image
import io


API_URL = "http://127.0.0.1:8000/extract_date"

st.title(" Smart Expiry Date Scanner")
st.write("Upload an image or use your camera to detect Expiry & Mfg Dates.")


tab1, tab2 = st.tabs([" Upload Image", " Live Camera"])

image_file = None

with tab1:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image_file = uploaded_file

with tab2:
    camera_photo = st.camera_input("Take a picture")
    if camera_photo:
        image_file = camera_photo


if image_file is not None:
  
    st.image(image_file, caption="Selected Image", use_column_width=True)
    
    if st.button("🔍 Scan for Dates"):
        with st.spinner("Processing image..."):
            try:
                
                image_file.seek(0)
                files = {"file": image_file}
                
               
                response = requests.post(API_URL, files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    
                    st.success("Extraction Complete!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Manufacturing Date", data.get("Mfg") or "Not Found")
                    with col2:
                        st.metric("Expiry Date", data.get("Expiry") or "Not Found")
                        
                    st.json(data) 
                else:
                    st.error("Error from API")
                    st.write(response.text)
                    
            except Exception as e:
                st.error(f"Failed to connect to Backend. Is it running? Error: {e}")