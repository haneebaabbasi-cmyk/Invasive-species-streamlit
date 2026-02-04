from ultralytics import YOLO
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile

# Page Config
st.set_page_config(
    page_title="Object Detection App",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
        color: white;
    }
    .main-header {
        font-family: 'Inter', sans-serif;
        text-align: center;
        color: #00d4ff;
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.5);
    }
    .upload-text {
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 20px;
    }
    .uploaded-img {
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.5);
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">✨ YOLOv8 Object Detection ✨</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #a0a0b0;">Powered by Ultralytics YOLOv8</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Model Selection
    model_type = st.radio(
        "Select Model",
        ["Custom Model (best.pt)", "YOLOv8 Nano (yolov8n.pt)"],
        index=0,
        help="Choose between your custom trained model or the standard YOLOv8 pre-trained model."
    )
    
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
    
    st.markdown("---")
    st.markdown("### About")
    st.info("Upload an image to detect objects using the selected YOLOv8 model.")

# Load Model
@st.cache_resource
def load_model(model_path):
    model = YOLO(model_path)
    return model

try:
    path = 'best.pt' if model_type == "Custom Model (best.pt)" else 'yolov8n.pt'
    model = load_model(path)
    st.sidebar.success(f"Loaded: {path}")
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")
    # Don't stop immediately if best.pt is missing, maybe let them switch?
    # but for now, show error


# Main Content
col1, col2 = st.columns([1, 1])

uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])

if uploaded_file is not None:
    # Convert the file to an opencv image.
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    
    # Convert BGR to RGB for display and processing
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    with col1:
        st.markdown("### 📥 Original Image")
        st.image(image_rgb, channels="RGB", use_column_width=True, caption="Uploaded Image")

    # Run inference
    with st.spinner('Detecting objects...'):
        results = model.predict(image_rgb, conf=confidence_threshold)
        
        # Visualize the results
        # Plot method returns a BGR numpy array
        res_plotted = results[0].plot() 
        res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

    with col2:
        st.markdown("### 📤 Detected Objects")
        st.image(res_rgb, channels="RGB", use_column_width=True, caption="Result")
        
    # Show textual results
    with st.expander("See Detection Details"):
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            conf = float(box.conf[0])
            st.write(f"- **{class_name}**: {conf:.2f} confidence")

else:
    st.markdown('<div class="upload-text">👆 Upload an image to get started!</div>', unsafe_allow_html=True)
