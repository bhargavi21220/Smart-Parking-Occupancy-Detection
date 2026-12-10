
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Smart Parking AI",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0b1220;
    color: #f8fafc;
}

/* Main text */
.stApp p,
.stApp label,
.stApp li {
    color: #e2e8f0;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #f8fafc !important;
}

/* Main title */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #60a5fa !important;
    margin-bottom: 8px;
}

/* Subtitle */
.subtitle {
    font-size: 16px;
    color: #cbd5e1 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111c2e;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p {
    color: #f1f5f9 !important;
}

/* Sidebar class cards */
.side-free {
    background: #dcfce7;
    color: #166534 !important;
    padding: 15px;
    border-radius: 10px;
    font-weight: bold;
    margin-bottom: 12px;
}

.side-busy {
    background: #fee2e2;
    color: #991b1b !important;
    padding: 15px;
    border-radius: 10px;
    font-weight: bold;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #17243a;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

div[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

div[data-testid="stMetricValue"] {
    color: #60a5fa !important;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #17243a;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] small {
    color: #f8fafc !important;
}

/* Prediction result card */
.result-card {
    background-color: #17243a;
    padding: 28px;
    border-radius: 15px;
    border: 1px solid #334155;
    text-align: center;
    min-height: 190px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.result-title {
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
}

.result-description {
    color: #cbd5e1 !important;
    font-size: 14px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8 !important;
    font-size: 13px;
    padding: 15px;
}

/* Divider */
hr {
    border-color: #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD CNN MODEL
# ==================================================

@st.cache_resource
def load_cnn_model():
    return load_model("parking_cnn_model.keras")


model = load_cnn_model()


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🅿️ Smart Parking AI")

    st.markdown("---")

    st.subheader("About Project")

    st.write(
        "An intelligent parking occupancy "
        "detection system powered by "
        "Convolutional Neural Networks."
    )

    st.markdown("---")

    st.subheader("Prediction Classes")

    st.markdown(
        '<div class="side-free">🟢 FREE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="side-busy">🚗 OCCUPIED</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.subheader("Technologies")

    st.write("🐍 Python")
    st.write("🧠 TensorFlow / CNN")
    st.write("📊 NumPy")
    st.write("🌐 Streamlit")
    st.write("🖼️ PIL / Image Processing")

    st.markdown("---")

    st.caption("Deep Learning Project")


# ==================================================
# 5. MAIN HEADER
# ==================================================

st.markdown(
    '<div class="main-title">'
    'Smart Parking Occupancy Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered parking space classification using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==================================================
# 6. PROJECT METRICS
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Model Architecture",
        value="CNN"
    )

with col2:
    st.metric(
        label="Test Accuracy",
        value="96.19%"
    )

with col3:
    st.metric(
        label="Classification Classes",
        value="2"
    )

st.markdown("---")


# ==================================================
# 7. IMAGE UPLOAD
# ==================================================

st.subheader("📤 Upload Parking Image")

st.write(
    "Upload a parking space image to identify "
    "whether the parking space is FREE or OCCUPIED."
)

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=["jpg", "jpeg", "png"]
)


# ==================================================
# 8. IMAGE PROCESSING AND PREDICTION
# ==================================================

if uploaded_file is not None:

    try:

        # Read uploaded image
        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(image).convert("RGB")

        # Resize image
        processed_image = image.resize((64, 64))

        # Convert image into NumPy array
        image_array = np.array(
            processed_image,
            dtype=np.float32
        )

        # Normalize image
        image_array = image_array / 255.0

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # CNN prediction
        occupied_probability = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        free_probability = 1 - occupied_probability

        # Display image and result
        image_col, result_col = st.columns(2)

        with image_col:

            st.subheader("📷 Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with result_col:

            st.subheader("🔍 Prediction Result")

            if occupied_probability > 0.5:

                status = "OCCUPIED"
                emoji = "🚗"
                result_color = "#f87171"
                description = "This parking space is occupied."

            else:

                status = "FREE"
                emoji = "🟢"
                result_color = "#4ade80"
                description = "This parking space is available."

            # Render prediction card
            result_html = (
                f'<div class="result-card">'
                f'<div style="font-size:55px;">{emoji}</div>'
                f'<div class="result-title" style="color:{result_color};">'
                f'{status}'
                f'</div>'
                f'<div class="result-description">'
                f'{description}'
                f'</div>'
                f'</div>'
            )

            st.markdown(
                result_html,
                unsafe_allow_html=True
            )


        # ==================================================
        # 9. PREDICTION PROBABILITIES
        # ==================================================

        st.markdown("---")

        st.subheader("📊 Prediction Probabilities")

        prob_col1, prob_col2 = st.columns(2)

        with prob_col1:

            st.write("🟢 FREE Probability")

            st.progress(free_probability)

            st.write(f"**{free_probability:.2%}**")

        with prob_col2:

            st.write("🚗 OCCUPIED Probability")

            st.progress(occupied_probability)

            st.write(f"**{occupied_probability:.2%}**")


    except Exception as e:

        st.error(f"Unable to process image: {e}")


else:

    st.info(
        "👆 Please upload a parking image "
        "to get the prediction."
    )


# ==================================================
# 10. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'Smart Parking Occupancy Detection'
    '<br>'
    'Powered by CNN | TensorFlow | Streamlit'
    '</div>',
    unsafe_allow_html=True
)
