
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2

from PIL import Image
from pathlib import Path

from utils.gradcam import generate_gradcam
from utils.database import (
    initialize_database,
    save_investigation,
    get_investigations
)
from utils.pdf_report import generate_pdf_report
from utils.chatbot import generate_response


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DeepSight AI",
    page_icon="🔍",
    layout="wide"
)

MODEL_PATH = Path("models/deepfake_detection_recovered.keras")

initialize_database()


# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")
    resized_image = image.resize((128, 128))

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    image_array = tf.keras.applications.resnet50.preprocess_input(
        image_array
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# 4. IMAGE PREDICTION
# ==========================================

def predict_image(image, model):

    image_array = preprocess_image(image)

    prediction = float(
        model.predict(
            image_array,
            verbose=0
        )[0][0]
    )

    return prediction, image_array


# ==========================================
# 5. GRAD-CAM OVERLAY
# ==========================================

def create_overlay(image, heatmap):

    original = np.array(
        image.convert("RGB").resize((128, 128))
    )

    original_bgr = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.6,
        heatmap,
        0.4,
        0
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    return original, overlay


# ==========================================
# 6. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #070b13;
  --panel: #0d1523;
  --panel2: #111d2e;
  --line: rgba(148,163,184,.16);
  --text: #edf4ff;
  --muted: #91a1b8;
  --blue: #5b9cff;
  --cyan: #43d9e8;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
  color: var(--text);
  background:
    radial-gradient(ellipse at 78% -8%, rgba(36,103,214,.22), transparent 34%),
    radial-gradient(ellipse at 4% 30%, rgba(20,184,166,.09), transparent 28%),
    #070b13;
}
[data-testid="stHeader"] { background: rgba(7,11,19,.86); }
[data-testid="stAppViewContainer"] > .main .block-container {
  max-width: 1440px; padding: 2.3rem 3.1rem 4rem;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg,#0c1422 0%,#080e18 100%);
  border-right: 1px solid rgba(148,163,184,.13);
}
[data-testid="stSidebar"] > div:first-child { padding: 1.7rem 1.15rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#a4b2c7; }
.ds-brand { display:flex; align-items:center; gap:13px; padding:7px 5px 21px; }
.ds-brand-icon {
  width:48px;height:48px;border-radius:15px;display:flex;align-items:center;justify-content:center;
  color:white;font-size:24px;font-weight:800;
  background:linear-gradient(145deg,#2868e8,#18b7c9);
  box-shadow:0 10px 28px rgba(37,99,235,.28), inset 0 1px 0 rgba(255,255,255,.25);
}
.ds-brand-name { color:#f4f8ff;font-family:Manrope,sans-serif;font-size:21px;font-weight:800;letter-spacing:-.8px; }
.ds-brand-sub { color:#8495ad;font-size:9px;margin-top:3px;letter-spacing:1.5px;text-transform:uppercase; }
.ds-status {
  display:inline-flex;align-items:center;gap:8px;color:#a7f3d0;
  background:rgba(16,185,129,.08);border:1px solid rgba(52,211,153,.2);
  padding:7px 12px;border-radius:999px;font-size:11px;font-weight:700;
}
.ds-status-dot { width:7px;height:7px;border-radius:50%;background:#34d399;box-shadow:0 0 12px #34d399; }
[data-testid="stSidebar"] hr { border-color:rgba(148,163,184,.13);margin:1.2rem 0; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:7px; }
[data-testid="stSidebar"] [role="radiogroup"] > label {
  padding:11px 12px;border:1px solid transparent;border-radius:12px;
  background:transparent;transition:all .18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
  background:rgba(91,156,255,.07);border-color:rgba(91,156,255,.16);
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
  background:linear-gradient(100deg,rgba(37,99,235,.20),rgba(8,145,178,.08));
  border:1px solid rgba(91,156,255,.27);
}
[data-testid="stSidebar"] [role="radiogroup"] > label p { color:#dce8f8!important;font-weight:600; }
.main-title {
  font-family:Manrope,sans-serif;font-size:clamp(34px,4.2vw,52px);line-height:1.05;
  font-weight:800;letter-spacing:-2px;color:#f5f8ff;margin:0;
}
.subtitle { color:#9baac0;font-size:15px;margin-top:10px;max-width:650px;line-height:1.65; }
.ds-kicker { color:#64d9e8;font-size:10px;font-weight:800;letter-spacing:2px;text-transform:uppercase;margin-bottom:10px; }
.ds-hero {
  position:relative;overflow:hidden;border:1px solid rgba(107,153,220,.19);
  border-radius:22px;padding:29px 32px;margin:0 0 30px;
  background:linear-gradient(112deg,rgba(16,31,53,.97),rgba(10,20,35,.94) 58%,rgba(10,39,53,.78));
  box-shadow:0 20px 60px rgba(0,0,0,.22),inset 0 1px 0 rgba(255,255,255,.035);
}
.ds-hero:after {
  content:"";position:absolute;width:330px;height:330px;right:-100px;top:-190px;border-radius:50%;
  border:1px solid rgba(86,167,255,.17);box-shadow:0 0 0 35px rgba(86,167,255,.025),0 0 0 75px rgba(86,167,255,.018);
}
.ds-hero-top {display:flex;justify-content:space-between;align-items:center;gap:18px;position:relative;z-index:1;}
.ds-hero-copy {position:relative;z-index:1;}
.ds-hero-tag {display:inline-flex;align-items:center;gap:8px;color:#9debf1;font-size:10px;font-weight:800;letter-spacing:1.8px;text-transform:uppercase;margin-bottom:13px;}
.ds-hero-tag span {width:6px;height:6px;background:#42d5e5;border-radius:50%;box-shadow:0 0 10px #42d5e5;}
.ds-hero-desc {color:#a9b8cc;font-size:14px;margin-top:10px;line-height:1.6;}
.ds-hero-foot {display:flex;gap:22px;flex-wrap:wrap;margin-top:23px;color:#8fa3bc;font-size:11px;position:relative;z-index:1;}
.ds-hero-foot b {color:#e1ebf8;font-weight:700;margin-right:5px;}
h1,h2,h3 {font-family:Manrope,sans-serif!important;color:#f2f6ff!important;letter-spacing:-.55px;}
h2 {font-size:24px!important;} h3 {font-size:18px!important;}
[data-testid="stMetric"] {
  background:linear-gradient(145deg,rgba(19,33,54,.96),rgba(11,21,36,.96));
  border:1px solid rgba(130,163,205,.17);border-radius:16px;padding:17px 19px;
  box-shadow:0 12px 30px rgba(0,0,0,.16);min-height:112px;
}
[data-testid="stMetricLabel"] {color:#9aacc4!important;font-size:11px!important;font-weight:700!important;}
[data-testid="stMetricValue"] {color:#f4f8ff!important;font-family:Manrope,sans-serif;font-weight:800;}
.stButton>button,.stDownloadButton>button {
  border-radius:11px;min-height:44px;font-weight:700;border:1px solid rgba(105,157,226,.28);
  background:#13243a;color:#dceaff;transition:all .2s ease;
}
.stButton>button[kind="primary"] {
  background:linear-gradient(105deg,#2868e8,#087fba 60%,#0ba6b7);color:white;border:0;
  box-shadow:0 9px 25px rgba(24,105,214,.25);
}
.stButton>button:hover,.stDownloadButton>button:hover {
  border-color:#62c9e7;transform:translateY(-1px);box-shadow:0 10px 26px rgba(35,125,210,.16);
}
[data-testid="stFileUploader"] {
  background:linear-gradient(145deg,rgba(17,31,51,.94),rgba(10,20,34,.94));
  border:1px dashed rgba(89,166,232,.48);border-radius:18px;padding:15px;
}
[data-testid="stFileUploader"] section {background:transparent;}
[data-testid="stFileUploader"] button {border-radius:9px;}
[data-testid="stExpander"] {
  background:rgba(13,24,40,.75);border:1px solid rgba(130,163,205,.16);
  border-radius:14px;overflow:hidden;
}
[data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid var(--line);border-radius:12px;overflow:hidden;}
[data-testid="stChatMessage"] {
  background:linear-gradient(145deg,rgba(17,31,51,.92),rgba(11,21,36,.92));
  border:1px solid rgba(130,163,205,.15);border-radius:15px;padding:13px 16px;margin-bottom:10px;
}
[data-testid="stChatInput"] {border-color:rgba(91,156,255,.36);}
.stProgress>div>div>div>div {background:linear-gradient(90deg,#2868e8,#38c8d8);}
[data-testid="stAlert"] {border-radius:12px;}
hr {border-color:rgba(148,163,184,.13);}
footer {visibility:hidden;}
@media(max-width:900px) {
 [data-testid="stAppViewContainer"] > .main .block-container {padding:1.3rem 1rem 3rem;}
 .ds-hero {padding:23px 20px;}
 .ds-hero-top {align-items:flex-start;flex-direction:column;}
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.markdown("""
<div class="ds-brand">
    <div class="ds-brand-icon">◈</div>
    <div>
        <div class="ds-brand-name">DeepSight AI</div>
        <div class="ds-brand-sub">Image intelligence platform</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    '<div class="ds-status"><span class="ds-status-dot"></span> '
    'Investigation system ready</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Image Investigation",
        "Investigation History",
        "Analytics Dashboard",
        "AI Assistant"
    ],
    captions=[
        "Analyze images and inspect explanations",
        "Browse saved investigation records",
        "Explore prediction activity",
        "Chat with your local AI assistant"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("CORE CAPABILITIES")
st.sidebar.markdown(
    "- ResNet50 image classification\n"
    "- Grad-CAM visual explanations\n"
    "- Batch image investigation\n"
    "- PDF and CSV reports\n"
    "- SQLite investigation history\n"
    "- Local Qwen AI assistant"
)

st.sidebar.markdown("---")
st.sidebar.caption("LOCAL AI · OLLAMA / QWEN 2.5 1.5B")


# ==========================================
# 8. PREMIUM PRODUCT HEADER
# ==========================================

st.markdown("""
<div class="ds-hero">
  <div class="ds-hero-top">
    <div class="ds-hero-copy">
      <div class="ds-hero-tag"><span></span> AI-POWERED IMAGE FORENSICS</div>
      <div class="main-title">DeepSight AI</div>
      <div class="ds-hero-desc">
        Investigate image authenticity with deep learning, visual explainability,
        and structured forensic reporting.
      </div>
    </div>
    <div class="ds-status"><span class="ds-status-dot"></span> LOCAL SYSTEM READY</div>
  </div>
  <div class="ds-hero-foot">
    <span><b>01</b> ResNet50 analysis</span>
    <span><b>02</b> Grad-CAM explainability</span>
    <span><b>03</b> Investigation reports</span>
    <span><b>04</b> Private local AI</span>
  </div>
</div>
""", unsafe_allow_html=True)


# 9. IMAGE INVESTIGATION PAGE
# ==========================================

if page == "Image Investigation":

    st.markdown('<div class="ds-kicker">WORKSPACE / 01</div>', unsafe_allow_html=True)
    st.subheader("Image Investigation")
    st.caption("Upload visual evidence, run the classifier, and review model explanations.")

    uploaded_files = st.file_uploader(
        "Add image evidence  ·  JPG, JPEG, PNG or WEBP",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="image_uploader"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} image(s) uploaded successfully."
        )

        preview_columns = st.columns(3)

        for index, uploaded_file in enumerate(uploaded_files):

            with preview_columns[index % 3]:

                preview_image = Image.open(
                    uploaded_file
                ).convert("RGB")

                st.image(
                    preview_image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

    else:

        st.info(
            "Upload images to begin your investigation."
        )

    st.divider()

    analyze = st.button(
        "RUN IMAGE INVESTIGATION  →",
        use_container_width=True,
        type="primary",
        disabled=not bool(uploaded_files)
    )

    if analyze:

        try:

            model = load_model()

            results = []
            result_images = []

            progress = st.progress(0)
            status = st.empty()

            for index, uploaded_file in enumerate(uploaded_files):

                status.write(
                    f"Analyzing {uploaded_file.name}..."
                )

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                prediction, image_array = predict_image(
                    image,
                    model
                )

                real_probability = prediction * 100
                fake_probability = (1 - prediction) * 100

                label = (
                    "REAL"
                    if prediction >= 0.5
                    else "FAKE"
                )

                confidence = (
                    real_probability
                    if label == "REAL"
                    else fake_probability
                )

                heatmap = generate_gradcam(
                    model,
                    image_array
                )

                original, overlay = create_overlay(
                    image,
                    heatmap
                )

                save_investigation(
                    filename=uploaded_file.name,
                    prediction=label,
                    confidence=confidence
                )

                results.append({
                    "Image": uploaded_file.name,
                    "Prediction": label,
                    "Confidence (%)": round(confidence, 2),
                    "REAL Probability (%)": round(
                        real_probability, 2
                    ),
                    "FAKE Probability (%)": round(
                        fake_probability, 2
                    )
                })

                result_images.append({
                    "name": uploaded_file.name,
                    "original": original,
                    "heatmap": heatmap,
                    "overlay": overlay
                })

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            status.success(
                "All images analyzed successfully!"
            )

            st.success(
                "Investigation records saved successfully."
            )

            # SUMMARY

            st.divider()
            st.subheader("Investigation Summary")

            real_count = sum(
                item["Prediction"] == "REAL"
                for item in results
            )

            fake_count = sum(
                item["Prediction"] == "FAKE"
                for item in results
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Images", len(results))
            col2.metric("REAL Images", real_count)
            col3.metric("FAKE Images", fake_count)

            # PREDICTION RESULTS

            st.divider()
            st.subheader("Prediction Results")

            for item in results:

                with st.expander(
                    f"{item['Image']} — {item['Prediction']}"
                ):

                    st.write(
                        f"**Prediction:** {item['Prediction']}"
                    )

                    st.write(
                        f"**Confidence:** {item['Confidence (%)']}%"
                    )

                    st.write(
                        f"**REAL Probability:** "
                        f"{item['REAL Probability (%)']}%"
                    )

                    st.progress(
                        item["REAL Probability (%)"] / 100
                    )

                    st.write(
                        f"**FAKE Probability:** "
                        f"{item['FAKE Probability (%)']}%"
                    )

                    st.progress(
                        item["FAKE Probability (%)"] / 100
                    )

            # GRAD-CAM

            st.divider()
            st.subheader("Grad-CAM Explainability")

            st.write(
                "Visual explanations showing image regions "
                "that influence the model's prediction."
            )

            for item in result_images:

                with st.expander(
                    f"Visual Analysis: {item['name']}"
                ):

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.image(
                            item["original"],
                            caption="Original Image",
                            use_container_width=True
                        )

                    with col2:

                        heatmap_rgb = cv2.cvtColor(
                            item["heatmap"],
                            cv2.COLOR_BGR2RGB
                        )

                        st.image(
                            heatmap_rgb,
                            caption="Grad-CAM Heatmap",
                            use_container_width=True
                        )

                    with col3:

                        st.image(
                            item["overlay"],
                            caption="Highlighted Regions",
                            use_container_width=True
                        )

            st.info(
                "Grad-CAM highlights regions associated with "
                "the model's prediction. It does not prove manipulation."
            )

            # PDF REPORTS

            st.divider()
            st.subheader("📄 PDF Investigation Reports")

            st.write(
                "Generate a detailed PDF report for each analyzed image."
            )

            for index, (result, visual) in enumerate(
                zip(results, result_images)
            ):

                with st.expander(
                    f"📄 Report: {result['Image']}"
                ):

                    pdf_buffer = generate_pdf_report(
                        filename=result["Image"],
                        prediction=result["Prediction"],
                        confidence=result["Confidence (%)"],
                        real_probability=result["REAL Probability (%)"],
                        fake_probability=result["FAKE Probability (%)"],
                        original=visual["original"],
                        heatmap=visual["heatmap"],
                        overlay=visual["overlay"]
                    )

                    st.download_button(
                        label="📥 Download PDF Report",
                        data=pdf_buffer.getvalue(),
                        file_name=(
                            f"DeepSight_Report_"
                            f"{Path(result['Image']).stem}.pdf"
                        ),
                        mime="application/pdf",
                        use_container_width=True,
                        key=f"pdf_download_{index}"
                    )

            # CSV EXPORT

            st.divider()
            st.subheader("Export Investigation Results")

            dataframe = pd.DataFrame(results)

            csv_data = dataframe.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Results CSV",
                data=csv_data,
                file_name="deepsight_investigation_results.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )


# ==========================================
# 10. INVESTIGATION HISTORY PAGE
# ==========================================

elif page == "Investigation History":

    st.markdown('<div class="ds-kicker">WORKSPACE / 02</div>', unsafe_allow_html=True)
    st.subheader("Investigation History")

    st.write(
        "Review previously analyzed images and their predictions."
    )

    history = get_investigations()

    if history:

        dataframe = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Image Name",
                "Prediction",
                "Confidence (%)",
                "Date & Time"
            ]
        )

        total = len(dataframe)

        real_count = (
            dataframe["Prediction"] == "REAL"
        ).sum()

        fake_count = (
            dataframe["Prediction"] == "FAKE"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Investigations", total)
        col2.metric("REAL Results", int(real_count))
        col3.metric("FAKE Results", int(fake_count))

        st.divider()
        st.subheader("Previous Investigations")

        st.dataframe(
            dataframe,
            use_container_width=True,
            hide_index=True
        )

        history_csv = dataframe.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Investigation History",
            data=history_csv,
            file_name="deepsight_investigation_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.info(
            "No investigation records found. "
            "Analyze an image to create your first record."
        )


# ==========================================
# 11. ANALYTICS DASHBOARD
# ==========================================

elif page == "Analytics Dashboard":

    st.markdown('<div class="ds-kicker">WORKSPACE / 03</div>', unsafe_allow_html=True)
    st.subheader("Analytics Overview")

    st.write(
        "Analyze investigation records, prediction distribution, "
        "confidence levels, and investigation trends."
    )

    history = get_investigations()

    if history:

        dataframe = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Image Name",
                "Prediction",
                "Confidence (%)",
                "Date & Time"
            ]
        )

        dataframe["Date & Time"] = pd.to_datetime(
            dataframe["Date & Time"],
            errors="coerce"
        )

        total = len(dataframe)

        real_count = (
            dataframe["Prediction"] == "REAL"
        ).sum()

        fake_count = (
            dataframe["Prediction"] == "FAKE"
        ).sum()

        average_confidence = dataframe[
            "Confidence (%)"
        ].mean()

        real_percentage = (
            real_count / total
        ) * 100

        fake_percentage = (
            fake_count / total
        ) * 100

        st.divider()
        st.subheader("Overall Statistics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Investigations", total)
        col2.metric("REAL Images", int(real_count))
        col3.metric("FAKE Images", int(fake_count))
        col4.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
        )

        # DISTRIBUTION

        st.divider()
        st.subheader("Prediction Distribution")

        col1, col2 = st.columns(2)

        with col1:

            distribution = pd.DataFrame({
                "Prediction": ["REAL", "FAKE"],
                "Count": [
                    int(real_count),
                    int(fake_count)
                ]
            })

            st.bar_chart(
                distribution.set_index("Prediction")
            )

        with col2:

            st.write("**Prediction Percentages**")

            st.metric(
                "REAL",
                f"{real_percentage:.2f}%"
            )

            st.progress(real_percentage / 100)

            st.metric(
                "FAKE",
                f"{fake_percentage:.2f}%"
            )

            st.progress(fake_percentage / 100)

        # CONFIDENCE ANALYSIS

        st.divider()
        st.subheader("Confidence Analysis")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Highest Confidence",
                f"{dataframe['Confidence (%)'].max():.2f}%"
            )

            st.metric(
                "Lowest Confidence",
                f"{dataframe['Confidence (%)'].min():.2f}%"
            )

        with col2:

            real_confidence = dataframe.loc[
                dataframe["Prediction"] == "REAL",
                "Confidence (%)"
            ].mean()

            fake_confidence = dataframe.loc[
                dataframe["Prediction"] == "FAKE",
                "Confidence (%)"
            ].mean()

            st.metric(
                "Average REAL Confidence",
                (
                    f"{real_confidence:.2f}%"
                    if pd.notna(real_confidence)
                    else "N/A"
                )
            )

            st.metric(
                "Average FAKE Confidence",
                (
                    f"{fake_confidence:.2f}%"
                    if pd.notna(fake_confidence)
                    else "N/A"
                )
            )

        # CONFIDENCE DISTRIBUTION

        st.divider()
        st.subheader("Confidence Distribution")

        confidence_bins = pd.cut(
            dataframe["Confidence (%)"],
            bins=[0, 60, 70, 80, 90, 100.01],
            labels=[
                "50–60%",
                "60–70%",
                "70–80%",
                "80–90%",
                "90–100%"
            ],
            include_lowest=True
        )

        confidence_counts = (
            confidence_bins
            .value_counts(sort=False)
            .reindex([
                "50–60%",
                "60–70%",
                "70–80%",
                "80–90%",
                "90–100%"
            ], fill_value=0)
        )

        confidence_chart = pd.DataFrame({
            "Confidence Range": confidence_counts.index.astype(str),
            "Investigations": confidence_counts.values
        })

        st.bar_chart(
            confidence_chart.set_index("Confidence Range")
        )

        # INVESTIGATION TRENDS

        st.divider()
        st.subheader("Investigation Trends")

        valid_dates = dataframe.dropna(
            subset=["Date & Time"]
        ).copy()

        if not valid_dates.empty:

            valid_dates["Date"] = (
                valid_dates["Date & Time"].dt.date
            )

            daily_trend = (
                valid_dates
                .groupby("Date")
                .size()
                .reset_index(name="Investigations")
            )

            daily_trend["Date"] = (
                daily_trend["Date"].astype(str)
            )

            st.line_chart(
                daily_trend.set_index("Date")
            )

            st.caption(
                "Daily number of image investigations."
            )

        else:

            st.info(
                "No valid investigation dates available."
            )

        # LATEST INVESTIGATIONS

        st.divider()
        st.subheader("Latest Investigations")

        latest = dataframe.head(10).copy()

        st.dataframe(
            latest,
            use_container_width=True,
            hide_index=True
        )

        # EXPORT

        st.divider()
        st.subheader("Export Analytics Data")

        analytics_csv = dataframe.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Analytics Data",
            data=analytics_csv,
            file_name="deepsight_analytics.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.info(
            "No investigation data available yet. "
            "Analyze some images to populate your analytics dashboard."
        )


# ==========================================
# 12. AI ASSISTANT
# ==========================================

elif page == "AI Assistant":

    st.markdown('<div class="ds-kicker">WORKSPACE / 04</div>', unsafe_allow_html=True)
    st.subheader("AI Research Assistant")

    st.write(
        "Ask questions about deepfake detection, "
        "your investigation records, ResNet50, and Grad-CAM."
    )

    # SESSION STATE

    if "chat_messages" not in st.session_state:

        st.session_state.chat_messages = []

    # LOAD INVESTIGATION CONTEXT

    history = get_investigations()

    if history:

        history_df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Image Name",
                "Prediction",
                "Confidence (%)",
                "Date & Time"
            ]
        )

        real_count = (
            history_df["Prediction"] == "REAL"
        ).sum()

        fake_count = (
            history_df["Prediction"] == "FAKE"
        ).sum()

        investigation_context = f"""
        Total investigations: {len(history_df)}

        REAL predictions: {real_count}

        FAKE predictions: {fake_count}

        Latest investigations:
        {history_df.head(10).to_string(index=False)}
        """

    else:

        investigation_context = (
            "There are currently no investigation records."
        )

    # CHAT CONTROLS

    col1, col2 = st.columns([4, 1])

    with col1:

        st.info(
            "Running locally with Ollama and Qwen 2.5 1.5B."
        )

    with col2:

        if st.button("🗑️ Clear Chat"):

            st.session_state.chat_messages = []

            st.rerun()

    st.divider()

    # DISPLAY CHAT HISTORY

    for message in st.session_state.chat_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # USER INPUT

    user_question = st.chat_input(
        "Ask DeepSight AI something..."
    )

    if user_question:

        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):

            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Qwen is thinking..."):

                try:

                    conversation_history = (
                        st.session_state.chat_messages[:-1]
                    )

                    answer = generate_response(
                        question=user_question,
                        investigation_context=investigation_context,
                        chat_history=conversation_history
                    )

                    st.markdown(answer)

                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    error_message = (
                        f"Could not connect to Ollama: {error}"
                    )

                    st.error(error_message)

                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": error_message
                    })


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "DeepSight AI | Deepfake Image Investigation Platform | ResNet50 + Ollama"
)
