"""Cotton Leaf Disease Detection & Pesticide Recommendation (Streamlit web app).

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src import config, database, ui
from src.gradcam import GradCAMError, generate_gradcam
from src.inference import ModelNotFoundError, health_disease_scores, load_artifacts, predict
from src.preprocessing import InvalidImageError, preprocess_image
from src.recommendation import RecommendationError, get_recommendation

st.set_page_config(page_title="Cotton Leaf Disease Detection & Pesticide Recommendation",
                   page_icon="🌿", layout="wide")
st.markdown(ui.global_css(), unsafe_allow_html=True)

APP_TITLE = "Cotton Leaf Disease Detection"
APP_SUBTITLE = "Explainable AI-Based Disease Detection and Pesticide Recommendation"


@st.cache_resource(show_spinner="Loading the trained CNN model...")
def get_artifacts():
    return load_artifacts()


def header(chips=()):
    st.markdown(ui.hero_html(APP_TITLE, APP_SUBTITLE, chips), unsafe_allow_html=True)


# ------------------------------------------------------------ authentication ---
def auth_page():
    header(["Cotton leaf diagnosis", "Treatment guidance"])
    st.write("")
    _, auth_column, _ = st.columns([1, 1.25, 1])

    with auth_column:
        with st.container(border=True):
            st.subheader("Welcome")
            st.caption("Sign in or create an account to analyse a leaf image.")
            login_tab, register_tab = st.tabs(["🔐 Login", "📝 Register"])

            with login_tab:
                with st.form("login_form"):
                    username = st.text_input("Username / Email")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Login", type="primary")
                if submitted:
                    try:
                        user = database.authenticate_user(username, password)
                    except database.DatabaseError as exc:
                        st.error(str(exc))
                    else:
                        if user:
                            st.session_state["user"] = user
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")

            with register_tab:
                with st.form("register_form"):
                    name = st.text_input("Full name")
                    new_username = st.text_input("Choose a username / email")
                    new_password = st.text_input("Password (minimum 8 characters)", type="password")
                    confirm = st.text_input("Confirm password", type="password")
                    submitted = st.form_submit_button("Create account", type="primary")
                if submitted:
                    if new_password != confirm:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            ok, msg = database.register_user(name, new_username, new_password)
                        except database.DatabaseError as exc:
                            st.error(str(exc))
                        else:
                            (st.success if ok else st.error)(msg)


# ------------------------------------------------------------- main workflow ---
def sidebar(user):
    with st.sidebar:
        st.markdown(f"### 👤 {user['name']}")
        st.caption(f"Signed in as {user['username']}")
        if st.button("🚪 Logout"):
            st.session_state.clear()
            st.rerun()
        st.divider()
        st.markdown("#### 🕘 Recent predictions")
        try:
            history = database.get_user_predictions(user["id"], limit=8)
        except database.DatabaseError as exc:
            st.warning(str(exc))
            history = []
        if history:
            df = pd.DataFrame(history)
            df["confidence"] = (df["confidence"] * 100).round(2).astype(str) + "%"
            df = df.rename(columns={"filename": "Image", "disease": "Disease", "confidence": "Confidence"})
            st.dataframe(df[["Image", "Disease", "Confidence"]], hide_index=True)
        else:
            st.caption("No predictions yet.")


def show_recommendation(rec, confidence, probabilities):
    st.markdown(ui.section_title("💊 Treatment & Pesticide Recommendation"), unsafe_allow_html=True)
    if rec["is_healthy"]:
        if confidence <= config.CONFIDENCE_WARNING_THRESHOLD:
            healthy_score, disease_score = health_disease_scores(probabilities)
            st.warning(f"The model is uncertain: Healthy class score {healthy_score:.1%}; combined disease-class score {disease_score:.1%}. These are model scores, not measured plant-health percentages. If you see spots or damage, seek local agricultural advice before spraying.")
            alternatives = {name: score for name, score in probabilities.items()
                           if name != config.DISPLAY_NAMES["healthy"]}
            likely_disease, likely_score = max(alternatives.items(), key=lambda item: item[1])
            rec = get_recommendation(likely_disease)
            st.info(f"Conditional guidance for {rec['disease']} ({likely_score:.1%} model score). Confirm with an agricultural expert before treating.")
        else:
            st.success("✅ The leaf appears healthy.")

    if not rec["found"]:
        st.warning("No verified recommendation is available for this disease.")
    st.markdown(f"#### Guidance for {ui.e(rec['disease'])}")
    st.markdown(ui.info_card_html("Treatment recommendation", rec["treatment"], "treatment"),
                unsafe_allow_html=True)
    if not rec["is_healthy"]:
        st.caption("The CNN predicts a disease class; it does not measure what percentage of the leaf or field is affected. Guidance below is not based on a 40% severity estimate.")
    st.markdown(ui.info_card_html("Medicine / pesticide name", rec["pesticide_information"], "pesticide"),
                unsafe_allow_html=True)
    if rec["precautions"]:
        st.markdown(ui.info_card_html("Advice", rec["precautions"], "precaution"), unsafe_allow_html=True)
    with st.expander("Sources and references"):
        st.write(rec["source"])


def main_page(user):
    sidebar(user)
    header(["Upload", "CNN Prediction", "Grad-CAM", "Recommendation"])

    try:
        model, class_names = get_artifacts()
    except ModelNotFoundError as exc:
        st.error(f"The trained model is not available. {exc}")
        st.code("python prepare_dataset.py\npython train_model.py", language="bash")
        return

    st.markdown(ui.section_title("📤 Upload a cotton leaf image"), unsafe_allow_html=True)
    uploaded = st.file_uploader("Supported formats: JPG, JPEG, PNG", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a clear, close-up photo of a single cotton leaf to begin.")
        return

    try:
        original, arr = preprocess_image(uploaded)
    except InvalidImageError as exc:
        st.error(str(exc))
        return

    try:
        with st.spinner("Analysing the leaf..."):
            result = predict(model, class_names, arr)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    upload_key = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("last_saved") != upload_key:
        try:
            database.save_prediction(user["id"], uploaded.name, result["display_name"], result["confidence"])
            st.session_state["last_saved"] = upload_key
        except database.DatabaseError as exc:
            st.warning(str(exc))

    st.markdown(ui.steps_html(["Image preprocessed (224×224 RGB)", "CNN prediction", "Grad-CAM", "Recommendation"]),
                unsafe_allow_html=True)

    st.markdown(ui.section_title("🔍 Prediction"), unsafe_allow_html=True)
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.image(ui.upscale(original), caption="Uploaded leaf")
    with right:
        st.markdown(ui.result_card_html(result["label"], result["display_name"], result["confidence"]),
                    unsafe_allow_html=True)
        if result["confidence"] <= config.CONFIDENCE_WARNING_THRESHOLD:
            st.warning("Low model confidence. Try a clear, well-lit close-up of one leaf. Confirm uncertain results with an agricultural expert.")
        st.markdown("<br><b>Model confidence by class</b>", unsafe_allow_html=True)
        st.markdown(ui.probability_bars_html(result["probabilities"]), unsafe_allow_html=True)
        healthy_score, disease_score = health_disease_scores(result["probabilities"])
        score_columns = st.columns(2)
        score_columns[0].metric("Healthy class score", f"{healthy_score:.1%}")
        score_columns[1].metric("Combined disease-class score", f"{disease_score:.1%}")
        st.caption("These are model estimates, not measured plant-health percentages or disease severity. The combined disease score adds the three disease classes.")

    st.markdown(ui.section_title("🧠 Explainable AI (Grad-CAM)"), unsafe_allow_html=True)
    try:
        cam = generate_gradcam(model, arr, original, class_index=result["index"])
        for col, img, title, color in zip(
                st.columns(3),
                [original, cam["heatmap_image"], cam["overlay_image"]],
                ["Original Image", "Grad-CAM Heatmap", "Grad-CAM Overlay"],
                ["#455a64", "#e65100", "#2e7d32"]):
            with col:
                st.markdown(ui.cam_title_html(title, color), unsafe_allow_html=True)
                st.image(ui.upscale(img))
        st.info("Grad-CAM highlights the regions of the leaf that contributed most to the CNN prediction. "
                "Red/yellow areas had the strongest influence.")
    except GradCAMError as exc:
        st.warning(f"The Grad-CAM explanation could not be generated. {exc}")

    try:
        show_recommendation(get_recommendation(result["label"]), result["confidence"],
                    result["probabilities"])
    except RecommendationError as exc:
        st.error(f"Recommendation data unavailable: {exc}")

    st.markdown(ui.disclaimer_html(), unsafe_allow_html=True)


def main():
    try:
        database.init_db()
    except database.DatabaseError as exc:
        st.error(str(exc))
        st.stop()

    user = st.session_state.get("user")
    if user is None:
        auth_page()
    else:
        main_page(user)


main()
