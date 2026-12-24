
# ============================================================
# MOBILE PHONE REVIEW SENTIMENT ANALYSIS
# ML | DL | DistilBERT | Explainable AI | Streamlit
# ============================================================

import html
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Mobile Review Sentiment Analyzer",
    page_icon="📱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "distilbert_sentiment_model"

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

SENTIMENTS = ["Negative", "Neutral", "Positive"]

ICONS = {
    "Negative": "🌧️",
    "Neutral": "☁️",
    "Positive": "🌸"
}

TOTAL_REVIEWS = 1440

DATASET_COUNTS = {
    "Negative": 512,
    "Neutral": 199,
    "Positive": 729
}

# ============================================================
# 2. VERIFIED MODEL RESULTS
# ============================================================

# Validation results from the notebooks.
# Precision and Recall are omitted where verified values
# are not available in the current project records.

MODEL_RESULTS = [
    {
        "Category": "Machine Learning",
        "Model": "Tuned ML (Linear SVM)",
        "Accuracy": 79.63,
        "Macro Precision": 70.53,
        "Macro Recall": 67.93,
        "Macro F1": 68.54,
        "Evaluation": "Validation (216 reviews)"
    },
    {
        "Category": "Deep Learning",
        "Model": "Improved BiLSTM",
        "Accuracy": 76.85,
        "Macro Precision": 68.58,
        "Macro Recall": 62.08,
        "Macro F1": 61.62,
        "Evaluation": "Validation (216 reviews)"
    },
    {
        "Category": "Deep Learning",
        "Model": "Weighted GRU",
        "Accuracy": 75.00,
        "Macro Precision": 57.31,
        "Macro Recall": 60.20,
        "Macro F1": 58.03,
        "Evaluation": "Validation (216 reviews)"
    },
    {
        "Category": "Deep Learning",
        "Model": "Weighted LSTM",
        "Accuracy": 69.91,
        "Macro Precision": 59.73,
        "Macro Recall": 59.56,
        "Macro F1": 57.66,
        "Evaluation": "Validation (216 reviews)"
    },
    {
        "Category": "Deep Learning",
        "Model": "Original LSTM",
        "Accuracy": 77.78,
        "Macro Precision": 51.57,
        "Macro Recall": 60.53,
        "Macro F1": 55.46,
        "Evaluation": "Validation (216 reviews)"
    },
    {
        "Category": "Deep Learning",
        "Model": "Original GRU",
        "Accuracy": 75.00,
        "Macro Precision": 49.58,
        "Macro Recall": 57.77,
        "Macro F1": 53.35,
        "Evaluation": "Validation (216 reviews)"
    },
    {
        "Category": "Transformer",
        "Model": "DistilBERT",
        "Accuracy": 79.63,
        "Macro Precision": None,
        "Macro Recall": None,
        "Macro F1": 67.65,
        "Evaluation": "Validation (216 reviews; recorded in app)"
    }
]

# ============================================================
# 3. SESSION STATE
# ============================================================

defaults = {
    "prediction_history": [],
    "review_input": "",
    "active_theme": "Default",
    "latest_prediction": None,
    "batch_results": None,
    "explanation_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ============================================================
# 4. SENTIMENT THEMES
# ============================================================

THEMES = {
    "Default": {
        "background": "linear-gradient(135deg,#FFF9F0,#F8E6EE,#EAE7F8)",
        "accent": "#A64F70"
    },
    "Positive": {
        "background": "linear-gradient(135deg,#FFF1E5,#F9DDE7,#FCECCF)",
        "accent": "#B85B70"
    },
    "Neutral": {
        "background": "linear-gradient(135deg,#F4F0FA,#E8E5F5,#FFF7ED)",
        "accent": "#7669A9"
    },
    "Negative": {
        "background": "linear-gradient(135deg,#E5EAF2,#E9E1EC,#DCE5EF)",
        "accent": "#64718F"
    }
}


def apply_theme(name):

    theme = THEMES.get(name, THEMES["Default"])

    st.markdown(
        f"""
        <style>

        /* Main page and background */
        .stApp {{
            background: {theme["background"]};
            color: #51444D;
        }}

        [data-testid="stAppViewContainer"] {{
            background: transparent;
        }}

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: linear-gradient(
                180deg, #F5E3E9, #EEE9F8, #FFF2E8
            );
            border-right: 1px solid #D8C2D0;
        }}

        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] small {{
            color: #493442 !important;
            font-weight: 600 !important;
        }}

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: #713D5B !important;
            font-weight: 700 !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label,
        [data-testid="stSidebar"] [role="radiogroup"] label * {{
            color: #493442 !important;
        }}

        [data-testid="stSidebar"] [data-baseweb="select"] * {{
            color: #493442 !important;
        }}

        [data-testid="stSidebar"] hr {{
            border-color: #D8C2D0 !important;
        }}

        /* Headings */
        h1 {{
            color: {theme["accent"]} !important;
            font-family: Georgia, serif;
        }}

        h2, h3 {{
            color: #77566F !important;
            font-family: Georgia, serif;
        }}

        /* Readable text on pastel backgrounds */
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp .stTextArea label,
        .stApp .stTextInput label,
        .stApp .stSelectbox label,
        .stApp .stSlider label,
        .stApp .stMultiSelect label,
        .stApp .stFileUploader label,
        .stApp [data-testid="stCaptionContainer"] {{
            color: #51404B !important;
        }}

        /* Text area: light typing on dark field */
        .stTextArea textarea {{
            color: #FFF8FC !important;
            background-color: #292832 !important;
            border: 1px solid #B98CA5 !important;
            caret-color: #FFFFFF !important;
        }}

        .stTextArea textarea::placeholder {{
            color: #E8DDE5 !important;
            -webkit-text-fill-color: #E8DDE5 !important;
            opacity: 1 !important;
        }}

        /* Brighter, more readable text in all input controls */
        .stTextInput input,
        .stTextArea textarea,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            background-color: #292832 !important;
            caret-color: #FFFFFF !important;
            border: 1px solid #B98CA5 !important;
        }}

        .stTextInput input::placeholder,
        .stTextArea textarea::placeholder,
        [data-baseweb="input"] input::placeholder,
        [data-baseweb="textarea"] textarea::placeholder {{
            color: #E8DDE5 !important;
            -webkit-text-fill-color: #E8DDE5 !important;
            opacity: 1 !important;
        }}

        /* Select boxes and dropdown choices */
        [data-baseweb="select"] > div {{
            background-color: #292832 !important;
            border-color: #B98CA5 !important;
        }}

        [data-baseweb="select"] input,
        [data-baseweb="select"] div,
        [data-baseweb="select"] span {{
            color: #FFFFFF !important;
        }}

        [role="listbox"],
        [role="option"] {{
            background-color: #292832 !important;
            color: #FFFFFF !important;
        }}

        [role="option"]:hover {{
            background-color: #51404B !important;
            color: #FFFFFF !important;
        }}

        /* Bulk CSV uploader: brighter instructions and file names */
        [data-testid="stFileUploader"],
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] p {{
            color: #493442 !important;
        }}

        [data-testid="stFileUploader"] button {{
            color: #FFFFFF !important;
            background-color: #8F5574 !important;
            border: 1px solid #8F5574 !important;
        }}

        /* Data preview and result tables */
        [data-testid="stDataFrame"] *,
        [data-testid="stTable"] * {{
            color: #493442 !important;
        }}

        /* Info, warning, success and error message readability */
        [data-testid="stAlert"] {{
            border-radius: 12px;
        }}

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div {{
            color: #493442 !important;
        }}

        [data-testid="stAlert"] a {{
            color: #713D5B !important;
            text-decoration: underline;
        }}

        /* Metrics */
        [data-testid="stMetric"] {{
            background: rgba(255,255,255,0.82);
            padding: 17px;
            border-radius: 15px;
            border: 1px solid #EBD8E1;
            box-shadow: 0 5px 18px rgba(145,102,126,0.08);
        }}

        [data-testid="stMetricValue"] {{
            color: {theme["accent"]} !important;
        }}

        [data-testid="stMetricLabel"],
        [data-testid="stMetricDelta"] {{
            color: #51404B !important;
        }}

        /* Dataframes and tables */
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {{
            color: #493442 !important;
        }}

        /* Buttons */
        div.stButton > button,
        div.stDownloadButton > button {{
            background: linear-gradient(120deg,#D982A2,#AA82C5);
            color: #FFFFFF !important;
            border: none;
            border-radius: 12px;
            min-height: 43px;
            font-weight: 600;
        }}

        div.stButton > button:hover,
        div.stDownloadButton > button:hover {{
            background: linear-gradient(120deg,#C96F93,#9670B4);
            color: #FFFFFF !important;
        }}

        /* Subtitle */
        .subtitle {{
            text-align: center;
            color: #76576A !important;
            font-size: 17px;
        }}

        /* Explainable AI token chips */
        .word-chip {{
            display: inline-block;
            padding: 5px 7px;
            margin: 3px;
            border-radius: 7px;
            font-size: 15px;
            color: #342B35 !important;
        }}

        footer {{
            visibility: hidden;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

apply_theme(st.session_state.active_theme)

# ============================================================
# 5. LOAD DISTILBERT
# ============================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR)
    )

    device = torch.device("cpu")

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# 6. PREDICTION FUNCTIONS
# ============================================================

def predict_batch(
    texts,
    tokenizer,
    model,
    device,
    batch_size=16
):

    results = []

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model(**inputs)

            probabilities = F.softmax(
                outputs.logits,
                dim=1
            )

        results.extend(probabilities.cpu().tolist())

    return results


def predict_sentiment(
    text,
    tokenizer,
    model,
    device
):

    probabilities = predict_batch(
        [text],
        tokenizer,
        model,
        device
    )[0]

    predicted_class = max(
        range(len(probabilities)),
        key=probabilities.__getitem__
    )

    confidence = probabilities[predicted_class] * 100

    return predicted_class, confidence, probabilities


# ============================================================
# 7. EXPLAINABLE AI - INTEGRATED GRADIENTS
# ============================================================

def explain_review(
    text,
    tokenizer,
    model,
    device,
    steps=24
):

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    input_ids = encoded["input_ids"].to(device)

    attention_mask = encoded["attention_mask"].to(device)

    embedding_layer = model.get_input_embeddings()

    input_embeddings = embedding_layer(
        input_ids
    ).detach()

    baseline_ids = torch.full_like(
        input_ids,
        tokenizer.pad_token_id
    )

    baseline_embeddings = embedding_layer(
        baseline_ids
    ).detach()

    with torch.no_grad():

        predicted_class = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).logits.argmax(dim=1).item()

    total_gradients = torch.zeros_like(input_embeddings)

    for alpha in torch.linspace(0, 1, steps):

        interpolated = (
            baseline_embeddings
            + alpha * (
                input_embeddings - baseline_embeddings
            )
        ).detach()

        interpolated.requires_grad_(True)

        model.zero_grad(set_to_none=True)

        output = model(
            inputs_embeds=interpolated,
            attention_mask=attention_mask
        )

        target_score = output.logits[0, predicted_class]

        gradients = torch.autograd.grad(
            target_score,
            interpolated
        )[0]

        total_gradients += gradients.detach()

    average_gradients = total_gradients / steps

    attributions = (
        (input_embeddings - baseline_embeddings)
        * average_gradients
    ).sum(dim=-1)[0]

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids[0]
    )

    scores = attributions.detach().cpu().tolist()

    token_scores = []

    for token, score, mask in zip(
        tokens,
        scores,
        attention_mask[0].tolist()
    ):

        if not mask:
            continue

        if token in tokenizer.all_special_tokens:
            continue

        token = token.replace("##", "")

        if token.strip():
            token_scores.append((token, float(score)))

    return predicted_class, token_scores


def render_word_attributions(token_scores):

    max_score = max(
        [abs(score) for _, score in token_scores],
        default=1
    )

    if max_score == 0:
        max_score = 1

    output = []

    for token, score in token_scores:

        strength = min(abs(score) / max_score, 1)

        if score >= 0:
            color = f"rgba(217,130,162,{0.15 + 0.55 * strength})"
            direction = "toward predicted class"
        else:
            color = f"rgba(129,146,179,{0.12 + 0.48 * strength})"
            direction = "away from predicted class"

        safe_token = html.escape(token)

        output.append(
            f'<span class="word-chip" '
            f'title="{direction}: {score:.4f}" '
            f'style="background:{color}">'
            f'{safe_token}</span>'
        )

    return " ".join(output)


# ============================================================
# 8. SIDEBAR
# ============================================================

st.sidebar.title("📱 CineSentiment")

st.sidebar.caption("A little nostalgia, a little AI.")

st.sidebar.divider()

page = st.sidebar.radio(
    "Explore",
    [
        "🏠 Overview",
        "🔍 Analyze Review",
        "📂 Bulk CSV Analysis",
        "✨ Explainable AI",
        "📈 Sentiment Analytics",
        "📊 Model Performance",
        "📚 Prediction History",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Appearance")

theme_options = [
    "Default",
    "Positive",
    "Neutral",
    "Negative"
]

theme_choice = st.sidebar.selectbox(
    "Choose background",
    theme_options,
    index=theme_options.index(
        st.session_state.active_theme
    )
)

if theme_choice != st.session_state.active_theme:

    st.session_state.active_theme = theme_choice

    st.rerun()

st.sidebar.divider()

st.sidebar.markdown("### Model Information")

st.sidebar.write("**Model:** DistilBERT")
st.sidebar.write("**Classes:** 3")
st.sidebar.write("**Device:** CPU")

if MODEL_DIR.exists():
    st.sidebar.success("Model folder found")
else:
    st.sidebar.error("Model folder not found")

# ============================================================
# 9. OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.title("📱 Mobile Review Sentiment Analyzer")

    st.markdown(
        '<p class="subtitle">'
        'Understand customer opinions through AI, '
        'Machine Learning and Deep Learning.'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("📈 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Reviews", "1,440")
    c2.metric("Negative Reviews", "512")
    c3.metric("Neutral Reviews", "199")
    c4.metric("Positive Reviews", "729")

    left, right = st.columns(2)

    with left:

        st.subheader("📊 Sentiment Distribution")

        dataset_df = pd.DataFrame({
            "Sentiment": list(DATASET_COUNTS.keys()),
            "Reviews": list(DATASET_COUNTS.values())
        })

        st.bar_chart(
            dataset_df.set_index("Sentiment"),
            color="#D982A2"
        )

    with right:

        st.subheader("📌 Dataset Insights")

        for sentiment, count in DATASET_COUNTS.items():

            percentage = count / TOTAL_REVIEWS * 100

            st.write(
                f"**{sentiment}: {percentage:.2f}%**"
            )

            st.progress(percentage / 100)

        st.info(
            "Positive reviews form the largest class."
        )

    st.divider()

    st.subheader("🤖 Project Workflow")

    workflow = [
        "Data Collection",
        "Data Cleaning and Preprocessing",
        "Exploratory Data Analysis",
        "Machine Learning Models",
        "Deep Learning Models",
        "DistilBERT Fine-Tuning",
        "Model Evaluation",
        "Streamlit Deployment"
    ]

    for index, item in enumerate(workflow, 1):
        st.write(f"**{index}.** {item}")


# ============================================================
# 10. SINGLE REVIEW ANALYSIS
# ============================================================

elif page == "🔍 Analyze Review":

    st.title("🔍 Analyze Customer Review")

    st.markdown(
        '<p class="subtitle">'
        'Every review tells a story. Let AI understand it.'
        '</p>',
        unsafe_allow_html=True
    )

    examples = {
        "Positive": "The camera quality is excellent and the battery lasts all day.",
        "Neutral": "The phone is average. The performance is acceptable.",
        "Negative": "The battery drains quickly and the phone becomes very slow."
    }

    cols = st.columns(3)

    for index, (sentiment, example) in enumerate(examples.items()):

        with cols[index]:

            if st.button(
                f"{ICONS[sentiment]} {sentiment}",
                use_container_width=True
            ):

                st.session_state.review_input = example
                st.session_state.latest_prediction = None

                st.rerun()

    review = st.text_area(
        "Enter your mobile phone review:",
        key="review_input",
        height=150
    )

    if st.button(
        "🔍 Predict Sentiment",
        use_container_width=True
    ):

        if len(review.strip()) < 3:

            st.warning("Please enter a longer review.")

        elif not MODEL_DIR.exists():

            st.error("Trained model folder not found.")

        else:

            try:

                with st.spinner("Analyzing your review..."):

                    tokenizer, model, device = load_model()

                    predicted_class, confidence, probabilities = (
                        predict_sentiment(
                            review.strip(),
                            tokenizer,
                            model,
                            device
                        )
                    )

                sentiment = LABELS[predicted_class]

                record = {
                    "Review": review.strip(),
                    "Prediction": sentiment,
                    "Confidence (%)": round(confidence, 2),
                    "Negative (%)": round(probabilities[0] * 100, 2),
                    "Neutral (%)": round(probabilities[1] * 100, 2),
                    "Positive (%)": round(probabilities[2] * 100, 2),
                    "Time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                }

                st.session_state.prediction_history.append(record)

                st.session_state.latest_prediction = record

                st.session_state.active_theme = sentiment

                st.rerun()

            except Exception as error:

                st.error(f"Prediction failed: {error}")

    latest = st.session_state.latest_prediction

    if latest:

        st.divider()

        st.subheader("🎯 Prediction Result")

        sentiment = latest["Prediction"]

        st.markdown(
            f"## {ICONS[sentiment]} {sentiment}"
        )

        c1, c2 = st.columns(2)

        c1.metric("Predicted Sentiment", sentiment)

        c2.metric(
            "Model Confidence",
            f'{latest["Confidence (%)"]:.2f}%'
        )

        st.caption(
            "Confidence is the model's predicted probability, "
            "not a guarantee of correctness."
        )

        probability_df = pd.DataFrame({
            "Sentiment": SENTIMENTS,
            "Probability (%)": [
                latest["Negative (%)"],
                latest["Neutral (%)"],
                latest["Positive (%)"]
            ]
        })

        st.subheader("📊 Probability Distribution")

        st.bar_chart(
            probability_df.set_index("Sentiment"),
            color="#AA82C5"
        )


# ============================================================
# 11. BULK CSV ANALYSIS
# ============================================================

elif page == "📂 Bulk CSV Analysis":

    st.title("📂 Bulk Review Analysis")

    st.markdown(
        '<p class="subtitle">'
        'Analyze multiple customer reviews in one go.'
        '</p>',
        unsafe_allow_html=True
    )

    st.info(
        "Upload a CSV file containing a column of mobile phone reviews."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                st.subheader("File Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                text_column = st.selectbox(
                    "Select the review text column",
                    df.columns
                )

                if st.button(
                    "🚀 Analyze All Reviews",
                    use_container_width=True
                ):

                    texts = (
                        df[text_column]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                        .tolist()
                    )

                    valid_indices = [
                        i for i, text in enumerate(texts)
                        if len(text) >= 3
                    ]

                    if not valid_indices:

                        st.error("No valid review text found.")

                    elif not MODEL_DIR.exists():

                        st.error("Model folder not found.")

                    else:

                        try:

                            with st.spinner(
                                f"Analyzing {len(valid_indices)} reviews..."
                            ):

                                tokenizer, model, device = load_model()

                                valid_texts = [
                                    texts[i] for i in valid_indices
                                ]

                                predictions = predict_batch(
                                    valid_texts,
                                    tokenizer,
                                    model,
                                    device
                                )

                            result_df = df.copy()

                            result_df["Predicted Sentiment"] = "Not analyzed"
                            result_df["Confidence (%)"] = None
                            result_df["Negative (%)"] = None
                            result_df["Neutral (%)"] = None
                            result_df["Positive (%)"] = None

                            for index, probabilities in zip(
                                valid_indices,
                                predictions
                            ):

                                class_id = max(
                                    range(3),
                                    key=probabilities.__getitem__
                                )

                                result_df.at[
                                    index,
                                    "Predicted Sentiment"
                                ] = LABELS[class_id]

                                result_df.at[
                                    index,
                                    "Confidence (%)"
                                ] = round(
                                    probabilities[class_id] * 100,
                                    2
                                )

                                for class_index, sentiment in enumerate(
                                    SENTIMENTS
                                ):

                                    result_df.at[
                                        index,
                                        f"{sentiment} (%)"
                                    ] = round(
                                        probabilities[class_index] * 100,
                                        2
                                    )

                            st.session_state.batch_results = result_df

                            st.success(
                                f"Successfully analyzed {len(valid_indices)} reviews!"
                            )

                        except Exception as error:

                            st.error(f"Batch prediction failed: {error}")

        except Exception as error:

            st.error(f"Unable to read CSV: {error}")

    batch = st.session_state.batch_results

    if batch is not None:

        st.divider()

        st.subheader("📊 Batch Results")

        analyzed = batch[
            batch["Predicted Sentiment"] != "Not analyzed"
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Rows", len(batch))
        c2.metric("Analyzed Reviews", len(analyzed))

        average_confidence = pd.to_numeric(
            analyzed["Confidence (%)"],
            errors="coerce"
        ).mean()

        c3.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
            if pd.notna(average_confidence)
            else "—"
        )

        st.dataframe(
            batch,
            use_container_width=True,
            hide_index=True
        )

        counts = (
            analyzed["Predicted Sentiment"]
            .value_counts()
            .reindex(SENTIMENTS, fill_value=0)
        )

        st.subheader("Sentiment Distribution")

        st.bar_chart(
            counts,
            color="#D982A2"
        )

        st.download_button(
            "⬇️ Download Analyzed CSV",
            data=batch.to_csv(index=False).encode("utf-8-sig"),
            file_name="sentiment_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# 12. EXPLAINABLE AI
# ============================================================

elif page == "✨ Explainable AI":

    st.title("✨ Explainable AI")

    st.markdown(
        '<p class="subtitle">'
        'Understand which tokens influence a prediction.'
        '</p>',
        unsafe_allow_html=True
    )

    st.warning(
        "This uses Integrated Gradients token attribution. "
        "Highlights are model explanations, not word-level "
        "sentiment percentages or proof of causation."
    )

    explain_text = st.text_area(
        "Enter a review to explain:",
        height=130
    )

    steps = st.slider(
        "Attribution steps",
        min_value=8,
        max_value=48,
        value=24,
        step=4
    )

    if st.button(
        "✨ Explain This Review",
        use_container_width=True
    ):

        if len(explain_text.strip()) < 3:

            st.warning("Please enter a longer review.")

        elif not MODEL_DIR.exists():

            st.error("Model folder not found.")

        else:

            try:

                with st.spinner(
                    "Calculating word attribution..."
                ):

                    tokenizer, model, device = load_model()

                    predicted_class, token_scores = explain_review(
                        explain_text.strip(),
                        tokenizer,
                        model,
                        device,
                        steps
                    )

                st.session_state.explanation_result = {
                    "sentiment": LABELS[predicted_class],
                    "tokens": token_scores
                }

            except Exception as error:

                st.error(f"Explanation failed: {error}")

    explanation = st.session_state.explanation_result

    if explanation:

        st.divider()

        sentiment = explanation["sentiment"]

        st.subheader(
            f"{ICONS[sentiment]} Predicted: {sentiment}"
        )

        st.markdown("### Word Attribution Map")

        st.markdown(
            render_word_attributions(
                explanation["tokens"]
            ),
            unsafe_allow_html=True
        )

        st.caption(
            "Pink: attribution toward the predicted class. "
            "Blue: attribution away from the predicted class. "
            "Darker shading means a larger absolute attribution."
        )

        st.subheader("Most Influential Tokens")

        sorted_tokens = sorted(
            explanation["tokens"],
            key=lambda item: abs(item[1]),
            reverse=True
        )[:10]

        influence_df = pd.DataFrame(
            sorted_tokens,
            columns=["Token", "Attribution"]
        )

        st.dataframe(
            influence_df,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 13. INTERACTIVE SENTIMENT ANALYTICS
# ============================================================

elif page == "📈 Sentiment Analytics":

    st.title("📈 Sentiment Analytics")

    st.markdown(
        '<p class="subtitle">'
        'Explore your generated sentiment predictions.'
        '</p>',
        unsafe_allow_html=True
    )

    frames = []

    if st.session_state.prediction_history:

        frames.append(
            pd.DataFrame(st.session_state.prediction_history)
        )

    if st.session_state.batch_results is not None:

        batch = st.session_state.batch_results.copy()

        batch = batch[
            batch["Predicted Sentiment"] != "Not analyzed"
        ]

        if not batch.empty:

            batch["Prediction"] = batch[
                "Predicted Sentiment"
            ]

            frames.append(batch)

    if not frames:

        st.info(
            "Analyze reviews or upload a CSV to generate analytics."
        )

    else:

        analytics = pd.concat(
            frames,
            ignore_index=True,
            sort=False
        )

        analytics = analytics[
            analytics["Prediction"].isin(SENTIMENTS)
        ]

        selected = st.multiselect(
            "Filter sentiments",
            SENTIMENTS,
            default=SENTIMENTS
        )

        filtered = analytics[
            analytics["Prediction"].isin(selected)
        ]

        if filtered.empty:

            st.warning("No results for the selected filters.")

        else:

            total = len(filtered)

            confidence = pd.to_numeric(
                filtered["Confidence (%)"],
                errors="coerce"
            ).mean()

            most_common = (
                filtered["Prediction"].value_counts().idxmax()
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Reviews Analyzed", total)

            c2.metric(
                "Average Confidence",
                f"{confidence:.2f}%"
                if pd.notna(confidence)
                else "—"
            )

            c3.metric(
                "Most Common Sentiment",
                most_common
            )

            left, right = st.columns(2)

            with left:

                st.subheader("Sentiment Counts")

                counts = (
                    filtered["Prediction"]
                    .value_counts()
                    .reindex(selected, fill_value=0)
                )

                st.bar_chart(
                    counts,
                    color="#D982A2"
                )

            with right:

                st.subheader("Average Confidence")

                confidence_df = filtered.copy()

                confidence_df["Confidence (%)"] = pd.to_numeric(
                    confidence_df["Confidence (%)"],
                    errors="coerce"
                )

                summary = (
                    confidence_df
                    .groupby("Prediction")["Confidence (%)"]
                    .mean()
                    .reindex(selected)
                    .dropna()
                )

                st.bar_chart(
                    summary,
                    color="#AA82C5"
                )

            st.subheader("Prediction Records")

            display_columns = [
                column for column in [
                    "Review",
                    "Prediction",
                    "Confidence (%)",
                    "Time"
                ]
                if column in filtered.columns
            ]

            st.dataframe(
                filtered[display_columns],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Analytics",
                data=filtered.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="sentiment_analytics.csv",
                mime="text/csv"
            )


# ============================================================
# 14. MODEL PERFORMANCE COMPARISON
# ============================================================

elif page == "📊 Model Performance":

    st.title("📊 Model Performance Comparison")

    st.markdown(
        '<p class="subtitle">'
        'Machine Learning vs Deep Learning vs DistilBERT.'
        '</p>',
        unsafe_allow_html=True
    )

    results = pd.DataFrame(MODEL_RESULTS)

    st.info(
        "The main comparison below uses the 216-review validation "
        "results recorded in your ML/DL notebook and current app. "
        "Hover over any bar to see its full metric scores. "
        "DistilBERT is highlighted separately."
    )

    # Best models by family
    ml_best = results[results["Category"] == "Machine Learning"].sort_values(
        "Macro F1", ascending=False
    ).iloc[0]
    dl_best = results[results["Category"] == "Deep Learning"].sort_values(
        "Macro F1", ascending=False
    ).iloc[0]
    transformer_best = results[results["Category"] == "Transformer"].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Best Machine Learning",
        ml_best["Model"],
        f'Macro F1: {ml_best["Macro F1"]:.2f}%'
    )
    c2.metric(
        "Best Deep Learning",
        dl_best["Model"],
        f'Macro F1: {dl_best["Macro F1"]:.2f}%'
    )
    c3.metric(
        "DistilBERT",
        f'{transformer_best["Accuracy"]:.2f}% accuracy',
        f'Macro F1: {transformer_best["Macro F1"]:.2f}%'
    )

    metric = st.selectbox(
        "Choose a metric to compare",
        ["Accuracy", "Macro F1", "Macro Precision", "Macro Recall"],
        key="model_comparison_metric"
    )

    chart_df = results.copy()
    chart_df[metric] = pd.to_numeric(chart_df[metric], errors="coerce")
    chart_df = chart_df.dropna(subset=[metric]).sort_values(metric)

    # DistilBERT uses a standout rose-gold colour; all other models
    # retain muted pastel colours. Hover shows every available score.
    bar_colors = [
        "#B85B83" if model == "DistilBERT" else "#CBB5D7"
        for model in chart_df["Model"]
    ]
    customdata = chart_df[
        ["Category", "Accuracy", "Macro Precision", "Macro Recall",
         "Macro F1", "Evaluation"]
    ].fillna("Not available").to_numpy()

    fig = go.Figure(
        go.Bar(
            x=chart_df[metric],
            y=chart_df["Model"],
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(
                    color=[
                        "#71304F" if model == "DistilBERT" else "#A993B8"
                        for model in chart_df["Model"]
                    ],
                    width=[
                        3 if model == "DistilBERT" else 1
                        for model in chart_df["Model"]
                    ]
                )
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Category: %{customdata[0]}<br>"
                "Accuracy: %{customdata[1]}%<br>"
                "Macro Precision: %{customdata[2]}%<br>"
                "Macro Recall: %{customdata[3]}%<br>"
                "Macro F1: %{customdata[4]}%<br>"
                "Evaluation: %{customdata[5]}<extra></extra>"
            )
        )
    )
    fig.update_layout(
        title=f"{metric} — Model-by-Model Comparison",
        xaxis_title=f"{metric} (%)",
        yaxis_title="",
        xaxis=dict(range=[0, 100], showgrid=True, gridcolor="#E9DDE8"),
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(255,255,255,0.35)",
        paper_bgcolor="rgba(255,255,255,0)",
        font=dict(color="#51404B"),
        height=440,
        margin=dict(l=15, r=20, t=65, b=35),
        hoverlabel=dict(
            bgcolor="#FFF8FC",
            bordercolor="#B85B83",
            font=dict(color="#493442", size=13)
        )
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Tip: move your cursor over a bar to view Accuracy, Macro "
        "Precision, Macro Recall, Macro F1 and evaluation split. "
        "DistilBERT is highlighted in deep rose."
    )

    st.subheader("Best Model in Each Family")
    family_rows = pd.DataFrame([
        {
            "Family": "Machine Learning",
            "Best Model": ml_best["Model"],
            "Accuracy": ml_best["Accuracy"],
            "Macro F1": ml_best["Macro F1"]
        },
        {
            "Family": "Deep Learning",
            "Best Model": dl_best["Model"],
            "Accuracy": dl_best["Accuracy"],
            "Macro F1": dl_best["Macro F1"]
        },
        {
            "Family": "Transformer",
            "Best Model": transformer_best["Model"],
            "Accuracy": transformer_best["Accuracy"],
            "Macro F1": transformer_best["Macro F1"]
        }
    ])
    st.dataframe(
        family_rows.style.format({
            "Accuracy": "{:.2f}%",
            "Macro F1": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Complete Validation Results")
    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Macro F1 is useful for this imbalanced three-class dataset "
        "because it gives equal importance to Negative, Neutral and "
        "Positive sentiment."
    )

    st.divider()
    st.subheader("DistilBERT — Held-Out Test Results")

    test_c1, test_c2, test_c3, test_c4 = st.columns(4)
    test_c1.metric("Accuracy", "81.02%")
    test_c2.metric("Macro Precision", "77.42%")
    test_c3.metric("Macro Recall", "68.05%")
    test_c4.metric("Macro F1", "68.65%")

    st.warning(
        "These held-out test results are shown separately from the "
        "validation comparison. They must not be ranked directly "
        "against validation scores."
    )

    with st.expander("Important: DistilBERT score discrepancy in the supplied files"):
        st.write(
            "The DistilBERT code guide's experiment summary also records "
            "83.80% accuracy and 76.26% Macro F1 against the original "
            "TF-IDF result (79.63% and 68.54%). However, the current app "
            "records 81.02% accuracy and 68.65% Macro F1 for its held-out "
            "test result, while its validation row records 79.63% and "
            "67.65%."
        )
        st.write(
            "Because these DistilBERT figures do not agree, the chart "
            "uses the app's recorded validation row and keeps the app's "
            "held-out test metrics separate. Re-running the DistilBERT "
            "evaluation from the saved model and the exact split is "
            "needed to resolve the alternate 83.80% / 76.26% summary."
        )


# ============================================================
# 15. PREDICTION HISTORY
# ============================================================

elif page == "📚 Prediction History":

    st.title("📚 Prediction History")

    history = st.session_state.prediction_history

    if not history:

        st.info("No predictions yet. Analyze reviews first.")

    else:

        history_df = pd.DataFrame(history)

        st.metric(
            "Total Individual Reviews Analyzed",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        counts = (
            history_df["Prediction"]
            .value_counts()
            .reindex(SENTIMENTS, fill_value=0)
        )

        st.subheader("Prediction Distribution")

        st.bar_chart(
            counts,
            color="#D982A2"
        )

        st.download_button(
            "⬇️ Download Prediction History",
            data=history_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []
            st.session_state.latest_prediction = None

            st.rerun()


# ============================================================
# 16. ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About This Project")

    st.markdown("""
    ### Mobile Phone Review Sentiment Analysis

    This project analyzes mobile phone customer reviews
    and classifies them into three sentiment categories.

    ### Sentiment Classes

    - 🌸 Positive
    - ☁️ Neutral
    - 🌧️ Negative

    ### Machine Learning

    - TF-IDF
    - Traditional ML classifiers
    - Model tuning

    ### Deep Learning

    - LSTM
    - GRU
    - Bidirectional LSTM

    ### Transformer Learning

    - DistilBERT
    - Pretrained language representations
    - Fine-tuning for three-class classification

    ### Advanced Application Features

    - Single review prediction
    - Bulk CSV prediction
    - Integrated Gradients explainability
    - Interactive sentiment analytics
    - Model performance comparison

    ### Technologies

    - Python
    - Pandas
    - PyTorch
    - Scikit-learn
    - Hugging Face Transformers
    - Streamlit
    """)


# ============================================================
# 17. FOOTER
# ============================================================

st.divider()

st.caption(
    "Mobile Phone Review Sentiment Analysis | "
    "Built with Python, PyTorch, DistilBERT and Streamlit"
)
