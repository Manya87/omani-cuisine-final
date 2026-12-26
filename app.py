import html
import json
from pathlib import Path

import open_clip
import streamlit as st
import torch
import torch.nn.functional as functional
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "omani_food_clip.pt"
RECIPES_PATH = ROOT / "recipes.json"

st.set_page_config(
    page_title="Omani Table | Dish Recognition",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #192c27;
        --muted: #68766e;
        --green: #286a51;
        --green-deep: #194c3b;
        --mint: #e8f2e9;
        --cream: #fbf8f0;
        --line: #e8e8df;
        --gold: #c99547;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 12% 3%, rgba(211, 231, 211, .56), transparent 31rem),
            linear-gradient(180deg, #f7f8f2 0%, #fbf8f0 48%, #f5f3eb 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppDeployButton"] { display: none; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1160px;
        padding: 2.1rem 2rem 3.5rem;
    }
    h1, h2, h3, p { color: var(--ink); }
    .brand-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: .7rem;
        color: var(--green-deep);
        font-size: .9rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 2.35rem;
        height: 2.35rem;
        border-radius: 50%;
        background: var(--green-deep);
        color: #fff;
        font-size: 1.1rem;
    }
    .model-chip {
        border: 1px solid #dce5da;
        border-radius: 99px;
        padding: .48rem .8rem;
        color: var(--muted);
        font-size: .76rem;
        font-weight: 700;
        background: rgba(255,255,255,.7);
    }
    .hero {
        position: relative;
        overflow: hidden;
        border: 1px solid #dce8dc;
        border-radius: 28px;
        padding: clamp(2rem, 5vw, 4rem);
        background:
            radial-gradient(circle at 92% 14%, rgba(220, 188, 127, .22), transparent 15rem),
            linear-gradient(118deg, #edf5ec 0%, #f8f7ee 64%, #f1eee1 100%);
        box-shadow: 0 18px 55px rgba(31, 65, 48, .07);
    }
    .eyebrow {
        color: var(--green);
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .18em;
        text-transform: uppercase;
    }
    .hero h1 {
        max-width: 720px;
        margin: .8rem 0 .7rem;
        color: var(--ink);
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(2.5rem, 6vw, 4.6rem);
        font-weight: 500;
        letter-spacing: -.045em;
        line-height: 1.03;
    }
    .hero-copy {
        max-width: 650px;
        margin: 0;
        color: #52635a;
        font-size: 1.08rem;
        line-height: 1.7;
    }
    .hero-note {
        display: inline-flex;
        align-items: center;
        gap: .5rem;
        margin-top: 1.5rem;
        border-radius: 99px;
        padding: .55rem .85rem;
        background: rgba(255,255,255,.7);
        color: var(--green-deep);
        font-size: .82rem;
        font-weight: 700;
    }
    .section-heading {
        margin: 2rem 0 1rem;
        color: var(--ink);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.55rem;
    }
    .step-label {
        margin-bottom: .4rem;
        color: var(--green);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .panel-title {
        margin: 0 0 .35rem;
        color: var(--ink);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.45rem;
    }
    .panel-copy {
        margin: 0 0 1rem;
        color: var(--muted);
        font-size: .92rem;
        line-height: 1.6;
    }
    div[data-testid="stFileUploaderDropzone"] {
        min-height: 150px;
        border: 1.5px dashed #9ab9a4;
        border-radius: 18px;
        background: rgba(255,255,255,.68);
    }
    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--green);
        background: #f4f9f2;
    }
    div[data-testid="stFileUploaderDropzone"] button {
        border: 0;
        border-radius: 9px;
        background: var(--green);
        color: white;
    }
    div[data-testid="stFileUploaderDropzone"] button:hover {
        background: var(--green-deep);
        color: white;
    }
    [data-testid="stImage"] img {
        border: 1px solid var(--line);
        border-radius: 18px;
    }
    .result-card, .empty-card, .detail-card {
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.35rem 1.5rem;
        background: rgba(255,255,255,.82);
        box-shadow: 0 10px 30px rgba(44, 55, 45, .045);
    }
    .result-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: .6rem;
    }
    .result-kicker {
        color: var(--muted);
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .category-pill {
        display: inline-flex;
        align-items: center;
        gap: .35rem;
        border-radius: 99px;
        padding: .42rem .7rem;
        font-size: .72rem;
        font-weight: 800;
        white-space: nowrap;
    }
    .category-veg { background: #e7f3e8; color: #246344; }
    .category-non-veg { background: #f8ebe4; color: #9a4e34; }
    .category-unknown { background: #efefe9; color: #62685f; }
    .dish-name {
        margin: 1rem 0 .2rem;
        color: var(--ink);
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        line-height: 1.15;
    }
    .score-row {
        display: flex;
        align-items: baseline;
        gap: .55rem;
        margin-top: 1rem;
    }
    .score-number {
        color: var(--green-deep);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 2rem;
    }
    .score-label { color: var(--muted); font-size: .82rem; }
    .empty-card {
        display: flex;
        min-height: 255px;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        background: linear-gradient(145deg, rgba(255,255,255,.82), rgba(242,246,237,.9));
    }
    .empty-icon {
        display: grid;
        place-items: center;
        width: 3.6rem;
        height: 3.6rem;
        margin-bottom: .8rem;
        border-radius: 50%;
        background: var(--mint);
        color: var(--green);
        font-size: 1.6rem;
    }
    .empty-card h3 {
        margin: 0 0 .35rem;
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.4rem;
    }
    .empty-card p {
        max-width: 320px;
        margin: 0;
        color: var(--muted);
        font-size: .9rem;
        line-height: 1.6;
    }
    .alternate-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: .8rem;
        border-bottom: 1px solid #efefe8;
        padding: .75rem 0;
    }
    .alternate-row:last-child { border-bottom: 0; }
    .alternate-name { color: var(--ink); font-size: .92rem; font-weight: 700; }
    .alternate-meta { color: var(--muted); font-size: .78rem; }
    .ingredient-chip {
        display: inline-block;
        margin: .25rem .28rem .15rem 0;
        border: 1px solid #e2e8df;
        border-radius: 99px;
        padding: .42rem .7rem;
        background: #f5f8f2;
        color: #45604e;
        font-size: .8rem;
    }
    .footer-note {
        margin-top: 2.3rem;
        border-top: 1px solid #e7e6dc;
        padding-top: 1rem;
        color: var(--muted);
        font-size: .78rem;
        line-height: 1.6;
    }
    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] { padding: 1.2rem 1rem 2.5rem; }
        .brand-row { align-items: flex-start; }
        .brand { font-size: .76rem; }
        .model-chip { font-size: .66rem; }
        .hero { border-radius: 21px; }
        .result-top { align-items: flex-start; flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.markdown(
        '<div class="hero"><div class="eyebrow">Omani Table · Food recognition</div>'
        '<h1>Discover a dish.</h1><p class="hero-copy">'
        "Train the model first, then return here to identify a dish and see "
        "its vegetarian classification.</p></div>",
        unsafe_allow_html=True,
    )
    st.warning("Model not trained yet. Prepare `dataset_macro/` and run `python train.py`.")
    st.stop()


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model, _, preprocess = open_clip.create_model_and_transforms(
        checkpoint["architecture"], pretrained=checkpoint["pretrained"]
    )
    classifier = torch.nn.Linear(
        checkpoint["embedding_dim"], len(checkpoint["classes"])
    )
    classifier.load_state_dict(checkpoint["classifier_state_dict"])
    model = model.to(device).eval()
    classifier = classifier.to(device).eval()
    return (
        model,
        classifier,
        preprocess,
        checkpoint["classes"],
        checkpoint.get("class_categories", {}),
        device,
    )


model, classifier, preprocess, classes, class_categories, device = load_model()
recipes = json.loads(RECIPES_PATH.read_text(encoding="utf-8"))

st.markdown(
    f"""
    <div class="brand-row">
        <div class="brand"><span class="brand-mark">✦</span> Omani Table</div>
        <div class="model-chip">CLIP ViT-B/16 &nbsp;·&nbsp; {len(classes)} trained dishes</div>
    </div>
    <section class="hero">
        <div class="eyebrow">A taste of Oman, one photo at a time</div>
        <h1>What’s on your table?</h1>
        <p class="hero-copy">
            Share a dish photo and let our vision model find its closest match,
            then see whether that dish is classified as vegetarian or non-vegetarian.
        </p>
        <div class="hero-note">✧ &nbsp; Dish recognition made simple</div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-heading">Identify your dish</div>', unsafe_allow_html=True)
upload_column, result_column = st.columns([1, 1], gap="large")

with upload_column:
    st.markdown(
        '<div class="step-label">Step 01</div>'
        '<div class="panel-title">Add a food photo</div>'
        '<p class="panel-copy">For the best match, use a clear photo with the dish in focus.</p>',
        unsafe_allow_html=True,
    )
    photo = st.file_uploader(
        "Choose a dish image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    image = None
    if photo is not None:
        try:
            with Image.open(photo) as uploaded_image:
                uploaded_image.load()
                image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("That file could not be opened as an image. Please choose a valid JPG, PNG, or WebP photo.")
        if image is not None:
            st.image(image, caption=photo.name, width="stretch")
    else:
        st.markdown(
            '<div class="empty-card"><div class="empty-icon">＋</div>'
            '<h3>Your photo goes here</h3>'
            '<p>Drop an image above or browse your device to get started.</p></div>',
            unsafe_allow_html=True,
        )

with result_column:
    st.markdown(
        '<div class="step-label">Step 02</div>'
        '<div class="panel-title">Your prediction</div>'
        '<p class="panel-copy">The closest trained dish label and its food category.</p>',
        unsafe_allow_html=True,
    )
    if image is None:
        st.markdown(
            '<div class="empty-card"><div class="empty-icon">✧</div>'
            '<h3>Results will appear here</h3>'
            '<p>The model compares your photo with its trained dish categories.</p></div>',
            unsafe_allow_html=True,
        )
    elif photo is not None:
        tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            features = model.encode_image(tensor).float()
            features = functional.normalize(features, dim=-1)
            scores = torch.softmax(classifier(features), dim=1)[0]
            top_scores, top_indices = torch.topk(scores, k=min(3, len(classes)))

        predicted_index = int(top_indices[0].item())
        predicted_name = classes[predicted_index]
        predicted_recipe = recipes.get(predicted_name, {})
        predicted_title = predicted_recipe.get(
            "name", predicted_name.replace("_", " ").title()
        )
        predicted_category = (
            class_categories.get(predicted_name)
            or predicted_recipe.get("category")
            or "Category unavailable"
        )
        normalized_category = predicted_category.lower().replace("_", "-")
        if "non" in normalized_category:
            category_style = "category-non-veg"
            category_icon = "●"
            category_label = "Non-Vegetarian"
        elif "veg" in normalized_category:
            category_style = "category-veg"
            category_icon = "●"
            category_label = "Vegetarian"
        else:
            category_style = "category-unknown"
            category_icon = "●"
            category_label = "Category unavailable"

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-top">
                    <span class="result-kicker">Closest dish match</span>
                    <span class="category-pill {category_style}">
                        {category_icon} &nbsp; {html.escape(category_label)}
                    </span>
                </div>
                <div class="dish-name">{html.escape(predicted_title)}</div>
                <div class="score-row">
                    <span class="score-number">{scores[predicted_index].item():.0%}</span>
                    <span class="score-label">relative model score</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Scores are model outputs, not calibrated probabilities; use them as a guide.")

        with st.expander("See other likely matches", expanded=False):
            for score, class_index in zip(top_scores[1:], top_indices[1:]):
                alternate_name = classes[int(class_index.item())]
                alternate_recipe = recipes.get(alternate_name, {})
                alternate_title = alternate_recipe.get(
                    "name", alternate_name.replace("_", " ").title()
                )
                alternate_category = (
                    class_categories.get(alternate_name)
                    or alternate_recipe.get("category")
                    or "Category unavailable"
                )
                st.markdown(
                    f"""
                    <div class="alternate-row">
                        <span>
                            <span class="alternate-name">{html.escape(alternate_title)}</span><br>
                            <span class="alternate-meta">{html.escape(alternate_category)}</span>
                        </span>
                        <span class="alternate-meta">{score.item():.0%}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if predicted_recipe:
            st.markdown(
                '<div class="section-heading">A little more about it</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="detail-card"><div class="step-label">Typical ingredients</div>'
                + "".join(
                    f'<span class="ingredient-chip">{html.escape(ingredient)}</span>'
                    for ingredient in predicted_recipe.get("ingredients", [])
                )
                + "</div>",
                unsafe_allow_html=True,
            )
            if predicted_recipe.get("note"):
                st.caption(predicted_recipe["note"])
            st.caption(
                "Ingredients are recipe-based, not visually detected. Recipes vary; "
                "check directly for dietary needs and allergens."
            )

st.markdown(
    f"""
    <div class="footer-note">
        Trained dish labels: {len(classes)}. Foods outside these categories may be
        misidentified. The vegetarian/non-vegetarian badge describes the dataset label,
        not the ingredients in your specific serving.
    </div>
    """,
    unsafe_allow_html=True,
)
