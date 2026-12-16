"""Arabic Sentiment Analysis: Streamlit app (single text, batch CSV, explanations).

Run:  streamlit run app.py        (needs the models/ folder created by the training notebook)
"""
import io

import pandas as pd
import streamlit as st

from sentiment_core import explain_occlusion, explanation_html, load_predictor, score_dataframe

st.set_page_config(page_title="Arabic Sentiment Analysis", page_icon="💬", layout="wide")
st.markdown("""
<style>
textarea { direction: rtl; text-align: right; font-size: 1.15rem !important; }
.result-box { padding: 14px 18px; border-radius: 10px; font-size: 1.3rem; font-weight: 600; margin: 6px 0 12px 0; }
</style>""", unsafe_allow_html=True)

COLORS = {"positive": "#1e9e5a", "negative": "#d64545", "mixed": "#e0a100"}
EXAMPLES = {
    "(write your own)": "",
    "Positive, MSA": "الخدمة ممتازة والموظفين محترمين جدا والمكان نظيف",
    "Negative, MSA": "تجربة سيئة جدا ولن أعود مرة أخرى",
    "Mixed": "الاكل لذيذ لكن الخدمة بطيئة جدا",
    "Positive, Jordanian": "والله تجربة تحفة وبرجع عليه اكيد",
    "Negative, Jordanian": "ما عجبني ابدا ومضيعة للوقت والفلوس",
    "Negation": "لا يوجد اي عيب في المنتج وهو يستحق كل قرش",
}


@st.cache_resource(show_spinner="Loading model...")
def get_predictor():
    return load_predictor("models")


try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.title("💬 Arabic Sentiment Analysis")
st.caption(f"Model: **{'fine-tuned Arabic transformer' if predictor.kind == 'transformer' else 'TF-IDF + Logistic Regression'}** · "
           f"classes: {', '.join(predictor.classes)}")

tab_single, tab_batch, tab_about = st.tabs(["✍️ Single text", "📁 Batch (CSV)", "ℹ️ About"])

# ------------------------------------------------------------------ single
with tab_single:
    choice = st.selectbox("Try an example", list(EXAMPLES))
    text = st.text_area("Arabic text", value=EXAMPLES[choice], height=140, placeholder="اكتب نصا عربيا هنا...")
    explain = st.checkbox("Explain which words drove the result", value=True)
    if st.button("Analyze", type="primary") and text.strip():
        res = explain_occlusion(predictor, text) if explain else None
        probs = res["probs"] if res else predictor.predict_proba([text])[0]
        i = int(probs.argmax())
        label, conf = predictor.classes[i], float(probs[i])
        color = COLORS.get(label.lower(), "#555")
        st.markdown(f'<div class="result-box" style="background:{color}22;border-left:6px solid {color};color:{color}">'
                    f'{label} · {conf:.1%} confidence</div>', unsafe_allow_html=True)
        if conf < 0.55:
            st.warning("Low confidence: the model is unsure about this text.")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=predictor.classes))
        if res:
            st.markdown("**Why?** Green words support the prediction, red words argue against it.")
            st.markdown(explanation_html(res["tokens"]), unsafe_allow_html=True)

# ------------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV or Excel file with a text column. You get a label and confidence for every row, plus a file to download.")
    up = st.file_uploader("CSV / TSV / Excel", type=["csv", "tsv", "xlsx"])
    max_rows = st.slider("Maximum rows to score", 100, 20000, 2000, 100)
    if up:
        name = up.name.lower()
        if name.endswith(".xlsx"):
            data = pd.read_excel(up)
        else:
            data = pd.read_csv(up, sep="\t" if name.endswith(".tsv") else None, engine="python")
        st.write(f"{len(data):,} rows, columns: {list(data.columns)}")
        guess = next((c for c in data.columns if str(c).lower() in ("text", "review", "comment", "feed", "tweet", "content")), data.columns[0])
        col = st.selectbox("Text column", list(data.columns), index=list(data.columns).index(guess))
        truth = st.selectbox("True label column (optional, to measure accuracy)", ["(none)"] + list(data.columns))
        if st.button("Score file", type="primary"):
            sub = data.head(max_rows).dropna(subset=[col]).reset_index(drop=True)
            with st.spinner(f"Scoring {len(sub):,} rows..."):
                scored = score_dataframe(sub, col, predictor)
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows scored", f"{len(scored):,}")
            c2.metric("Average confidence", f"{scored['confidence'].mean():.1%}")
            c3.metric("Low confidence (< 55%)", f"{(scored['confidence'] < 0.55).mean():.1%}")
            if truth != "(none)":
                acc = (scored["predicted_label"].astype(str) == scored[truth].astype(str)).mean()
                st.info(f"Accuracy against `{truth}`: **{acc:.1%}** (only meaningful if the labels use the same names as the model)")
            st.bar_chart(scored["predicted_label"].value_counts())
            st.dataframe(scored.head(200), use_container_width=True)
            buf = io.StringIO()
            scored.to_csv(buf, index=False)
            st.download_button("⬇️ Download results (CSV)", buf.getvalue().encode("utf-8-sig"),
                               file_name="sentiment_results.csv", mime="text/csv")

# ------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**What it does:** classifies Arabic text as positive, negative or mixed.

**Training data:** ~100k Arabic reviews. The model was also tested on Jordanian-dialect tweets (AJGT) to measure the gap between formal Arabic and dialect.

**How the explanation works:** each word is removed in turn and the change in the winning class probability is measured (occlusion).
It shows what the model reacts to, not a proof of why.

**Limits:** sarcasm and long mixed reviews are hard; dialects other than the ones tested may score lower; the model is a prototype, not a production moderation tool.
""")
