"""
app.py
------
Streamlit UI for the Auto Email / Ticket Categorizer.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from predict import ModelNotFoundError, PredictionResult, TicketPredictor

st.set_page_config(
    page_title="Auto Email / Ticket Categorizer",
    page_icon="📨",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def get_predictor() -> TicketPredictor:
    """Load the trained model once and cache it across reruns."""
    return TicketPredictor()


CATEGORY_STYLE = {
    "Billing": ("💳", "#2C5FDB"),
    "Technical": ("🛠️", "#E15B5B"),
    "HR": ("🧑\u200d💼", "#0EA5A0"),
    "General": ("📋", "#8a6408"),
}


def render_result(result: PredictionResult) -> None:
    """Render the prediction result as a set of styled metric cards."""
    emoji, color = CATEGORY_STYLE.get(result.category, ("📨", "#4B5A78"))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div style="border:1px solid #DCE2ED;border-radius:12px;padding:16px;">
                <div style="font-size:13px;color:#4B5A78;">Predicted Category</div>
                <div style="font-size:22px;font-weight:700;color:{color};">
                    {emoji} {result.category}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div style="border:1px solid #DCE2ED;border-radius:12px;padding:16px;">
                <div style="font-size:13px;color:#4B5A78;">Confidence</div>
                <div style="font-size:22px;font-weight:700;">{result.confidence:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(min(int(result.confidence), 100))

    col3, col4 = st.columns(2)
    with col3:
        priority_color = "#E15B5B" if result.priority == "HIGH" else "#0EA5A0"
        st.markdown(
            f"""
            <div style="border:1px solid #DCE2ED;border-radius:12px;padding:16px;">
                <div style="font-size:13px;color:#4B5A78;">Priority</div>
                <div style="font-size:20px;font-weight:700;color:{priority_color};">
                    {result.priority}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        if result.needs_human_review:
            st.markdown(
                """
                <div style="border:1px solid #E9A61B;background:#FFFDF6;border-radius:12px;padding:16px;">
                    <div style="font-size:13px;color:#4B5A78;">Review Status</div>
                    <div style="font-size:18px;font-weight:700;color:#8a6408;">
                        ⚠️ Needs Human Review
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="border:1px solid #DCE2ED;background:#F5FFFB;border-radius:12px;padding:16px;">
                    <div style="font-size:13px;color:#4B5A78;">Review Status</div>
                    <div style="font-size:18px;font-weight:700;color:#0EA5A0;">
                        ✅ Auto-Routed
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    """Streamlit app entry point."""
    st.title("📨 Auto Email / Ticket Categorizer")
    st.caption(
        "Automatically classify support tickets into Billing, Technical, HR, "
        "or General — with confidence scoring and priority detection."
    )

    with st.sidebar:
        st.header("About")
        st.write(
            "This tool uses a TF-IDF + classical ML pipeline (Multinomial "
            "Naive Bayes vs Logistic Regression, best model auto-selected) "
            "to categorize incoming support tickets and flag urgent ones."
        )
        st.markdown("**Categories:** Billing · Technical · HR · General")
        st.markdown("**Review threshold:** confidence < 60%")
        st.markdown(
            "**High priority keywords:** urgent, critical, server down, "
            "payment failed, not working, error, asap"
        )

    ticket_text = st.text_area(
        "Paste the email / ticket text below",
        height=180,
        placeholder=(
            "e.g. My payment failed twice today and the checkout page keeps "
            "showing a critical error, please help asap."
        ),
    )

    predict_clicked = st.button("🔍 Predict", type="primary", use_container_width=True)

    if predict_clicked:
        if not ticket_text.strip():
            st.warning("Please enter some ticket text before predicting.")
            return

        try:
            predictor = get_predictor()
        except ModelNotFoundError as exc:
            st.error(
                f"Model not found: {exc}\n\nPlease run `python train.py` first "
                "to train and save the model."
            )
            return

        try:
            with st.spinner("Analyzing ticket..."):
                result = predictor.predict(ticket_text)
        except ValueError as exc:
            st.error(str(exc))
            return

        st.divider()
        render_result(result)


if __name__ == "__main__":
    main()
