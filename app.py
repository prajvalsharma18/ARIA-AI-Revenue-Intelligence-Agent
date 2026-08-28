
"""
app.py
------
AI Revenue Recovery Agent - Streamlit Dashboard

Entry point for the application. Run with:
    streamlit run app.py
"""

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.analyzer import analyze_failed_transactions
from agents.decision_agent import decide_for_dataframe
from agents.message_generator import generate_recovery_message
from models.recovery_model import RecoveryModel
from utils.data_processor import (
    apply_filters,
    compute_summary_metrics,
    load_data,
)


# --------------------------------------------------------------------------
# Page config + light custom styling
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Revenue Recovery Agent",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .metric-card {
            background: #ffffff;
            border: 1px solid #e6e6e6;
            border-radius: 10px;
            padding: 14px 18px;
        }

        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #ececec;
            border-radius: 10px;
            padding: 12px 16px 4px 16px;
        }

        .priority-high {
            color: #d6336c;
            font-weight: 700;
        }

        .priority-medium {
            color: #e8830f;
            font-weight: 700;
        }

        .priority-low {
            color: #2f9e44;
            font-weight: 700;
        }

        .explain-box {
            background: #f8f9fb;
            border-left: 4px solid #5c7cfa;
            padding: 12px 16px;
            border-radius: 6px;
            font-size: 0.92rem;
        }

        .synthetic-badge {
            background: #fff3bf;
            color: #664d03;
            padding: 2px 10px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "payments.csv",
)


# --------------------------------------------------------------------------
# Cached data loading + analysis pipeline
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_analyzed_data(path: str) -> pd.DataFrame:
    """Load raw data, then run it through the analyzer + decision agent."""

    df = load_data(path)

    df = analyze_failed_transactions(df)

    recovery_probabilities = None

    if RecoveryModel.model_exists():
        try:
            model = RecoveryModel.load()

            failed_mask = df["payment_status"] == "Failed"

            probs = model.predict_proba(
                df.loc[failed_mask]
            )

            recovery_probabilities = pd.Series(
                probs,
                index=df.loc[failed_mask].index,
            )

        except Exception:
            recovery_probabilities = None

    df = decide_for_dataframe(
        df,
        recovery_probabilities,
    )

    if recovery_probabilities is not None:
        df["ml_recovery_probability"] = (
            recovery_probabilities.reindex(df.index)
        )
    else:
        df["ml_recovery_probability"] = None

    return df


def priority_badge(priority: str) -> str:
    if priority == "High Priority":
        return (
            '<span class="priority-high">'
            f"🔴 {priority}"
            "</span>"
        )

    elif priority == "Medium Priority":
        return (
            '<span class="priority-medium">'
            f"🟠 {priority}"
            "</span>"
        )

    elif priority == "Low Priority":
        return (
            '<span class="priority-low">'
            f"🟢 {priority}"
            "</span>"
        )

    return priority or "-"


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


# --------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------

if not os.path.exists(DATA_PATH):
    st.error(
        "No dataset found at data/payments.csv.\n\n"
        "Run `python data/generate_data.py` from the project root "
        "to generate the synthetic demo dataset."
    )
    st.stop()


df = get_analyzed_data(DATA_PATH)
model_ready = RecoveryModel.model_exists()


# --------------------------------------------------------------------------
# Sidebar navigation + filters
# --------------------------------------------------------------------------

st.sidebar.title("💳 AI Revenue Recovery")

st.sidebar.markdown(
    '<span class="synthetic-badge">SYNTHETIC DEMO DATA</span>',
    unsafe_allow_html=True,
)

st.sidebar.caption(
    "Built for the Razorpay AI Buildathon 2026"
)


page = st.sidebar.radio(
    "Navigate",
    [
        "📊 Dashboard",
        "🔎 Transaction Explorer",
        "🤖 AI Recovery Center",
        "📈 Analytics",
    ],
)


st.sidebar.markdown("---")
st.sidebar.subheader("Filters")


# --------------------------------------------------------------------------
# Date filter
# --------------------------------------------------------------------------

min_date = df["transaction_date"].min().date()
max_date = df["transaction_date"].max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)


# --------------------------------------------------------------------------
# Payment status filter
# --------------------------------------------------------------------------

status_options = [
    "All"
] + sorted(
    df["payment_status"].dropna().unique().tolist()
)

status_sel = st.sidebar.multiselect(
    "Payment status",
    status_options,
    default=["All"],
)


# --------------------------------------------------------------------------
# Payment method filter
# --------------------------------------------------------------------------

method_options = [
    "All"
] + sorted(
    df["payment_method"].dropna().unique().tolist()
)

method_sel = st.sidebar.multiselect(
    "Payment method",
    method_options,
    default=["All"],
)


# --------------------------------------------------------------------------
# Failure reason filter
# --------------------------------------------------------------------------

reason_options = [
    "All"
] + sorted(
    df["failure_reason"].dropna().unique().tolist()
)

reason_sel = st.sidebar.multiselect(
    "Failure reason",
    reason_options,
    default=["All"],
)


# --------------------------------------------------------------------------
# Priority filter
# --------------------------------------------------------------------------

priority_options = [
    "All"
] + sorted(
    df["priority"].dropna().unique().tolist()
)

priority_sel = st.sidebar.multiselect(
    "Priority",
    priority_options,
    default=["All"],
)


# --------------------------------------------------------------------------
# Customer segment filter
# --------------------------------------------------------------------------

segment_options = [
    "All"
] + sorted(
    df["customer_segment"].dropna().unique().tolist()
)

segment_sel = st.sidebar.multiselect(
    "Customer segment",
    segment_options,
    default=["All"],
)


# --------------------------------------------------------------------------
# Apply filters
# --------------------------------------------------------------------------

filtered_df = apply_filters(
    df,
    date_range=(
        date_range
        if isinstance(date_range, tuple)
        else None
    ),
    payment_status=status_sel,
    payment_method=method_sel,
    failure_reason=reason_sel,
    priority=priority_sel,
    customer_segment=segment_sel,
)


# --------------------------------------------------------------------------
# Model status
# --------------------------------------------------------------------------

if not model_ready:
    st.sidebar.warning(
        "ML recovery model not trained yet.\n\n"
        "Run `python models/train_model.py` to enable "
        "ML-based recovery probability. The app works fine "
        "without it (rule-based scoring only)."
    )


# ==========================================================================
# PAGE: DASHBOARD
# ==========================================================================

if page == "📊 Dashboard":

    st.title("Revenue Recovery Dashboard")

    st.caption(
        "Overview of payment performance and AI-estimated "
        "recoverable revenue."
    )

    metrics = compute_summary_metrics(filtered_df)

    # ----------------------------------------------------------------------
    # Metrics
    # ----------------------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Transactions",
        f"{metrics['total_transactions']:,}",
    )

    c2.metric(
        "Successful Payments",
        f"{metrics['successful_transactions']:,}",
    )

    c3.metric(
        "Failed Payments",
        f"{metrics['failed_transactions']:,}",
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Failed Revenue",
        format_inr(
            metrics["failed_revenue"]
        ),
    )

    c5.metric(
        "Potential Recoverable Revenue",
        format_inr(
            metrics["potential_recoverable_revenue"]
        ),
    )

    c6.metric(
        "Recovery Rate",
        f"{metrics['recovery_rate']}%",
    )

    st.markdown("### ")

    col1, col2 = st.columns(2)

    # ----------------------------------------------------------------------
    # Success vs failure
    # ----------------------------------------------------------------------

    with col1:

        status_counts = (
            filtered_df["payment_status"]
            .value_counts()
            .reset_index()
        )

        status_counts.columns = [
            "status",
            "count",
        ]

        fig = px.pie(
            status_counts,
            names="status",
            values="count",
            title="Payment Success vs Failure",
            color="status",
            color_discrete_map={
                "Success": "#2f9e44",
                "Failed": "#d6336c",
            },
            hole=0.45,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    # ----------------------------------------------------------------------
    # Failure reasons
    # ----------------------------------------------------------------------

    with col2:

        failed_only = filtered_df[
            filtered_df["payment_status"] == "Failed"
        ]

        reason_counts = (
            failed_only["failure_reason"]
            .value_counts()
            .reset_index()
        )

        reason_counts.columns = [
            "failure_reason",
            "count",
        ]

        if len(reason_counts) > 0:

            fig = px.bar(
                reason_counts,
                x="failure_reason",
                y="count",
                title="Failure Reasons",
                color="count",
                color_continuous_scale="Reds",
            )

            fig.update_layout(
                xaxis_title="",
                yaxis_title="Count",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:

            st.info(
                "No failed transactions in the current filter selection."
            )

    # ----------------------------------------------------------------------
    # Revenue by payment method
    # ----------------------------------------------------------------------

    col3, col4 = st.columns(2)

    with col3:

        rev_by_method = (
            filtered_df
            .groupby("payment_method")["amount"]
            .sum()
            .reset_index()
        )

        if len(rev_by_method) > 0:

            fig = px.bar(
                rev_by_method.sort_values(
                    "amount",
                    ascending=False,
                ),
                x="payment_method",
                y="amount",
                title="Revenue by Payment Method",
                color="amount",
                color_continuous_scale="Blues",
            )

            fig.update_layout(
                xaxis_title="",
                yaxis_title="Revenue (₹)",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:

            st.info(
                "No payment method data available."
            )

    # ----------------------------------------------------------------------
    # Priority distribution
    # ----------------------------------------------------------------------

    with col4:

        priority_counts = (
            failed_only["priority"]
            .value_counts()
            .reset_index()
        )

        priority_counts.columns = [
            "priority",
            "count",
        ]

        if len(priority_counts) > 0:

            fig = px.pie(
                priority_counts,
                names="priority",
                values="count",
                title="Recovery Priority Distribution",
                color="priority",
                color_discrete_map={
                    "High Priority": "#d6336c",
                    "Medium Priority": "#e8830f",
                    "Low Priority": "#2f9e44",
                },
                hole=0.45,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:

            st.info(
                "No failed transactions available."
            )

    # ----------------------------------------------------------------------
    # Failed revenue by segment
    # ----------------------------------------------------------------------

    seg_failed_rev = (
        failed_only
        .groupby("customer_segment")["amount"]
        .sum()
        .reset_index()
    )

    if len(seg_failed_rev) > 0:

        fig = px.bar(
            seg_failed_rev.sort_values(
                "amount",
                ascending=False,
            ),
            x="customer_segment",
            y="amount",
            title="Failed Revenue by Customer Segment",
            color="amount",
            color_continuous_scale="Oranges",
        )

        fig.update_layout(
            xaxis_title="",
            yaxis_title="Failed Revenue (₹)",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No failed revenue data available."
        )

    # ----------------------------------------------------------------------
    # Failed transactions
    # ----------------------------------------------------------------------

    st.markdown("### Failed Transactions")

    display_cols = [
        "transaction_id",
        "customer_name",
        "amount",
        "payment_method",
        "failure_reason",
        "priority",
        "recovery_score",
        "recommended_action",
    ]

    if len(failed_only) > 0:

        st.dataframe(
            failed_only[
                display_cols
            ].sort_values(
                "recovery_score",
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No failed transactions match the current filters."
        )


# ==========================================================================
# PAGE: TRANSACTION EXPLORER
# ==========================================================================

elif page == "🔎 Transaction Explorer":

    st.title("Transaction Explorer")

    st.caption(
        "Browse every transaction and drill into a specific "
        "one for full AI analysis."
    )

    view_cols = [
        "transaction_id",
        "customer_name",
        "amount",
        "payment_method",
        "payment_status",
        "failure_reason",
        "priority",
        "recovery_score",
        "recommended_action",
    ]

    if len(filtered_df) > 0:

        st.dataframe(
            filtered_df[view_cols],
            use_container_width=True,
            hide_index=True,
            height=350,
        )

    else:

        st.info(
            "No transactions match the current filter selection."
        )

    st.markdown("---")

    st.subheader("Transaction Detail")

    failed_ids = (
        filtered_df.loc[
            filtered_df["payment_status"] == "Failed",
            "transaction_id",
        ]
        .tolist()
    )

    if not failed_ids:

        st.info(
            "No failed transactions in the current filter selection."
        )

    else:

        selected_id = st.selectbox(
            "Select a failed transaction to inspect",
            failed_ids,
        )

        row = (
            filtered_df.loc[
                filtered_df["transaction_id"] == selected_id
            ]
            .iloc[0]
        )

        colA, colB = st.columns(2)

        # ------------------------------------------------------------------
        # Customer information
        # ------------------------------------------------------------------

        with colA:

            st.markdown(
                "#### Customer Information"
            )

            st.write(
                f"**Name:** {row['customer_name']}"
            )

            st.write(
                f"**Customer ID:** {row['customer_id']}"
            )

            st.write(
                f"**Segment:** {row['customer_segment']}"
            )

            st.write(
                f"**History:** {row['customer_history']}"
            )

        # ------------------------------------------------------------------
        # Transaction information
        # ------------------------------------------------------------------

        with colB:

            st.markdown(
                "#### Transaction Information"
            )

            st.write(
                f"**Transaction ID:** "
                f"{row['transaction_id']}"
            )

            st.write(
                f"**Amount:** "
                f"{format_inr(row['amount'])} "
                f"({row['currency']})"
            )

            st.write(
                f"**Payment Method:** "
                f"{row['payment_method']}"
            )

            st.write(
                f"**Date:** "
                f"{row['transaction_date']}"
            )

            st.write(
                f"**Retry Count:** "
                f"{row['retry_count']}"
            )

        # ------------------------------------------------------------------
        # Failure & recovery analysis
        # ------------------------------------------------------------------

        st.markdown(
            "#### Failure & Recovery Analysis"
        )

        st.write(
            f"**Failure Reason:** "
            f"{row['failure_reason']}"
        )

        st.markdown(
            f"**Priority:** "
            f"{priority_badge(row['priority'])}",
            unsafe_allow_html=True,
        )

        st.write(
            f"**Recovery Score:** "
            f"{row['recovery_score']} / 100"
        )

        if pd.notna(
            row.get("ml_recovery_probability")
        ):

            st.write(
                "**ML Recovery Probability:** "
                f"{row['ml_recovery_probability'] * 100:.1f}%"
            )

        st.markdown(
            '<div class="explain-box">'
            "🧠 <b>AI Analysis:</b> "
            f"{row['priority_explanation']}"
            "</div>",
            unsafe_allow_html=True,
        )

        st.write("")

        st.markdown(
            '<div class="explain-box">'
            "🤖 <b>Recommended Action — "
            f"{row['recommended_action']}:</b> "
            f"{row['action_explanation']}"
            "</div>",
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------------------
        # Recovery message
        # ------------------------------------------------------------------

        st.markdown("#### Recovery Message")

        msg_key = f"msg_{selected_id}"

        if st.button(
            "✨ Generate AI Recovery Message",
            key=f"gen_{selected_id}",
        ):

            with st.spinner(
                "Generating personalized message..."
            ):

                result = generate_recovery_message(
                    customer_name=row["customer_name"],
                    amount=row["amount"],
                    failure_reason=row["failure_reason"],
                    action=row["recommended_action"],
                    currency=row["currency"],
                    segment=row["customer_segment"],
                )

                st.session_state[msg_key] = result

        if msg_key in st.session_state:

            result = st.session_state[msg_key]

            # Customer-facing generated message
            st.success(
                result["message"]
            )

            # Generation source
            if result["mode"] == "llm":

                st.caption(
                    "🧠 Generated by Gemini"
                )

            else:

                st.caption(
                    "📋 Generated from template (fallback mode)"
                )

                # Technical details are hidden from the
                # customer-facing message area.
                if result.get("error"):

                    with st.expander(
                        "Technical generation details"
                    ):

                        st.code(
                            result["error"]
                        )


# ==========================================================================
# PAGE: AI RECOVERY CENTER
# ==========================================================================

elif page == "🤖 AI Recovery Center":

    st.title("AI Recovery Center")

    st.caption(
        "High-priority cases and AI-recommended recovery "
        "actions, ready for outreach."
    )

    # ----------------------------------------------------------------------
    # Filter failed transactions
    # ----------------------------------------------------------------------

    failed_df = filtered_df[
        filtered_df["payment_status"] == "Failed"
    ].copy()

    high_priority = (
        failed_df[
            failed_df["priority"] == "High Priority"
        ]
        .sort_values(
            "recovery_score",
            ascending=False,
        )
    )

    num_high_priority = len(high_priority)

    # ----------------------------------------------------------------------
    # Metrics
    # ----------------------------------------------------------------------

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "High-Priority Cases",
        num_high_priority,
    )

    m2.metric(
        "High-Priority Recoverable Value",
        format_inr(
            high_priority["amount"].sum()
        ),
    )

    if num_high_priority > 0:

        avg_score = (
            high_priority["recovery_score"]
            .mean()
        )

        avg_score_text = f"{avg_score:.1f}"

    else:

        avg_score_text = "-"

    m3.metric(
        "Avg. Recovery Score (High Priority)",
        avg_score_text,
    )

    # ----------------------------------------------------------------------
    # High Priority Cases
    # ----------------------------------------------------------------------

    st.markdown(
        "### High-Priority Recovery Cases"
    )

    if num_high_priority > 0:

        st.dataframe(
            high_priority[
                [
                    "transaction_id",
                    "customer_name",
                    "amount",
                    "failure_reason",
                    "recovery_score",
                    "recommended_action",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No high-priority recovery cases found "
            "for the current filter selection."
        )

    # ----------------------------------------------------------------------
    # AI Recommendations Breakdown
    # ----------------------------------------------------------------------

    st.markdown(
        "### AI Recommendations Breakdown"
    )

    if len(failed_df) > 0:

        action_counts = (
            failed_df["recommended_action"]
            .value_counts()
            .reset_index()
        )

        action_counts.columns = [
            "recommended_action",
            "count",
        ]

        fig = px.bar(
            action_counts.sort_values(
                "count",
                ascending=True,
            ),
            x="count",
            y="recommended_action",
            orientation="h",
            title=(
                "Recommended Actions Across "
                "All Failed Transactions"
            ),
            color="count",
            color_continuous_scale="Purples",
        )

        fig.update_layout(
            yaxis_title="",
            xaxis_title="Number of transactions",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No failed transactions available "
            "for the current filter selection."
        )

    # ----------------------------------------------------------------------
    # Batch Message Generation
    # ----------------------------------------------------------------------

    st.markdown(
        "### Batch Message Generation"
    )

    st.caption(
        "Generate recovery messages for the top "
        "High-Priority cases in one click."
    )

    # ======================================================================
    # IMPORTANT SLIDER FIX
    #
    # Streamlit requires:
    #
    #     min_value < max_value
    #
    # Therefore:
    #
    # 0 cases -> no slider
    # 1 case  -> no slider
    # 2+      -> slider is safe
    # ======================================================================

    if num_high_priority == 0:

        st.warning(
            "There are no High-Priority cases available "
            "under the current filter selection."
        )

        top_n = 0

    elif num_high_priority == 1:

        st.info(
            "There is 1 High-Priority case available. "
            "The message generator will process this case."
        )

        top_n = 1

    else:

        max_cases = min(
            10,
            num_high_priority,
        )

        default_cases = min(
            3,
            max_cases,
        )

        top_n = st.slider(
            "How many top cases to generate messages for?",
            min_value=1,
            max_value=max_cases,
            value=default_cases,
        )

    # ----------------------------------------------------------------------
    # Generate messages
    # ----------------------------------------------------------------------

    if top_n > 0:

        if st.button(
            "Generate messages for top cases"
        ):

            top_cases = high_priority.head(
                top_n
            )

            for _, row in top_cases.iterrows():

                with st.spinner(
                    f"Generating message for "
                    f"{row['customer_name']}..."
                ):

                    result = generate_recovery_message(
                        customer_name=row["customer_name"],
                        amount=row["amount"],
                        failure_reason=row["failure_reason"],
                        action=row["recommended_action"],
                        currency=row["currency"],
                        segment=row["customer_segment"],
                    )

                with st.expander(
                    f"{row['customer_name']} — "
                    f"{row['transaction_id']} "
                    f"({format_inr(row['amount'])})"
                ):

                    st.write(
                        f"**Action:** "
                        f"{row['recommended_action']}"
                    )

                    st.info(
                        result["message"]
                    )

                    if result["mode"] == "llm":

                        st.caption(
                            "🧠 Generated by Gemini"
                        )

                    else:

                        st.caption(
                            "📋 Template fallback"
                        )

                        if result.get("error"):

                            with st.expander(
                                "Technical generation details"
                            ):

                                st.code(
                                    result["error"]
                                )


# ==========================================================================
# PAGE: ANALYTICS
# ==========================================================================

elif page == "📈 Analytics":

    st.title("Analytics")

    st.caption(
        "Deeper revenue recovery estimation and "
        "model performance."
    )

    metrics = compute_summary_metrics(
        filtered_df
    )

    # ----------------------------------------------------------------------
    # Revenue Recovery Estimation
    # ----------------------------------------------------------------------

    st.markdown(
        "### Revenue Recovery Estimation"
    )

    est_df = pd.DataFrame(
        {
            "Metric": [
                "Total Transaction Value",
                "Successful Revenue",
                "Failed Revenue",
                "Potential Recoverable Revenue",
                "High-Priority Recoverable Revenue",
                "Recovery Rate",
            ],
            "Value": [
                format_inr(
                    metrics["total_value"]
                ),
                format_inr(
                    metrics["successful_revenue"]
                ),
                format_inr(
                    metrics["failed_revenue"]
                ),
                format_inr(
                    metrics["potential_recoverable_revenue"]
                ),
                format_inr(
                    metrics["high_priority_recoverable_revenue"]
                ),
                f"{metrics['recovery_rate']}%",
            ],
        }
    )

    st.table(
        est_df
    )

    # ----------------------------------------------------------------------
    # Recovery Rate Trend
    # ----------------------------------------------------------------------

    st.markdown(
        "### Recovery Rate Trend (by day)"
    )

    daily = filtered_df.copy()

    if len(daily) > 0:

        daily["date"] = (
            daily["transaction_date"]
            .dt.date
        )

        daily_failed = (
            daily[
                daily["payment_status"] == "Failed"
            ]
            .groupby("date")["amount"]
            .sum()
        )

        daily_recoverable = (
            daily[
                daily["payment_status"] == "Failed"
            ]
            .assign(
                recoverable=lambda d:
                d["amount"]
                * (
                    d["recovery_score"]
                    .fillna(0)
                    / 100
                )
            )
            .groupby("date")["recoverable"]
            .sum()
        )

        trend = (
            pd.DataFrame(
                {
                    "Failed Revenue": daily_failed,
                    "Recoverable Revenue": daily_recoverable,
                }
            )
            .fillna(0)
            .reset_index()
        )

    else:

        trend = pd.DataFrame()

    if len(trend) > 0:

        fig = px.line(
            trend,
            x="date",
            y=[
                "Failed Revenue",
                "Recoverable Revenue",
            ],
            title=(
                "Failed vs Recoverable "
                "Revenue Over Time"
            ),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No data in the current filter range "
            "to plot a trend."
        )

    # ----------------------------------------------------------------------
    # ML Model Performance
    # ----------------------------------------------------------------------

    st.markdown(
        "### ML Model Performance"
    )

    if model_ready:

        try:

            model = RecoveryModel.load()

            importances = (
                model.feature_importances()
                .head(10)
            )

            if len(importances) > 0:

                fig = px.bar(
                    importances[::-1],
                    orientation="h",
                    title=(
                        "Top Feature Importances "
                        "(Recovery Likelihood Model)"
                    ),
                )

                fig.update_layout(
                    yaxis_title="",
                    xaxis_title="Importance",
                    showlegend=False,
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

            else:

                st.info(
                    "No feature importance data "
                    "is available for the model."
                )

            st.caption(
                "This RandomForest model was trained on "
                "historical failed transactions to predict "
                "the probability that a retry/follow-up will "
                "succeed. Run `python models/train_model.py` "
                "to retrain and see evaluation metrics "
                "(accuracy, precision, recall, ROC-AUC) "
                "in the terminal."
            )

        except Exception as exc:

            st.warning(
                f"Could not load model details: {exc}"
            )

    else:

        st.info(
            "Train the model with "
            "`python models/train_model.py` "
            "to see feature importance here."
        )


# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------

st.markdown("---")

st.caption(
    "⚠️ All transaction and customer data shown is "
    "synthetically generated for demonstration purposes only. "
    "This project is not officially affiliated with or connected "
    "to Razorpay's live payment systems."
)

