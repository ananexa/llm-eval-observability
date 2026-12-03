import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from evaluator import (
    evaluate_with_llm_judge,
    get_available_models,
    run_inference_with_telemetry,
)

st.set_page_config(
    page_title="LLM Eval & Observability Studio",
    page_icon="📊",
    layout="wide",
)

if "eval_logs" not in st.session_state:
    st.session_state.eval_logs = []


@st.cache_data(ttl=600)
def load_models():
    return get_available_models()


AVAILABLE_MODELS = load_models()

st.title("📊 LLM Evaluation & Inference Observability Studio")
st.caption(
    "Measure real-time inference telemetry (TTFT, TPOT, Throughput) and evaluate RAG quality with LLM-as-a-Judge."
)

SAMPLE_CONTEXT = (
    "LangGraph is a library built by LangChain for building stateful, multi-actor applications with LLMs. "
    "Unlike standard DAGs (Directed Acyclic Graphs), LangGraph supports cyclic graphs, allowing agents to loop, "
    "reflect, and self-correct their outputs based on conditional edges and shared state."
)
SAMPLE_QUESTION = "What makes LangGraph different from standard DAGs?"

tab1, tab2, tab3 = st.tabs(
    ["🔍 Single Evaluation", "⚖️ A/B Model & Parameter Comparison",
        "📈 Observability Dashboard"]
)

# ================= TAB 1: Single Evaluation =================
with tab1:
    col_input, col_cfg = st.columns([2, 1])

    with col_input:
        context_input = st.text_area(
            "Retrieved Context (متن مرجع بازیابی‌شده)",
            value=SAMPLE_CONTEXT,
            height=130,
        )
        question_input = st.text_input(
            "User Question (سوال کاربر)",
            value=SAMPLE_QUESTION,
        )

    with col_cfg:
        selected_model = st.selectbox(
            "Target Model", AVAILABLE_MODELS, index=0)
        temp_val = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
        judge_model = st.selectbox(
            "Judge Model (داور کیفیت)",
            AVAILABLE_MODELS,
            index=0,
        )

    if st.button("🚀 Run Inference & Evaluate", type="primary", use_container_width=True):
        if not context_input.strip() or not question_input.strip():
            st.warning("لطفاً هم متن مرجع و هم سوال را وارد کنید.")
        else:
            with st.spinner("در حال اجرای مدل و اندازه‌گیری متریک‌های استنتاج..."):
                telemetry = run_inference_with_telemetry(
                    model_name=selected_model,
                    question=question_input,
                    context=context_input,
                    temperature=temp_val,
                )

            with st.spinner("در حال ارزیابی کیفیت پاسخ توسط داور هوشمند..."):
                quality = evaluate_with_llm_judge(
                    question=question_input,
                    context=context_input,
                    answer=telemetry["response"],
                    judge_model=judge_model,
                )

            log_entry = dict(telemetry)
            log_entry.update(quality)
            log_entry["question"] = question_input
            st.session_state.eval_logs.append(log_entry)

            st.subheader("🤖 Generated Response")
            st.info(telemetry["response"])

            st.subheader("⚡ Inference Telemetry")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("TTFT (First Token)", f"{telemetry['ttft_ms']} ms")
            m2.metric("TPOT (Per Token)", f"{telemetry['tpot_ms']} ms")
            m3.metric("Throughput", f"{telemetry['tokens_per_sec']} tok/s")
            m4.metric("Total Latency", f"{telemetry['total_latency_ms']} ms")

            st.subheader("🎯 LLM-as-a-Judge Quality Scores")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Overall Score",
                      f"{quality['overall_score'] * 100:.0f}%")
            q2.metric("Faithfulness", f"{quality['faithfulness']:.2f}")
            q3.metric("Answer Relevance", f"{quality['answer_relevance']:.2f}")
            q4.metric("Context Precision",
                      f"{quality['context_precision']:.2f}")
        if quality.get("hallucination_detected"):
            st.error(
                f"⚠️ Hallucination Detected! {quality.get('reasoning', '')}")
        else:
            st.success(f"✅ Grounded in Context: {quality.get('reasoning', '')}")

# ================= TAB 2: A/B Comparison =================
with tab2:
    st.markdown(
        "مقایسه هم‌زمان دو مدل یا دو تنظیم مختلف روی یک سوال و متن یکسان:")
    ab_context = st.text_area("Context for A/B Test",
                              value=SAMPLE_CONTEXT, height=100, key="ab_ctx")
    ab_question = st.text_input(
        "Question for A/B Test", value=SAMPLE_QUESTION, key="ab_q")

    second_idx = 1 if len(AVAILABLE_MODELS) > 1 else 0
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 🅰️ Variant A")
        model_a = st.selectbox("Model A", AVAILABLE_MODELS, index=0, key="ma")
        temp_a = st.slider("Temperature A", 0.0, 1.0, 0.1, 0.1, key="ta")

    with col_b:
        st.markdown("#### 🅱️ Variant B")
        model_b = st.selectbox("Model B", AVAILABLE_MODELS,
                               index=second_idx, key="mb")
        temp_b = st.slider("Temperature B", 0.0, 1.0, 0.7, 0.1, key="tb")

    if st.button("⚔️ Run A/B Benchmark", type="primary", use_container_width=True):
        with st.spinner("در حال اجرای بنچمارک A/B و داوری..."):
            res_a = run_inference_with_telemetry(
                model_a, ab_question, ab_context, temp_a)
            eval_a = evaluate_with_llm_judge(
                ab_question, ab_context, res_a["response"], judge_model=AVAILABLE_MODELS[0]
            )

            res_b = run_inference_with_telemetry(
                model_b, ab_question, ab_context, temp_b)
            eval_b = evaluate_with_llm_judge(
                ab_question, ab_context, res_b["response"], judge_model=AVAILABLE_MODELS[0]
            )

            log_a = dict(res_a)
            log_a.update(eval_a)
            log_a["question"] = ab_question
            st.session_state.eval_logs.append(log_a)

            log_b = dict(res_b)
            log_b.update(eval_b)
            log_b["question"] = ab_question
            st.session_state.eval_logs.append(log_b)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"### Variant A ({model_a} | T={temp_a})")
            st.write(res_a["response"])
            st.metric("TTFT / Latency",
                      f"{res_a['ttft_ms']} ms / {res_a['total_latency_ms']} ms")
            st.metric("Quality Score", f"{eval_a['overall_score'] * 100:.0f}%")

        with c2:
            st.markdown(f"### Variant B ({model_b} | T={temp_b})")
            st.write(res_b["response"])
            st.metric("TTFT / Latency",
                      f"{res_b['ttft_ms']} ms / {res_b['total_latency_ms']} ms")
            st.metric("Quality Score", f"{eval_b['overall_score'] * 100:.0f}%")

        categories = ["Faithfulness", "Answer Relevance", "Context Precision"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=[eval_a["faithfulness"], eval_a["answer_relevance"],
                    eval_a["context_precision"]],
                theta=categories,
                fill="toself",
                name=f"Variant A ({model_a})",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=[eval_b["faithfulness"], eval_b["answer_relevance"],
                    eval_b["context_precision"]],
                theta=categories,
                fill="toself",
                name=f"Variant B ({model_b})",
            )
        )
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Quality Radar Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

# ================= TAB 3: Observability Dashboard =================
with tab3:
    if not st.session_state.eval_logs:
        st.info("هنوز تستی اجرا نشده است. از تب‌های قبلی یک ارزیابی اجرا کنید تا نمودارها و لاگ‌ها نمایش داده شوند.")
    else:
        df = pd.DataFrame(st.session_state.eval_logs)
        df["run_id"] = [f"Run #{i + 1}" for i in range(len(df))]
        st.subheader("Latency & TTFT Across Runs")
        fig_lat = px.bar(
            df,
            x="run_id",
            y=["ttft_ms", "total_latency_ms"],
            barmode="group",
            color_discrete_sequence=["#00CC96", "#636EFA"],
            labels={"value": "Milliseconds (ms)", "run_id": "Evaluation Run"},
        )
        st.plotly_chart(fig_lat, use_container_width=True)

        st.subheader("📋 Execution & Evaluation Logs")
        display_cols = [
            "run_id",
            "model",
            "temperature",
            "ttft_ms",
            "tpot_ms",
            "tokens_per_sec",
            "faithfulness",
            "answer_relevance",
            "overall_score",
        ]
        st.dataframe(df[display_cols], use_container_width=True)
