# 📊 LLM Evaluation & Inference Observability Studio

An interactive LLM Evaluation & Inference Telemetry Dashboard built with Python, Streamlit, Groq API, and Plotly. This tool enables AI engineers to measure real-time inference latency metrics and evaluate Retrieval-Augmented Generation (RAG) outputs using an automated LLM-as-a-Judge pipeline.

![Demo Preview](demo.png?v=2)

---

## ✨ Key Features

- ⚡ Real-Time Inference Telemetry:
  - Measures TTFT (Time to First Token) in milliseconds using token streaming.
  - Calculates TPOT (Time Per Output Token), Total Latency, and Throughput (Tokens/sec).
- 🎯 Automated LLM-as-a-Judge Evaluation:
  - Scores responses (0.0 to 1.0) using structured JSON outputs across three industry-standard RAG metrics:
    - Faithfulness: Detects hallucinations by verifying whether the answer is strictly grounded in the retrieved context.
    - Answer Relevance: Evaluates how directly and completely the response addresses the user's query.
    - Context Precision: Assesses the relevance of the retrieved context to the question.
- ⚖️ A/B Model & Parameter Benchmarking:
  - Side-by-side comparison of different LLMs (e.g., llama-3.3-70b-versatile vs. llama-3.1-8b-instant) or decoding parameters (Temperature) with interactive Plotly Radar Charts.
- 📈 Observability & Execution Logs:
  - Tracks historical runs across sessions with grouped latency bar charts and structured evaluation logs.

---

## 🛠️ Tech Stack

- UI & Visualization: Streamlit, Plotly, Pandas
- LLM Inference & Judge Engine: Groq Cloud API (llama-3.3-70b-versatile, llama-3.1-8b-instant)
- Language: Python 3.10+

---

## 🚀 Getting Started

### 1. Clone the Repository
git clone https://github.com/ananexa/llm-eval-observability.git
cd llm-eval-observability