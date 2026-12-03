import json
import os
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY در فایل .env پیدا نشد!")
    return Groq(api_key=api_key)


def run_inference_with_telemetry(
    model_name: str,
    question: str,
    context: str,
    temperature: float = 0.2,
    max_tokens: int = 512,
) -> dict:
    """اجرای مدل با اندازه‌گیری دقیق متریک‌های سرعت استنتاج (TTFT, TPOT, TPS)."""
    client = get_groq_client()

    system_prompt = (
        "You are a precise AI assistant. Answer the user's question strictly using "
        "the provided Context. If the answer is not in the context, state that clearly. "
        "Respond in the same language as the user's question."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"

    start_time = time.perf_counter()
    first_token_time = None
    chunks = []

    stream = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            chunks.append(delta)

    end_time = time.perf_counter()
    full_response = "".join(chunks)

    # محاسبه متریک‌های زمانی
    total_latency_ms = (end_time - start_time) * 1000
    ttft_ms = (
        (first_token_time - start_time) * 1000
        if first_token_time
        else total_latency_ms
    )

    # تخمین تعداد توکن‌های تولیدشده (بر اساس قطعات استریم‌شده)
    generated_tokens = max(len(chunks), 1)
    generation_time_ms = max(total_latency_ms - ttft_ms, 1.0)
    tpot_ms = generation_time_ms / generated_tokens
    tokens_per_sec = generated_tokens / (total_latency_ms / 1000)

    return {
        "model": model_name,
        "temperature": temperature,
        "response": full_response,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "token_count": generated_tokens,
    }


def evaluate_with_llm_judge(
    question: str,
    context: str,
    answer: str,
    judge_model: str = "llama-3.3-70b-versatile",
) -> dict:
    """ارزیابی کیفیت پاسخ با الگوی LLM-as-a-Judge و خروجی JSON."""
    client = get_groq_client()

    judge_prompt = f"""
You are an impartial AI Evaluation Judge. Evaluate the generated Answer against the Question and Context.
Score each metric strictly from 0.0 to 1.0 (where 1.0 is perfect):

1. faithfulness: Does the answer rely ONLY on the provided context without hallucinating external facts?
2. answer_relevance: Does the answer directly, clearly, and completely address the user's question?
3. context_precision: How useful and relevant is the provided context for answering this specific question?

Return ONLY a valid JSON object with this exact schema:
{{
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "context_precision": 0.0,
  "hallucination_detected": false,
  "reasoning": "A concise 1-2 sentence explanation of the scores."
}}

Question: {question}
Context: {context}
Answer: {answer}
"""

    completion = client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    raw_json = completion.choices[0].message.content
    scores = json.loads(raw_json)

    # محاسبه میانگین کل امتیاز کیفیت
    avg_score = round(
        (
            scores.get("faithfulness", 0)
            + scores.get("answer_relevance", 0)
            + scores.get("context_precision", 0)
        )
        / 3,
        2,
    )
    scores["overall_score"] = avg_score
    return scores


def get_available_models() -> list[str]:
    """دریافت خودکار لیست مدل‌های چت فعال از حساب Groq."""
    client = get_groq_client()
    models = client.models.list().data
    chat_models = [
        m.id for m in models
        if "whisper" not in m.id.lower() and "guard" not in m.id.lower()
    ]
    return sorted(chat_models) if chat_models else ["llama-3.1-8b-instant"]
