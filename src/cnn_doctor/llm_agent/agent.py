import os
import time
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .prompts import SYSTEM_PROMPT, build_diagnosis_prompt
from .schemas import DiagnosisReport

load_dotenv()

FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-pro"]


def get_llm(model: str = "gemini-3.5-flash-lite", max_retries: int = 3) -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")
    return ChatGoogleGenerativeAI(model=model, max_retries=max_retries)


def diagnose_model(
    report: dict,
    model: str = "gemini-3.5-flash-lite",
    feedback: dict | None = None,
) -> DiagnosisReport:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_diagnosis_prompt(report, feedback=feedback)),
    ]
    candidates = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_err = None
    for candidate in candidates:
        try:
            llm = get_llm(model=candidate, max_retries=3).with_structured_output(DiagnosisReport)
            return llm.invoke(messages)
        except Exception as exc:
            last_err = exc
            time.sleep(2)
    raise last_err
