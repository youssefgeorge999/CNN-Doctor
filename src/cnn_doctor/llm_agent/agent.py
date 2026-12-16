"""Gemini-powered Diagnosis Agent using LangChain structured output."""
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .prompts import SYSTEM_PROMPT, build_diagnosis_prompt
from .schemas import DiagnosisReport

load_dotenv()


def get_llm(model: str = "gemini-3.5-flash", temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Initialize Gemini chat model via LangChain using GOOGLE_API_KEY from .env."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")
    return ChatGoogleGenerativeAI(model=model, temperature=temperature)


def diagnose_model(report: dict, model: str = "gemini-3.5-flash") -> DiagnosisReport:
    """Run Gemini with structured output on a diagnostic report dict."""
    llm = get_llm(model=model, temperature=0.0).with_structured_output(DiagnosisReport)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_diagnosis_prompt(report)),
    ]
    return llm.invoke(messages)