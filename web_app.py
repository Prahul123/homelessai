import asyncio
import base64
import json
import os
import re
import urllib.parse
import uuid
from pathlib import Path
import fitz  # PyMuPDF
import requests
import streamlit as st
from dotenv import load_dotenv
from fpdf import FPDF
from openai import AsyncOpenAI, OpenAI
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="homelessai", page_icon="🐼", layout="wide")
st.title("🐼 homelessai")
st.caption("Ask ChatGPT, Claude, Gemini, and DeepSeek simultaneously — synthesize answers, attach related pictures on request, edit PDFs, and generate AI images.")


def get_secret(name: str) -> str | None:
    val = os.getenv(name)
    if not val:
        try:
            val = st.secrets.get(name)
        except Exception:
            val = None
    return val.strip() if isinstance(val, str) else val


api_key = get_secret("OPENROUTER_API_KEY")
pollinations_key = get_secret("POLLINATIONS_API_KEY")

async_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)
sync_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

MODELS = {
    "ChatGPT": "openai/gpt-4o-mini",
    "Claude": "anthropic/claude-haiku-5.5",
    "Gemini": "~google/gemini-helium-latest",
    "DeepSeek": "deepseek/deepseek-chat",
}

VISION_MODELS = {"ChatGPT", "Claude", "Gemini"}

PIC_KEYWORDS = {
    "pic", "pics", "picture", "pictures",
    "image", "images", "photo", "photos",
    "diagram", "diagrams", "visual", "visuals",
}

MODES = {
    "General": "Combine the strongest points from all answers, fix any errors or contradictions, and produce one clear, accurate, well-structured best answer.",
    "Strict Coder": "Produce clean, production-ready, bug-free code with minimal fluff. Fix any bugs found across the model answers and briefly note key edge cases or fixes.",
    "Exam Tutor": "Explain step-by-step in simple, clear language suitable for exam preparation. Highlight key definitions, formulas, or takeaways clearly.",
    "Short & Direct": "Give the single most accurate answer in as few words as possible. No filler, no long intros—just the direct answer.",
}

CHATS_FILE = Path("chats_history.json")


def load_chats() -> dict:
    if CHATS_FILE.exists():
        try:
            data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass
    first_id = str(uuid.uuid4())
    return {first_id: {"title": "New Chat", "history": []}}


def save_chats(chats: dict):
    try:
        CHATS_FILE.write_text(json.dumps(chats, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def text_to_pdf_bytes(title: str, text: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    safe_title = title.encode("latin-1", "replace").decode("latin-1")
    pdf.cell(0, 10, safe_title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    safe_text = (text or "").replace("\t", "    ").encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 7, safe_text)
    return bytes(pdf.output())


def export_chat_markdown(chat_data: dict, include_individual: bool) -> str:
    lines = [f"# {chat_data['title']}", ""]
    for idx, turn in enumerate(chat_data["history"], start=1):
        lines.append(f"## Turn {idx}")
        lines.append(f"**You:** {turn['prompt']}")
        if turn.get("file_name"):
            lines.append(f"*Attached:* `{turn['file_name']}`")
        lines.append("")
        lines.append(f"### Synthesized Best Answer ({turn.get('judge', 'Judge')} — {turn.get('mode', 'General')})")
        lines.append(turn.get("synthesis", ""))
        lines.append("")
        if include_individual:
            lines.append("### Individual Model Answers")
            for name, reply in turn.get("results", []):
                lines.append(f"#### {name}")
                lines.append(reply)
                lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def get_related_images(user_prompt: str, llm_client: OpenAI, model_id: str) -> list[dict]:
    try:
        res = llm_client.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": (
                    "Give 2 short Wikipedia article titles that best visually illustrate this topic "
                    "(comma-separated, no extra text). Example: Giant panda, Bamboo.\n\n"
                    f"Topic: {user_prompt}"
                ),
            }],
            max_tokens=30,
        )
        raw_terms = res.choices[0].message.content or ""
        terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
    except Exception:
        terms = [user_prompt[:60]]

    headers = {"User-Agent": "homelessai/1.0"}
    images = []
    seen_urls = set()
