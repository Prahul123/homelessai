import asyncio
import base64
import json
import os
import uuid
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from pypdf import PdfReader
from fpdf import FPDF

load_dotenv()

st.set_page_config(page_title="homelessai", page_icon="🐼", layout="wide")
st.title("🐼 homelessai")
st.caption("Ask ChatGPT, Claude, Gemini, and DeepSeek simultaneously — get one synthesized best answer.")

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("OPENROUTER_API_KEY")
    except Exception:
        api_key = None

# Async client for parallel model queries + Sync client for live streaming synthesis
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

def text_to_pdf_bytes(title: str, text: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, title.encode("latin-1", "replace").decode("latin-1"), ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    safe_text = text.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 7, safe_text)
    return bytes(pdf.output())
# --- Multi-Chat State Setup (Backed by JSON file) ---
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in st.session_state.chats:
    st.session_state.active_chat_id = next(iter(reversed(st.session_state.chats)))


def create_new_chat():
    new_id = str(uuid.uuid4())
    st.session_state.chats[new_id] = {"title": "New Chat", "history": []}
    st.session_state.active_chat_id = new_id
    save_chats(st.session_state.chats)


active_id = st.session_state.active_chat_id
current_chat = st.session_state.chats[active_id]

# --- Sidebar: New Chat, Past Chats, Export, Settings ---
with st.sidebar:
    if st.button("➕ New Chat", type="primary", use_container_width=True):
        create_new_chat()
        st.rerun()

    st.subheader("💬 Past Chats")
    for chat_id in reversed(list(st.session_state.chats.keys())):
        chat_data = st.session_state.chats[chat_id]
        label = f"● {chat_data['title']}" if chat_id == active_id else chat_data["title"]
        if st.button(label, key=f"chat_{chat_id}", use_container_width=True):
            st.session_state.active_chat_id = chat_id
            st.rerun()

    st.divider()
    st.header("⚙️ Settings")
    mode = st.selectbox("Response mode", options=list(MODES.keys()), index=0)
    show_all = st.checkbox("Show all 4 AI answers", value=False)
    max_tokens = st.slider("Max tokens per model", min_value=100, max_value=4000, value=1000, step=100)
    selected_models = st.multiselect(
        "Models to query",
        options=list(MODELS.keys()),
        default=list(MODELS.keys()),
    )
    judge_model = st.selectbox(
        "Synthesizer (Judge) model",
        options=list(MODELS.keys()),
        index=0,
    )

    # Export current chat as Markdown
    if current_chat["history"]:
        md_export = export_chat_markdown(current_chat, include_individual=show_all)
        safe_name = "".join(c if c.isalnum() or c in "-_ " else "" for c in current_chat["title"]).strip() or "chat"
        st.download_button(
            label="📥 Download Chat (.md)",
            data=md_export,
            file_name=f"{safe_name.replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.button("🗑️ Delete Current Chat", use_container_width=True):
        if len(st.session_state.chats) > 1:
            del st.session_state.chats[active_id]
            st.session_state.active_chat_id = next(iter(reversed(st.session_state.chats)))
        else:
            st.session_state.chats[active_id] = {"title": "New Chat", "history": []}
        save_chats(st.session_state.chats)
        st.rerun()

    if not api_key:
        st.error("OPENROUTER_API_KEY not found in .env or Streamlit Secrets!")


def build_payload(prompt_text: str, file_obj):
    image_data_url = None
    extra_text = ""

    if file_obj is not None:
        if file_obj.type.startswith("image/"):
            b64 = base64.b64encode(file_obj.getvalue()).decode("utf-8")
            image_data_url = f"data:{file_obj.type};base64,{b64}"
        elif file_obj.type == "application/pdf":
            reader = PdfReader(file_obj)
            pages = [page.extract_text() or "" for page in reader.pages]
            extra_text = "\n\n--- Attached PDF ---\n" + "\n".join(pages)
        else:
            extra_text = (
                f"\n\n--- Attached file: {file_obj.name} ---\n"
                + file_obj.getvalue().decode("utf-8", errors="ignore")
            )

    full_text = (prompt_text + extra_text).strip()
    return full_text, image_data_url


def build_messages_for_model(name: str, history: list, current_text: str, image_url: str | None):
    messages = []
    for turn in history:
        messages.append({"role": "user", "content": turn["prompt"]})
        prev_replies = dict(turn["results"])
        if name in prev_replies:
            messages.append({"role": "assistant", "content": prev_replies[name]})

    if image_url and name in VISION_MODELS:
        current_content = [
            {"type": "text", "text": current_text or "Describe and analyze this image."},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    else:
        current_content = current_text

    messages.append({"role": "user", "content": current_content})
    return messages


async def ask_model(name: str, model_id: str, history: list, text: str, image_url: str | None, max_tok: int):
    try:
        if image_url and name not in VISION_MODELS:
            return name, "*(This model does not support image inputs. Ask a text question or upload a PDF/text file.)*"

        messages = build_messages_for_model(name, history, text, image_url)
        response = await async_client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_tokens=max_tok,
        )
        return name, response.choices[0].message.content
    except Exception as e:
        return name, f"**[Error]** {e}"


async def ask_all(history: list, text: str, image_url: str | None, names: list[str], max_tok: int):
    tasks = [ask_model(name, MODELS[name], history, text, image_url, max_tok) for name in names]
    return await asyncio.gather(*tasks)


# --- Display Active Chat History ---
for idx, turn in enumerate(current_chat["history"]):
    with st.chat_message("user"):
        st.markdown(turn["prompt"])
        if turn.get("file_name"):
            st.caption(f"📎 Attached: {turn['file_name']}")

    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown(f"### ✨ Synthesized Best Answer *(Judge: {turn['judge']} • Mode: {turn.get('mode', 'General')})*")
            st.markdown(turn["synthesis"])

        if show_all:
            st.caption("Individual model answers:")
            for name, reply in turn["results"]:
                with st.expander(f"🤖 {name}", expanded=(idx == len(current_chat["history"]) - 1)):
                    st.markdown(reply)

st.divider()

# --- New Prompt & File Uploader ---
prompt = st.text_area(
    "Ask all AIs (supports follow-up questions):",
    placeholder="e.g., Explain recursion in 2 simple sentences...",
    height=100,
)
uploaded_file = st.file_uploader(
    "Upload an image or file (optional)",
    type=["png", "jpg", "jpeg", "webp", "txt", "py", "md", "csv", "pdf"],
)

if uploaded_file and uploaded_file.type.startswith("image/"):
    st.image(uploaded_file, width=250)

if st.button("🚀 Ask All Models", type="primary"):
    if not prompt.strip() and uploaded_file is None:
        st.warning("Please enter a prompt or upload an image/file.")
    elif not selected_models:
        st.warning("Select at least one model in the sidebar.")
    elif not api_key:
        st.error("Add your OPENROUTER_API_KEY first.")
    else:
        full_text, image_url = build_payload(prompt, uploaded_file)
        display_prompt = prompt.strip() or f"Analyze: {uploaded_file.name}"

        with st.chat_message("user"):
            st.markdown(display_prompt)
            if uploaded_file:
                st.caption(f"📎 Attached: {uploaded_file.name}")

        with st.spinner(f"Querying {len(selected_models)} models in parallel..."):
            results = asyncio.run(
                ask_all(current_chat["history"], full_text, image_url, selected_models, max_tokens)
            )

        combined = "\n\n".join([f"### {name}\n{reply}" for name, reply in results])
        judge_prompt = (
            f"You are an expert editor and synthesizer. A user asked:\n\n"
            f'"{full_text}"\n\n'
            f"Here are the answers from multiple AI models:\n\n{combined}\n\n"
            f"Instructions ({mode} mode): {MODES[mode]}"
        )

        # Stream the synthesized best answer word-by-word
        with st.chat_message("assistant"):
            with st.container(border=True):
                st.markdown(f"### ✨ Synthesized Best Answer *(Judge: {judge_model} • Mode: {mode})*")
                try:
                    stream = sync_client.chat.completions.create(
                        model=MODELS[judge_model],
                        messages=[{"role": "user", "content": judge_prompt}],
                        max_tokens=max_tokens,
                        stream=True,
                    )
                    best_answer = st.write_stream(stream)
                except Exception as e:
                    best_answer = f"**[Synthesis Error]** {e}"
                    st.markdown(best_answer)

            if show_all:
                st.caption("Individual model answers:")
                for name, reply in results:
                    with st.expander(f"🤖 {name}", expanded=True):
                        st.markdown(reply)

        # Auto-title new chats and persist to chats_history.json
        if not current_chat["history"]:
            words = display_prompt.split()
            short_title = " ".join(words[:5])
            current_chat["title"] = short_title + ("..." if len(words) > 5 else "")

        current_chat["history"].append({
            "prompt": display_prompt,
            "file_name": uploaded_file.name if uploaded_file else None,
            "results": results,
            "synthesis": best_answer,
            "judge": judge_model,
            "mode": mode,
        })
        save_chats(st.session_state.chats)
        st.rerun()
