import asyncio
import base64
import os
import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="homelessai", page_icon="🐼", layout="wide")
st.title("🐼 homelessai")
st.caption("Ask ChatGPT, Claude, Gemini, and DeepSeek simultaneously in one place.")

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("OPENROUTER_API_KEY")
    except Exception:
        api_key = None

client = AsyncOpenAI(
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

# Initialize chat history in session state
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("⚙️ Settings")
    max_tokens = st.slider("Max tokens per model", min_value=100, max_value=4000, value=1000, step=100)
    selected_models = st.multiselect(
        "Models to query",
        options=list(MODELS.keys()),
        default=list(MODELS.keys()),
    )
    judge_model = st.selectbox(
        "Synthesizer (Judge) model",
        options=list(MODELS.keys()),
        index=0,  # Defaults to ChatGPT (gpt-4o-mini) to save credits
    )
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.history = []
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
    # Include previous turns as text context so follow-ups work seamlessly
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
        response = await client.chat.completions.create(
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


async def synthesize_answers(prompt_text: str, results: list, judge_name: str, max_tok: int):
    combined = "\n\n".join([f"### {name}\n{reply}" for name, reply in results])
    judge_prompt = (
        f"You are an expert editor and synthesizer. A user asked:\n\n"
        f'"{prompt_text}"\n\n'
        f"Here are the answers from multiple AI models:\n\n{combined}\n\n"
        "Combine the strongest points from all answers, fix any errors or contradictions, "
        "and produce one clear, accurate, well-structured best answer."
    )
    try:
        response = await client.chat.completions.create(
            model=MODELS[judge_name],
            messages=[{"role": "user", "content": judge_prompt}],
            max_tokens=max_tok,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"**[Synthesis Error]** {e}"


# --- Display Existing Chat History ---
for idx, turn in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.markdown(turn["prompt"])
        if turn.get("file_name"):
            st.caption(f"📎 Attached: {turn['file_name']}")

    with st.chat_message("assistant"):
        for name, reply in turn["results"]:
            with st.expander(f"🤖 {name}", expanded=(idx == len(st.session_state.history) - 1)):
                st.markdown(reply)

        if turn.get("synthesis"):
            with st.container(border=True):
                st.markdown(f"### ✨ Best Answer (Synthesized by {turn['judge']})")
                st.markdown(turn["synthesis"])
        else:
            if st.button("✨ Synthesize Best Answer", key=f"synth_{idx}"):
                with st.spinner(f"Combining answers using {judge_model}..."):
                    best = asyncio.run(
                        synthesize_answers(turn["prompt"], turn["results"], judge_model, max_tokens)
                    )
                st.session_state.history[idx]["synthesis"] = best
                st.session_state.history[idx]["judge"] = judge_model
                st.rerun()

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
        with st.spinner(f"Querying {len(selected_models)} AI models simultaneously..."):
            results = asyncio.run(
                ask_all(st.session_state.history, full_text, image_url, selected_models, max_tokens)
            )

        st.session_state.history.append({
            "prompt": prompt.strip() or f"Analyze attached file: {uploaded_file.name}",
            "file_name": uploaded_file.name if uploaded_file else None,
            "results": results,
            "synthesis": None,
            "judge": None,
        })
        st.rerun()
