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

# Which models accept image inputs
VISION_MODELS = {"ChatGPT", "Claude", "Gemini"}

with st.sidebar:
    st.header("⚙️ Settings")
    max_tokens = st.slider("Max tokens per model", min_value=100, max_value=4000, value=1000, step=100)
    selected_models = st.multiselect(
        "Models to query",
        options=list(MODELS.keys()),
        default=list(MODELS.keys()),
    )
    if not api_key:
        st.error("OPENROUTER_API_KEY not found in .env or Streamlit Secrets!")

# Prompt + File/Image uploader
prompt = st.text_area("Ask all AIs:", placeholder="e.g., Explain this image or summarize this file...", height=100)
uploaded_file = st.file_uploader(
    "Upload an image or file (optional)",
    type=["png", "jpg", "jpeg", "webp", "txt", "py", "md", "csv", "pdf"],
)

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

async def ask_model(name: str, model_id: str, text: str, image_url: str | None, max_tok: int):
    try:
        if image_url:
            if name not in VISION_MODELS:
                return name, "*(This model does not support image inputs. Ask a text question or upload a PDF/text file.)*"
            content = [
                {"type": "text", "text": text or "Describe and analyze this image."},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        else:
            content = text

        response = await client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tok,
        )
        return name, response.choices[0].message.content
    except Exception as e:
        return name, f"**[Error]** {e}"

async def ask_all(text: str, image_url: str | None, names: list[str], max_tok: int):
    tasks = [ask_model(name, MODELS[name], text, image_url, max_tok) for name in names]
    return await asyncio.gather(*tasks)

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
            results = asyncio.run(ask_all(full_text, image_url, selected_models, max_tokens))

        for name, reply in results:
            with st.expander(f"🤖 {name}", expanded=True):
                st.markdown(reply)
