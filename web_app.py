import asyncio
import os
import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load your OPENROUTER_API_KEY from .env
load_dotenv()

st.set_page_config(page_title="Multi-AI Comparator", page_icon="🤖", layout="wide")

st.title("🤖 Multi-AI Comparison Tool")
st.caption("Ask ChatGPT, Claude, Gemini, and DeepSeek simultaneously in one place.")

# Initialize OpenRouter client
api_key = os.getenv("OPENROUTER_API_KEY") or st.secrets.get("OPENROUTER_API_KEY")

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

# Keep the exact working model IDs from your app.py
MODELS = {
    "ChatGPT": "openai/gpt-4o-mini",
    "Claude": "anthropic/claude-haiku-5.5",
    "Gemini": "~google/gemini-helium-latest",
    "DeepSeek": "deepseek/deepseek-chat",
}

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Settings")
    max_tokens = st.slider("Max tokens per model", min_value=100, max_value=4000, value=1000, step=100)
    selected_models = st.multiselect(
        "Models to query",
        options=list(MODELS.keys()),
        default=list(MODELS.keys()),
    )
    if not os.getenv("OPENROUTER_API_KEY"):
        st.error("OPENROUTER_API_KEY not found in .env!")

async def ask_model(name: str, model_id: str, prompt: str, max_tok: int):
    try:
        response = await client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tok,
        )
        return name, response.choices[0].message.content
    except Exception as e:
        return name, f"**[Error]** {e}"

async def ask_all(prompt: str, names: list[str], max_tok: int):
    tasks = [ask_model(name, MODELS[name], prompt, max_tok) for name in names]
    return await asyncio.gather(*tasks)

# Main prompt input
prompt = st.text_area("Ask all AIs:", placeholder="e.g., Explain recursion in 2 simple sentences...", height=100)

if st.button("🚀 Ask All Models", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt first.")
    elif not selected_models:
        st.warning("Select at least one model in the sidebar.")
    else:
        with st.spinner(f"Querying {len(selected_models)} AI models simultaneously..."):
            results = asyncio.run(ask_all(prompt, selected_models, max_tokens))

        # Display in a 2-column grid
        col1, col2 = st.columns(2)
        # Display in 4 full-width collapsible rows
        for name, reply in results:
            with st.expander(f"🤖 {name}", expanded=True):
                st.markdown(reply)
