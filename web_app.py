import asyncio
import base64
import json
import os
import re
import urllib.parse
import uuid
import fitz  # PyMuPDF
import requests
import streamlit as st
from dotenv import load_dotenv
from fpdf import FPDF
from openai import AsyncOpenAI, OpenAI
from pypdf import PdfReader
from supabase import create_client, Client

load_dotenv()

st.set_page_config(page_title="homelessai", page_icon="🐼", layout="wide")


@st.cache_resource
def get_supabase() -> Client:
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )


supabase = get_supabase()


def delete_session(session_id: str):
    supabase.table("chats").delete().eq("session_id", session_id).execute()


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


def load_chats() -> dict:
    try:
        res = (
            supabase.table("chats")
            .select("session_id, content")
            .eq("role", "session_json")
            .order("created_at", desc=False)
            .execute()
        )
        chats = {}
        for row in res.data:
            chats[row["session_id"]] = json.loads(row["content"])
        if chats:
            return chats
    except Exception as e:
        st.warning(f"Could not load chats from Supabase: {e}")

    first_id = str(uuid.uuid4())
    return {first_id: {"title": "New Chat", "history": []}}


def save_chats(chats: dict):
    try:
        for session_id, chat_data in chats.items():
            # Skip empty "New Chat" sessions so the table stays clean
            if not chat_data.get("history"):
                continue
            payload = json.dumps(chat_data, ensure_ascii=False)
            existing = (
                supabase.table("chats")
                .select("id")
                .eq("session_id", session_id)
                .eq("role", "session_json")
                .execute()
            )
            if existing.data:
                supabase.table("chats").update({
                    "content": payload,
                }).eq("id", existing.data[0]["id"]).execute()
            else:
                supabase.table("chats").insert({
                    "session_id": session_id,
                    "role": "session_json",
                    "content": payload,
                    "model": "homelessai",
                }).execute()
    except Exception as e:
        st.error(f"Could not save chats to Supabase: {e}")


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

    for term in terms[:2]:
        try:
            s_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": term,
                    "srlimit": 1,
                    "format": "json",
                },
                headers=headers,
                timeout=10,
            )
            hits = s_resp.json().get("query", {}).get("search", [])
            if not hits:
                continue
            title = hits[0]["title"]

            i_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": title,
                    "prop": "pageimages",
                    "piprop": "thumbnail",
                    "pithumbsize": 600,
                    "redirects": 1,
                    "format": "json",
                    "formatversion": 2,
                },
                headers=headers,
                timeout=10,
            )
            pages = i_resp.json().get("query", {}).get("pages", [])
            if pages and "thumbnail" in pages[0]:
                url = pages[0]["thumbnail"]["source"]
                if url not in seen_urls:
                    seen_urls.add(url)
                    images.append({"caption": title, "url": url})
        except Exception:
            continue
    return images


def apply_pdf_edits(pdf_bytes: bytes, instructions: str, llm_client: OpenAI, model_id: str) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        preview = "\n".join([f"--- Page {i + 1} ---\n{page.get_text()}" for i, page in enumerate(doc)])
        edit_prompt = f"""
You are a PDF editing assistant using PyMuPDF (fitz).
Here is the current PDF text:
{preview[:8000]}

User instructions: {instructions}

Write ONLY valid Python code (no markdown fences) that edits the already-open `fitz.Document` variable named `doc` in place.
Examples of what you can do:
- Search & replace text by finding rects (`page.search_for(old)`), redacting (`page.add_redact_annot(rect, fill=(1,1,1))`, `page.apply_redactions()`), and inserting new text (`page.insert_text(rect.bl, new_text, fontsize=11)`).
- Delete pages (`doc.delete_page(index)`).
- Add headers, notes, or highlights.
Do NOT call `doc.save()` or `fitz.open()`.
"""
        res = llm_client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": edit_prompt}],
            max_tokens=1500,
        )
        code = (res.choices[0].message.content or "").strip()
        code = re.sub(r"^```(?:python|py)?\s*", "", code, flags=re.IGNORECASE)
        code = re.sub(r"\s*```$", "", code).strip()

        exec(code, {"fitz": fitz, "doc": doc})
        return doc.tobytes()
    finally:
        doc.close()


# --- Multi-Chat State Setup ---
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in st.session_state.chats:
    st.session_state.active_chat_id = next(iter(reversed(st.session_state.chats)))
if "last_edited_pdf" not in st.session_state:
    st.session_state.last_edited_pdf = None


def create_new_chat():
    new_id = str(uuid.uuid4())
    st.session_state.chats[new_id] = {"title": "New Chat", "history": []}
    st.session_state.active_chat_id = new_id
    save_chats(st.session_state.chats)


active_id = st.session_state.active_chat_id
current_chat = st.session_state.chats[active_id]

# --- Sidebar ---
with st.sidebar:
    if st.button("➕ New Chat", type="primary", width="stretch"):
        create_new_chat()
        st.rerun()

    st.subheader("💬 Past Chats")
    for chat_id in reversed(list(st.session_state.chats.keys())):
        chat_data = st.session_state.chats[chat_id]
        label = f"● {chat_data['title']}" if chat_id == active_id else chat_data["title"]
        if st.button(label, key=f"chat_{chat_id}", width="stretch"):
            st.session_state.active_chat_id = chat_id
            st.rerun()

    st.divider()
    st.header("⚙️ Settings")
    mode = st.selectbox("Response mode", options=list(MODES.keys()), index=0)
    include_pics = st.checkbox("Always attach related pictures (Free)", value=False)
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

    if current_chat["history"]:
        md_export = export_chat_markdown(current_chat, include_individual=show_all)
        safe_name = "".join(c if c.isalnum() or c in "-_ " else "" for c in current_chat["title"]).strip() or "chat"
        st.download_button(
            label="📥 Download Chat (.md)",
            data=md_export,
            file_name=f"{safe_name.replace(' ', '_')}.md",
            mime="text/markdown",
            width="stretch",
        )

    if st.button("🗑️ Delete Current Chat", width="stretch"):
        try:
            delete_session(active_id)
        except Exception:
            pass
        if len(st.session_state.chats) > 1:
            del st.session_state.chats[active_id]
            st.session_state.active_chat_id = next(iter(reversed(st.session_state.chats)))
        else:
            st.session_state.chats[active_id] = {"title": "New Chat", "history": []}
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
        prev_replies = dict(turn.get("results", []))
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
        return name, response.choices[0].message.content or ""
    except Exception as e:
        return name, f"**[Error]** {e}"


async def ask_all(history: list, text: str, image_url: str | None, names: list[str], max_tok: int):
    tasks = [ask_model(name, MODELS[name], history, text, image_url, max_tok) for name in names]
    return await asyncio.gather(*tasks)


# --- Tabs: Multi-AI Chat & PDF | AI Image Generator ---
tab_chat, tab_image = st.tabs(["💬 Multi-AI Chat & PDF Editor", "🎨 AI Image Generator"])

with tab_chat:
    for idx, turn in enumerate(current_chat["history"]):
        with st.chat_message("user"):
            st.markdown(turn["prompt"])
            if turn.get("file_name"):
                st.caption(f"📎 Attached: {turn['file_name']}")

        with st.chat_message("assistant"):
            with st.container(border=True):
                st.markdown(f"### ✨ Synthesized Best Answer *(Judge: {turn['judge']} • Mode: {turn.get('mode', 'General')})*")
                st.markdown(turn.get("synthesis", ""))

                if turn.get("images"):
                    cols = st.columns(len(turn["images"]))
                    for col, img in zip(cols, turn["images"]):
                        with col:
                            st.image(img["url"], caption=img["caption"], width="stretch")

                pdf_bytes = text_to_pdf_bytes(current_chat["title"], turn.get("synthesis", ""))
                st.download_button(
                    label="📄 Download Answer as PDF",
                    data=pdf_bytes,
                    file_name="homelessai_answer.pdf",
                    mime="application/pdf",
                    key=f"pdf_dl_{active_id}_{idx}",
                )

            if show_all:
                st.caption("Individual model answers:")
                for name, reply in turn.get("results", []):
                    with st.expander(f"🤖 {name}", expanded=(idx == len(current_chat["history"]) - 1)):
                        st.markdown(reply)

    st.divider()

    prompt = st.text_area(
        "Ask all AIs (add 'with pics' for related photos, or give PDF edit instructions):",
        placeholder="e.g., Explain giant pandas with pics — OR upload a PDF and say 'Replace 2025 with 2026'",
        height=100,
    )
    uploaded_file = st.file_uploader(
        "Upload an image or file (optional)",
        type=["png", "jpg", "jpeg", "webp", "txt", "py", "md", "csv", "pdf"],
    )

    if uploaded_file and uploaded_file.type.startswith("image/"):
        st.image(uploaded_file, width=250)

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        ask_clicked = st.button("🚀 Ask All Models", type="primary", width="stretch")
    with col_btn2:
        edit_pdf_clicked = st.button(
            "✏️ Edit Uploaded PDF In-Place",
            width="stretch",
            disabled=(uploaded_file is None or uploaded_file.type != "application/pdf"),
        )

    if edit_pdf_clicked:
        if not prompt.strip():
            st.warning("Type your PDF edit instructions first (e.g., 'Replace X with Y').")
        elif not api_key:
            st.error("Add your OPENROUTER_API_KEY first.")
        else:
            with st.spinner(f"Applying PDF edits using {judge_model} + PyMuPDF..."):
                try:
                    edited_bytes = apply_pdf_edits(
                        uploaded_file.getvalue(),
                        prompt.strip(),
                        sync_client,
                        MODELS[judge_model],
                    )
                    st.session_state.last_edited_pdf = {
                        "name": f"edited_{uploaded_file.name}",
                        "bytes": edited_bytes,
                    }
                    st.success("PDF edited successfully!")
                except Exception as e:
                    st.session_state.last_edited_pdf = None
                    st.error(f"PDF edit failed: {e}")

    if st.session_state.last_edited_pdf:
        st.download_button(
            label=f"📥 Download {st.session_state.last_edited_pdf['name']}",
            data=st.session_state.last_edited_pdf["bytes"],
            file_name=st.session_state.last_edited_pdf["name"],
            mime="application/pdf",
            key="edited_pdf_dl",
        )

    if ask_clicked:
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
                        best_answer = st.write_stream(stream) or ""
                    except Exception as e:
                        best_answer = f"**[Synthesis Error]** {e}"
                        st.markdown(best_answer)

                    prompt_words = set(re.findall(r"\b[a-z]+\b", display_prompt.lower()))
                    uploading_image = bool(uploaded_file and uploaded_file.type.startswith("image/"))
                    asked_for_pics = bool(prompt_words & PIC_KEYWORDS) and not uploading_image

                    related_imgs = []
                    if include_pics or asked_for_pics:
                        with st.spinner("Finding related pictures..."):
                            related_imgs = get_related_images(display_prompt, sync_client, MODELS[judge_model])
                        if related_imgs:
                            cols = st.columns(len(related_imgs))
                            for col, img in zip(cols, related_imgs):
                                with col:
                                    st.image(img["url"], caption=img["caption"], width="stretch")

                if show_all:
                    st.caption("Individual model answers:")
                    for name, reply in results:
                        with st.expander(f"🤖 {name}", expanded=True):
                            st.markdown(reply)

            if not current_chat["history"]:
                words = display_prompt.split()
                short_title = " ".join(words[:5])
                current_chat["title"] = short_title + ("..." if len(words) > 5 else "")

            current_chat["history"].append({
                "prompt": display_prompt,
                "file_name": uploaded_file.name if uploaded_file else None,
                "results": results,
                "synthesis": best_answer,
                "images": related_imgs,
                "judge": judge_model,
                "mode": mode,
            })
            save_chats(st.session_state.chats)
            st.rerun()

with tab_image:
    st.subheader("🎨 AI Image Generator")
    st.caption("Powered by Pollinations AI (`gen.pollinations.ai`) using your `POLLINATIONS_API_KEY`.")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        img_model = st.selectbox(
            "Image model",
            options=[
                "black-forest-labs/flux.1-schnell",
                "flux",
            ],
            index=0,
        )
    with col2:
        aspect = st.selectbox(
            "Aspect ratio",
            options=["Square (1024x1024)", "Landscape (1280x720)", "Portrait (720x1280)"],
            index=0,
        )
    with col3:
        enhance_prompt = st.checkbox("Auto-enhance prompt", value=True)

    size_map = {
        "Square (1024x1024)": (1024, 1024),
        "Landscape (1280x720)": (1280, 720),
        "Portrait (720x1280)": (720, 1280),
    }
    width, height = size_map[aspect]

    img_prompt = st.text_area(
        "Describe the image you want to create:",
        placeholder="e.g., A futuristic cyberpunk street in India at night, rain reflections, ultra-detailed",
        height=100,
    )

    if st.button("✨ Generate Image", type="primary"):
        if not img_prompt.strip():
            st.warning("Enter an image description first.")
        elif not pollinations_key:
            st.error("Add `POLLINATIONS_API_KEY` to Streamlit Cloud Settings → Secrets.")
        else:
            final_prompt = img_prompt.strip()

            if enhance_prompt and api_key:
                with st.spinner("Enhancing prompt..."):
                    try:
                        enh = sync_client.chat.completions.create(
                            model="openai/gpt-4o-mini",
                            messages=[{
                                "role": "user",
                                "content": (
                                    "Rewrite this into one vivid, detailed image-generation prompt "
                                    "(lighting, composition, style, details) under 60 words. "
                                    "Output ONLY the prompt, nothing else:\n\n"
                                    f"{final_prompt}"
                                ),
                            }],
                            max_tokens=120,
                        )
                        enhanced = (enh.choices[0].message.content or "").strip()
                        if enhanced:
                            final_prompt = enhanced
                    except Exception:
                        pass

            with st.spinner("Generating your image..."):
                try:
                    encoded = urllib.parse.quote(final_prompt, safe="")
                    url = f"https://gen.pollinations.ai/image/{encoded}".strip()
                    resp = requests.get(
                        url,
                        params={
                            "model": img_model,
                            "width": width,
                            "height": height,
                        },
                        headers={"Authorization": f"Bearer {pollinations_key}"},
                        timeout=90,
                    )
                    if resp.ok and resp.headers.get("content-type", "").startswith("image/"):
                        st.image(resp.content, width="stretch")
                        if enhance_prompt:
                            st.caption(f"**Prompt used:** {final_prompt}")
                        st.download_button(
                            label="📥 Download Image",
                            data=resp.content,
                            file_name="homelessai_image.png",
                            mime="image/png",
                            key="gen_img_dl",
                        )
                    else:
                        st.error(f"Pollinations {resp.status_code}: {resp.text[:300]}")
                except Exception as e:
                    st.error(f"Image error: {e}")
