# 🐼 homelessai — Multi-LLM Comparison Tool

A lightweight web app that lets you send a single prompt to **ChatGPT, Claude, Gemini, and DeepSeek** simultaneously and compare their responses in clean, full-width collapsible rows.

**Live App:** https://homelessai.streamlit.app/

## ✨ Features
- **Parallel Responses:** Sends your prompt to all selected AI models at the same time using Python `asyncio`.
- **Clean 4-Row Collapsible Layout:** Displays each model's response in its own full-width expandable section for easy reading (great for code, math, and long explanations).
- **Single API Key:** Powered by [OpenRouter](https://openrouter.ai/) so you don't need separate integrations for each provider.
- **Adjustable Token Limit:** Built-in sidebar slider to control `max_tokens` per model (`100–4000`) and manage credit usage.
- **Model Toggle:** Pick which models to query from the sidebar.

## 🤖 Models Included
- **ChatGPT:** `openai/gpt-4o-mini`
- **Claude:** `anthropic/claude-haiku-5.5`
- **Gemini:** `~google/gemini-helium-latest`
- **DeepSeek:** `deepseek/deepseek-chat`

## 🛠️ Tech Stack
- **Python**
- **Streamlit** (Web UI)
- **OpenAI Python SDK** (`AsyncOpenAI` pointed at OpenRouter)
- **python-dotenv** (Local environment variable management)

## 🚀 Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/pandaai.git](https://github.com/YOUR_USERNAME/pandaai.git)
   cd pandaai
