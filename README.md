# 🐼 Panda AI — Multi-LLM Comparison Tool

A lightweight web app that lets you send a single prompt to **ChatGPT, Claude, Gemini, and DeepSeek** simultaneously and compare their responses in clean, full-width stacked rows.

**Live App:** https://pandamutiaitool.streamlit.app

## ✨ Features
- **Parallel Responses:** Sends your prompt to all selected AI models at the same time using Python `asyncio`.
- **Clean 4-Row Layout:** Displays each model's response in its own full-width row for easy reading (great for code, math, and long explanations).
- **Single API Key:** Powered by [OpenRouter](https://openrouter.ai/) so you don't need separate integrations for each provider.
- **Adjustable Token Limit:** Built-in sidebar slider to control `max_tokens` per model and manage credit usage.
- **Model Toggle:** Pick which models to query from the sidebar.

## 🛠️ Tech Stack
- **Python**
- **Streamlit** (Web UI)
- **OpenAI Python SDK** (`AsyncOpenAI` pointed at OpenRouter)
- **python-dotenv** (Local environment variable management)

## 🚀 Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
   cd YOUR_REPO_NAME
