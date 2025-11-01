Oracle EBS R12 — ML + RAG (Ollama + Chroma) Monitoring Demo
==========================================================

Quick start (Windows):

1. Unzip this project folder and open PowerShell in it.
2. Create and activate virtualenv:
   python -m venv venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\venv\Scripts\activate
3. Install dependencies:
   pip install -r requirements.txt
4. Install Ollama separately (optional but recommended for RAG):
   https://ollama.ai/download
   ollama pull llama3
   ollama pull nomic-embed-text
5. Train model (optional — Run from Streamlit sidebar too):
   python train_model.py
6. Run dashboard:
   streamlit run app_monitor.py

Notes:
- This project uses Chroma (chromadb) for vector storage (no FAISS).
- Query logs (if enabled) are saved to query_logs.csv in the project root.
