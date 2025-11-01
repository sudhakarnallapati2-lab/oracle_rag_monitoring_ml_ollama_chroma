Write-Host "Starting setup for Oracle RAG (Chroma) demo..."

if (!(Test-Path "venv")) {
    Write-Host "Creating virtualenv..."
    python -m venv venv
}

Write-Host "Activating venv..."
& .\venv\Scripts\Activate.ps1

Write-Host "Installing requirements..."
pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Note: please ensure Ollama is installed separately from https://ollama.ai/download"
Write-Host "If you want to use Ollama, run: ollama pull llama3 && ollama pull nomic-embed-text"

Write-Host "Training ML model..."
python train_model.py

Write-Host "Launching Streamlit..."
streamlit run app_monitor.py
