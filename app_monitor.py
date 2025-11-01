import os
import streamlit as st
import pandas as pd
from utils import load_data, feature_engineer, load_model
from rag_engine_chroma import build_chroma_from_texts, load_chroma, get_ollama_qa

st.set_page_config(layout='wide', page_title='EBS Monitor (ML + RAG Ollama Chroma)')
st.title('Oracle EBS R12 — Workflow Monitoring (ML + RAG Ollama + Chroma)')

DATA_PATH = os.path.join('data','sample_ebs_requests.xlsx')
MODEL_PATH = os.path.join('model','xgb_ebs_longrun.pkl')

st.sidebar.header('Options')
build_index = st.sidebar.button('Build RAG index (Chroma embeddings)')
run_train = st.sidebar.button('Train ML model (XGBoost)')
view_logs = st.sidebar.button('View RAG query logs')

# Load data
df = load_data(DATA_PATH)
st.subheader('Recent Requests (sample)')
st.dataframe(df.sort_values('submit_time', ascending=False).head(20))

# ML section
st.header('ML: Long-run prediction')
if run_train:
    with st.spinner('Training model...'):
        import train_model
        st.success('Training complete.')

if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    X, y = feature_engineer(df)
    probs = model.predict_proba(X)[:,1]
    df['pred_long_prob'] = probs
    st.subheader('Top predicted long-running requests')
    st.dataframe(df[['request_id','program','run_minutes','pred_long_prob']].sort_values('pred_long_prob', ascending=False).head(20))
else:
    st.info('No model found. Train model using the sidebar button.')

# RAG section
st.header('RAG: Log search (Ollama + Chroma)')
with open(os.path.join('data','sample_workflow_logs.txt'), 'r', encoding='utf-8') as f:
    texts = [line.strip() for line in f.readlines() if line.strip()]

db = None
if build_index:
    with st.spinner('Building Chroma index...'):
        db = build_chroma_from_texts(texts, persist_path='chroma_db')
        st.success('Index built.')
elif os.path.exists('chroma_db') and os.listdir('chroma_db'):
    with st.spinner('Loading existing Chroma index...'):
        try:
            db = load_chroma('chroma_db')
            st.success('Index loaded.')
        except Exception as e:
            st.error('Failed to load Chroma DB: ' + str(e))
            db = None

if db is not None:
    qa = get_ollama_qa(db)
    query = st.text_input('Ask questions about logs (e.g., "Show WF Mailer errors"):')
    if query:
        with st.spinner('Searching...'):
            try:
                res = qa({'query': query})
                answer = res.get('result') or res.get('answer')
            except Exception:
                answer = qa.run(query)
                res = {}
            st.markdown('### Answer')
            st.write(answer)
            if isinstance(res, dict) and res.get('source_documents'):
                st.markdown('### Sources')
                for d in res['source_documents']:
                    st.write(d.metadata.get('source', 'unknown'))
else:
    st.info('No Chroma index available. Click "Build RAG index (Chroma embeddings)".')

# Optional: view query logs
LOG_FILE = 'query_logs.csv'
if view_logs:
    if os.path.exists(LOG_FILE):
        logs = pd.read_csv(LOG_FILE, names=['timestamp','query','response'])
        st.subheader('RAG Query Logs')
        st.dataframe(logs.tail(50))
    else:
        st.info('No query logs yet.')
