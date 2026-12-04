import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, models

st.set_page_config(page_title='Urdu Podcast Emotion Analyzer')
st.title('Urdu Podcast Emotion Analyzer')
st.write('Upload a transcribed podcast episode as a CSV with the columns **start_s** and **transcript**.')

class MLP(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)

@st.cache_resource
def load_models():
    word = models.Transformer('intfloat/multilingual-e5-base', max_seq_length=256)
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode='mean')
    encoder = SentenceTransformer(modules=[word, pool], device='cpu')

    saved = torch.load('model.pt', map_location='cpu')
    clf = MLP(768, len(saved['classes']))
    clf.load_state_dict(saved['state_dict'])
    clf.eval()
    return encoder, clf, saved


uploaded = st.file_uploader('Choose a CSV file', type='csv')

if uploaded is not None:
    df = pd.read_csv(uploaded)

    missing = [c for c in ['start_s', 'transcript'] if c not in df.columns]
    if missing:
        st.error(f'Missing column(s): {", ".join(missing)}. The CSV must have the columns start_s and transcript.')
        st.stop()

    df['start_s'] = pd.to_numeric(df['start_s'], errors='coerce')
    df = df.dropna(subset=['start_s']).sort_values('start_s').reset_index(drop=True)

    with st.spinner('Loading the model (only the first time)...'):
        encoder, clf, saved = load_models()
    classes = saved['classes']

    texts = ['query: ' + str(t) for t in df['transcript']]
    bar = st.progress(0.0, text='Predicting emotions...')
    embs = []
    for i in range(0, len(texts), 16):
        embs.append(encoder.encode(texts[i:i + 16]))
        done = min(i + 16, len(texts))
        bar.progress(done / len(texts), text=f'Predicting emotions... {done}/{len(texts)} clips')
    bar.empty()

    X = np.vstack(embs)
    X = (X - saved['mean'].numpy()) / saved['scale'].numpy()
    with torch.no_grad():
        pred = clf(torch.tensor(X, dtype=torch.float32)).argmax(dim=1).numpy()
    df['predicted_emotion'] = np.array(classes)[pred]

    st.subheader('Predicted emotion for every clip')
    st.dataframe(df[['start_s', 'transcript', 'predicted_emotion']])
    st.download_button('Download predictions as CSV',
                       df.to_csv(index=False).encode('utf-8-sig'),
                       file_name='predictions.csv', mime='text/csv')
    st.subheader('Emotion trend over the podcast (share per 5-minute bin)')
    df['minute_bin'] = (df['start_s'] // 300).astype(int) * 5
    share = pd.crosstab(df['minute_bin'], df['predicted_emotion'], normalize='index')
    fig, ax = plt.subplots(figsize=(10, 4))
    share.plot(ax=ax, marker='o')
    ax.set_xlabel('minute'); ax.set_ylabel('share of clips')
    ax.legend(fontsize=7, ncol=3)
    st.pyplot(fig)

    st.subheader('Per-clip emotion timeline')
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.scatter(df['start_s'] / 60, [classes.index(e) for e in df['predicted_emotion']], s=15)
    ax2.set_yticks(range(len(classes))); ax2.set_yticklabels(classes)
    ax2.set_xlabel('minute')
    st.pyplot(fig2)
