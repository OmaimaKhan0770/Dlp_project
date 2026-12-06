import io, os, time
import altair as alt
import pandas as pd
import streamlit as st
from emotion_core import EmotionModel, InputError, validate, emotion_shares, fmt_time

import glob
_found = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '**', 'emotion_model.pt'), recursive=True)
MODEL_PATH = _found[0] if _found else 'emotion_model.pt'
COLORS = {'neutral': '#a3a3a3', 'anger': '#257de0', 'happy': '#f47230', 'hopeful': '#00b894', 'sad': '#f2a600',
          'sarcastic': '#ee7fac', 'contempt': '#008a17', 'excited': '#6a4ce2', 'surprise': '#ec4647',
          'sympathetic': '#1757ac', 'disgust': '#9c5b00', 'fear': '#7a1d6b'}

st.set_page_config(page_title='Urdu podcast emotion tracker', layout='wide')
st.title('Emotions over a podcast episode')
st.caption('Upload a transcribed Urdu podcast episode (CSV with `start_s` in seconds and `transcript`). '
           'Every clip is classified into one of 12 emotions; the app then shows how the emotions develop over the episode.')


@st.cache_resource(show_spinner='Loading the text encoder and emotion model (first run only)...')
def load_model():
    return EmotionModel(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error('Model file `model/emotion_model.pt` not found. Copy it from the notebook output folder.')
    st.stop()
model = load_model()
classes = model.classes
with st.sidebar:
    st.header('Model')
    st.write(f"Encoder: `{model.cfg['encoder_name']}` ({model.cfg['pooling']} pooling)")
    st.write('Classifier: 2-layer MLP (PyTorch)')
    if 'test_macro_f1' in model.cfg:
        st.write(f"Held-out macro-F1 (12 classes): **{model.cfg['test_macro_f1']:.3f}**")
    bin_min = st.slider('Trend bin size (minutes)', 1, 15, 5)
    st.caption('Predictions come from text only, so emotions carried mostly by tone of voice can be missed.')

up = st.file_uploader('Episode CSV', type=['csv'])
if up is None:
    st.info('Waiting for a CSV. Required columns: `start_s`, `transcript`.')
    st.stop()

raw = up.getvalue()
try:
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding='cp1256')
    df, notes = validate(df)
except InputError as e:
    st.error(f'**Cannot use this file.** {e}')
    st.stop()
except Exception as e:
    st.error(f'**Could not read the file as CSV.** {e}')
    st.stop()
for n in notes:
    st.warning(n)

if st.session_state.get('key') != (up.name, len(raw)):
    texts = df['transcript'].tolist()
    bar = st.progress(0.0, text=f'Classifying {len(texts)} clips...')
    t0 = time.time()
    P = model.predict(texts, progress=lambda f: bar.progress(f, text=f'Classifying clips... {int(f * 100)}%'))
    bar.progress(1.0, text=f'Done: {len(texts)} clips in {time.time() - t0:.1f} s')
    st.session_state.update(key=(up.name, len(raw)), P=P)
P = st.session_state['P']

pred = pd.DataFrame({'start_s': df['start_s'], 'time': df['start_s'].map(fmt_time),
                     'emotion': [classes[i] for i in P.argmax(1)], 'confidence': P.max(1).round(3),
                     'transcript': df['transcript']})
pred.loc[pred.transcript == '', ['emotion', 'confidence']] = ['no text', 0.0]
for j, c in enumerate(classes):
    pred[f'p_{c}'] = P[:, j].round(4)

c1, c2, c3 = st.columns(3)
c1.metric('Clips', len(pred))
c2.metric('Episode length', fmt_time(pred.start_s.max()))
nn = pred[~pred.emotion.isin(['neutral', 'no text'])]
c3.metric('Most frequent non-neutral emotion', nn.emotion.mode().iat[0] if len(nn) else '—')

st.subheader(f'Emotion trend (share of clips per {bin_min}-minute bin)')
sh = emotion_shares(pred, classes, bin_min)
present = [c for c in classes if (pred.emotion == c).any()]
show_neutral = st.checkbox('Include neutral', value=False)
sel = [c for c in present if show_neutral or c != 'neutral']
scale = alt.Scale(domain=classes, range=[COLORS[c] for c in classes])
trend = alt.Chart(sh[sh.emotion.isin(sel)]).mark_line(point=alt.OverlayMarkDef(size=30), strokeWidth=2).encode(
    x=alt.X('minute:Q', title='minutes into episode'),
    y=alt.Y('share:Q', title='share of clips', axis=alt.Axis(format='%')),
    color=alt.Color('emotion:N', scale=scale, sort=classes),
    tooltip=['minute', 'emotion', alt.Tooltip('share:Q', format='.0%'), 'clips_in_bin']).properties(height=320)
st.altair_chart(trend, use_container_width=True)

st.subheader('Per-clip emotion timeline')
tl = pred[pred.emotion != 'no text'].assign(minute=lambda d: d.start_s / 60, excerpt=lambda d: d.transcript.str[:120])
timeline = alt.Chart(tl).mark_tick(thickness=3, size=18).encode(
    x=alt.X('minute:Q', title='minutes into episode'),
    y=alt.Y('emotion:N', sort=classes, title=None),
    color=alt.Color('emotion:N', scale=scale, legend=None),
    opacity=alt.Opacity('confidence:Q', scale=alt.Scale(range=[0.35, 1]), legend=None),
    tooltip=['time', 'emotion', alt.Tooltip('confidence:Q', format='.2f'), 'excerpt']).properties(height=330)
st.altair_chart(timeline, use_container_width=True)

st.subheader('Predictions')
st.dataframe(pred[['time', 'emotion', 'confidence', 'transcript']], use_container_width=True, height=380)
st.download_button('Download predictions (CSV)', pred.to_csv(index=False).encode('utf-8-sig'),
                   file_name=os.path.splitext(up.name)[0] + '_emotions.csv', mime='text/csv')
