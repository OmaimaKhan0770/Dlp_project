# Urdu podcast emotion tracker (Streamlit)

Upload a transcribed podcast episode as CSV (`start_s` = clip start in seconds, `transcript` = Urdu text, one row per
clip, as in the project CSVs). The app predicts one of 12 emotions per clip and shows

* a downloadable table of per-clip predictions (with class probabilities),
* the share of each emotion per 5-minute bin (bin size adjustable),
* a per-clip emotion timeline.

Missing or malformed columns produce a clear error message. `human_transcript` is accepted in place of `transcript`.

## What is in this repository
Only code and trained weights (no project data, audio or labels — `.gitignore` blocks CSV/audio files):

```
app.py               Streamlit UI
emotion_core.py      CSV validation, encoder + MLP head, 5-minute binning
model/emotion_model.pt  MLP weights + standardisation statistics + config  (exported by the notebook, section 9)
model/config.json    encoder name, pooling, class list, held-out score
requirements.txt     CPU-only torch
```
The text encoder (`xlm-roberta-base` or `paraphrase-multilingual-mpnet-base-v2`, whichever the notebook selected) is
downloaded from Hugging Face on first start and cached with `st.cache_resource`, so the model is loaded once.

## Deploy on Streamlit Community Cloud (free CPU)
1. Run the notebook to the end; copy `phase2_out/streamlit_app/model/*` into `model/` here.
2. Push this folder to a **public** GitHub repo (`emotion_model.pt` is ≈2 MB, fine for git).
3. share.streamlit.io → *New app* → pick the repo, main file `app.py`, Python 3.11 or 3.12 → *Deploy*.
4. Test with `demo_test_episode.csv` from the notebook output (a held-out test episode, **do not commit it**), and
   take the screenshot for the report.

Speed: ≈150 clips take roughly 15–40 s on the free CPU (length-bucketed batches of 16).

## Alternative: run from Colab with a free tunnel
```
!pip -q install streamlit
!streamlit run app.py --server.port 8501 &>/content/log.txt &
!npx --yes localtunnel --port 8501
```
(open the printed URL; the tunnel password is the Colab VM's public IP: `!curl ipv4.icanhazip.com`).
