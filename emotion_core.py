"""Model + data helpers for the Streamlit app. Kept free of Streamlit so it can be unit-tested."""
import numpy as np
import pandas as pd

REQUIRED = ['start_s', 'transcript']
ALIASES = {'transcript': ['human_transcript', 'text']}       # accepted if `transcript` itself is absent


class InputError(ValueError):
    pass


def validate(df: pd.DataFrame):
    """Return (clean_df, notes). Raises InputError with a readable message if the CSV cannot be used."""
    notes = []
    if df is None or len(df) == 0:
        raise InputError('The file is empty: it has no rows.')
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    found = list(df.columns)
    missing = []
    for col in REQUIRED:
        if col in df.columns:
            continue
        alt = next((a for a in ALIASES.get(col, []) if a in df.columns), None)
        if alt:
            df[col] = df[alt]
            notes.append(f'No `{col}` column; using `{alt}` instead.')
        else:
            missing.append(col)
    if missing:
        raise InputError('Missing required column(s): ' + ', '.join(f'`{m}`' for m in missing) +
                         '. Found: ' + ', '.join(f'`{c}`' for c in found[:20]) +
                         '. The CSV needs at least `start_s` (seconds from the start of the episode) and `transcript`.')
    start = pd.to_numeric(df['start_s'], errors='coerce')
    bad = start.isna().sum()
    if bad == len(df):
        raise InputError('Column `start_s` contains no numbers. It must hold the clip start time in seconds.')
    if bad:
        notes.append(f'{bad} row(s) with a non-numeric `start_s` were dropped.')
    df['start_s'] = start
    df = df[start.notna()].copy()
    if (df['start_s'] < 0).any():
        raise InputError('Column `start_s` has negative values; it must be seconds from the start of the episode.')
    df['transcript'] = df['transcript'].fillna('').astype(str).str.strip()
    empty = (df['transcript'] == '').sum()
    if empty == len(df):
        raise InputError('Column `transcript` is empty in every row.')
    if empty:
        notes.append(f'{empty} clip(s) have no transcript; they are shown as "no text".')
    df = df.sort_values('start_s').reset_index(drop=True)
    return df, notes


def emotion_shares(pred: pd.DataFrame, classes, bin_min=5):
    """Share of each emotion in each `bin_min`-minute bin (long format, ready for plotting)."""
    d = pred[pred['emotion'] != 'no text'].copy()
    d['bin'] = (d['start_s'] // (60 * bin_min)).astype(int)
    ct = pd.crosstab(d['bin'], d['emotion']).reindex(columns=classes, fill_value=0)
    full = range(int(d['bin'].min()), int(d['bin'].max()) + 1) if len(d) else []
    ct = ct.reindex(full, fill_value=0)
    share = ct.div(ct.sum(1).replace(0, np.nan), axis=0)
    out = share.reset_index().melt(id_vars='bin', var_name='emotion', value_name='share')
    out['minute'] = out['bin'] * bin_min
    out['clips_in_bin'] = out['bin'].map(ct.sum(1))
    return out


def fmt_time(s):
    s = int(round(s))
    return f'{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}' if s >= 3600 else f'{s // 60:d}:{s % 60:02d}'


class EmotionModel:
    """Text encoder (XLM-R or multilingual MPNet) + the MLP head trained in the notebook."""

    def __init__(self, path):
        import torch, torch.nn as nn
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.cfg = ck['config']; self.classes = list(self.cfg['classes'])
        self.mu = ck['mu'].float(); self.sd = ck['sd'].float()
        d_in, h, p = self.mu.shape[0], self.cfg['hidden'], self.cfg['dropout']
        self.head = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(p), nn.Linear(h // 2, len(self.classes)))
        # notebook saved EmotionMLP.state_dict(): keys are 'net.0.weight', ...
        self.head.load_state_dict({k.replace('net.', '', 1): v for k, v in ck['state_dict'].items()})
        self.head.eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))
        if self.cfg['encoder_type'] == 'st':
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer(self.cfg['encoder_name'], device='cpu')
            self.st.max_seq_length = self.cfg['max_len']
        else:
            from transformers import AutoTokenizer, AutoModel
            self.tok = AutoTokenizer.from_pretrained(self.cfg['encoder_name'])
            self.enc = AutoModel.from_pretrained(self.cfg['encoder_name']).eval()

    def embed(self, texts):
        import torch
        texts = [t if t else ' ' for t in texts]
        if self.cfg['encoder_type'] == 'st':
            return torch.tensor(self.st.encode(texts, batch_size=len(texts), convert_to_numpy=True))
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.cfg['max_len'], return_tensors='pt')
        with torch.no_grad():
            h = self.enc(**enc).last_hidden_state
        if self.cfg['pooling'] == 'cls':
            return h[:, 0]
        m = enc['attention_mask'].unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def predict(self, texts, batch_size=16, progress=None):
        import torch
        out = []
        order = np.argsort([len(t) for t in texts])        # similar lengths together -> less padding, faster
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            x = self.embed([texts[j] for j in idx]).float()
            with torch.no_grad():
                p = torch.softmax(self.head((x - self.mu) / self.sd), -1).numpy()
            out.append((idx, p))
            if progress:
                progress(min(1.0, (i + len(idx)) / len(texts)))
        P = np.zeros((len(texts), len(self.classes)), np.float32)
        for idx, p in out:
            P[idx] = p
        return P
