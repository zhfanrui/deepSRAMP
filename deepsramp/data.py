"""Features and datasets.

Site tables have one row per (site group, isoform) with columns trans, pos, label, grp, seq, splice, cds, ...
(preprocess.sramp_dataset / inference). Sites are grouped by grp (<= utils.max_t isoforms, in table order); items
contain the real isoforms only and collate() concatenates them:
    ((x [N, 1001] uint8, emb [N, 1001, 12] float32, counts [B]), y [B, 1])
Neighbour-m6A features (9-11) come from the label-1 rows of the same transcript, excluding the site itself
(features 9/10: distance to the nearest other known m6A downstream / upstream, capped at `cap`).
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from . import utils

HALF, BIG = utils.half_length, 2147483647
L = 2 * HALF + 1
CODE = np.full(256, 4, np.int64)             # 'ATCGNZ' -> 0..5, anything else -> N (4)
for _i, _c in enumerate('ATCGNZ'):
    CODE[ord(_c)] = _i


def genseq(seq, k, w=HALF):
    """Sequence codes of the window k-w .. k+w ('Z' outside the transcript)."""
    s = 'Z' * max(0, w - k) + seq[max(k - w, 0):k + w + 1]
    s += 'Z' * (k + w + 1 - len(seq)) if k + w + 1 > len(seq) else ''
    return CODE[np.frombuffer(s.encode(), np.uint8)]


def structure_feats(length, splice, cds, k, w=HALF):
    """Features 0-8: relative position, CDS membership / distances, splice sites, exon length / index / distances."""
    splice = sorted(splice)
    idx = np.arange(k - w, k + w + 1)
    F = np.zeros((2 * w + 1, 9), np.float64)
    F[:, 0] = idx / length
    mn, mx = min(cds), max(cds)
    F[:, 1] = (mn <= idx) & (idx < mx)
    F[:, 2] = (idx - mn) / length; F[:, 3] = (idx - mx) / length
    F[:, 4] = np.isin(idx, splice)
    ne = len(splice) - 1
    for j in range(ne):
        l, r = splice[j], splice[j + 1]; cond = (l <= idx) & (idx < r)
        F[cond, 5] = (r - l) / length; F[cond, 6] = j / ne
        F[cond, 7] = (idx - l)[cond] / length; F[cond, 8] = (idx - r)[cond] / length
    return F.astype(np.float32)


def nbr_feats(pos_set, k, cap=400):
    """Feature 9 / 10 (centre only): distance to the nearest known m6A other than k downstream / upstream, capped
    at cap (no neighbour -> cap). Feature 11: known m6A positions (other than k) in the window."""
    S = set(pos_set) - {k}
    d = np.array(sorted(S | {BIG}), dtype=np.int64) - k; d[(d < 1) | (d > cap)] = cap
    d2 = k - np.array(sorted(S | {-BIG}), dtype=np.int64); d2[(d2 < 1) | (d2 > cap)] = cap
    f11 = np.isin(np.arange(k - HALF, k + HALF + 1), list(S))
    return np.float32(d.min()), np.float32(d2.min()), f11.astype(np.float32)


def genemb(seq, k, w, df, pos_label='m6a_pos', cap=400):
    """[2w+1, 12] float32 features of transcript row df (splice, cds, pos_label) at position k."""
    P = df[pos_label] if isinstance(df[pos_label], (set, frozenset, list)) else set()
    F = np.zeros((2 * w + 1, 12), np.float32)
    F[:, :9] = structure_feats(len(seq), df['splice'], df['cds'], k, w)
    F[w, 9], F[w, 10], F[:, 11] = nbr_feats(P, k, cap)
    return F


def _prep(df):
    """Per-transcript known m6A positions (label-1 rows) -> column m6a_pos."""
    tdf = df[['trans', 'pos', 'label']].groupby(['label', 'trans']).agg(set)
    pos = tdf.loc[1].rename(columns={'pos': 'm6a_pos'}) if 1 in tdf.index.get_level_values(0) else pd.DataFrame(columns=['m6a_pos'])
    neg = tdf.loc[0].rename(columns={'pos': 'm6a_neg'}) if 0 in tdf.index.get_level_values(0) else pd.DataFrame(columns=['m6a_neg'])
    tdf = pos.merge(neg, left_index=True, right_index=True, how='outer')
    return df.merge(tdf, left_on='trans', right_index=True)


class PackedDS(Dataset):
    """nonbr=True: no m6A labels at all (empty known-site sets) -- the setting for prediction without known sites."""
    def __init__(self, df, cap=400, nonbr=False):
        self.cap = cap
        d = _prep(df).reset_index(drop=True)
        self.rows = d[['trans', 'seq', 'pos', 'splice', 'cds', 'm6a_pos']].to_dict('records')
        for r in self.rows:
            r['m6a_pos'] = set() if nonbr or not isinstance(r['m6a_pos'], (set, frozenset)) else r['m6a_pos']
        g = d[['grp', 'label']].copy(); g['ridx'] = np.arange(len(d))
        g = g.groupby('grp').agg(list)
        self.grp, self.members, self.labels = g.index, g['ridx'].tolist(), g['label'].tolist()

    def __len__(self):
        return len(self.members)

    def _struct(self, r, row):
        k = int(row['pos'])
        return genseq(row['seq'], k).astype(np.uint8), structure_feats(len(row['seq']), row['splice'], row['cds'], k)

    def __getitem__(self, idx):
        mem = self.members[idx][:utils.max_t]; n = len(mem)
        x = np.empty((n, L), np.uint8); e = np.zeros((n, L, 12), np.float32)
        for t, r in enumerate(mem):
            row = self.rows[r]; k = int(row['pos'])
            x[t], e[t, :, :9] = self._struct(r, row)
            e[t, HALF, 9], e[t, HALF, 10], e[t, :, 11] = nbr_feats(row['m6a_pos'], k, self.cap)
        return torch.from_numpy(x), torch.from_numpy(e), torch.tensor([self.labels[idx][-1]], dtype=torch.float)


def _cache_paths(prefix):
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    return Path(f'{prefix}_seq.npy'), Path(f'{prefix}_emb09.npy'), Path(f'{prefix}_rows.pkl')


def _cache_work(args):
    i, row = args; k = int(row['pos'])
    return i, genseq(row['seq'], k).astype(np.int8), structure_feats(len(row['seq']), row['splice'], row['cds'], k)


def build_cache(df, prefix, workers=8):
    """Precompute sequence codes + features 0-8 (label independent) of every isoform row into numpy memmaps."""
    ds = PackedDS(df); n = len(ds.rows); ps, pe, pr = _cache_paths(prefix)
    S = np.lib.format.open_memmap(ps, mode='w+', dtype=np.int8, shape=(n, L))
    E = np.lib.format.open_memmap(pe, mode='w+', dtype=np.float32, shape=(n, L, 9))
    with Pool(workers) as pool:
        for i, s, e in pool.imap_unordered(_cache_work, enumerate(ds.rows), chunksize=256):
            S[i] = s; E[i] = e
    S.flush(); E.flush()
    utils.save([(r['trans'], int(r['pos'])) for r in ds.rows], pr)


class CachedPackedDS(PackedDS):
    """PackedDS reading sequence codes and features 0-8 from build_cache(); features 9-11 computed per item."""
    def __init__(self, df, prefix, **kw):
        super().__init__(df, **kw)
        self.ps, self.pe, pr = _cache_paths(prefix)
        keys = utils.load(pr)
        assert len(keys) == len(self.rows) and all((r['trans'], int(r['pos'])) == k for r, k in zip(self.rows, keys)), 'cache/row mismatch'
        self.S = self.E = None

    def _struct(self, r, row):
        if self.S is None:
            self.S = np.load(self.ps, mmap_mode='r'); self.E = np.load(self.pe, mmap_mode='r')
        return self.S[r], self.E[r]


def df2ds_multi(df, return_grp=False, cap=400, nonbr=False):
    ds = PackedDS(df, cap=cap, nonbr=nonbr)
    return (ds, ds.grp) if return_grp else ds


def collate(batch):
    xs, es, ys = zip(*batch)
    counts = torch.tensor([len(x) for x in xs], dtype=torch.long)
    return (torch.cat(xs), torch.cat(es), counts), torch.stack(ys)


def ds2dl(ds, drop_last=False, num_workers=0, shuffle=True, batch_size=128):
    return DataLoader(ds, shuffle=shuffle, batch_size=batch_size, drop_last=drop_last, num_workers=num_workers,
                      collate_fn=collate, pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
