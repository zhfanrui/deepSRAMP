"""Prediction for arbitrary transcript sequences.

1. search : minimap2 (mappy, preset asm20) against the mature-transcript database -> best primary hit
            (reference transcript); a hit on the '-' strand reverse-complements the query.
2. align  : edlib infix alignment of the shorter sequence inside the longer one + terminal gaps -> gapped
            reference / query strings (column coordinates, as in the original muscle-based pipeline).
3. sites  : DRACH sites of the reference carried over to the query, plus query-only DRACH sites; each site is also
            placed on every isoform of the gene; known m6A sites of the database are the neighbour labels.
4. score  : MultiSRAMP (packed forward).
Database: <db>.df (transcript table, original deepSRAMP format), <db>.fa and <db>.asm20.mmi are built on first use.
"""
from pathlib import Path

import edlib
import mappy
import numpy as np
import pandas as pd
import torch

from . import utils
from .preprocess import DRACH_PAT, get_drach, get_genome_pos, get_mature_pos
from .data import df2ds_multi, ds2dl
from .model import load_model
from .train import pred_loop

COMP = str.maketrans('ACGTN', 'TGCAN')


class TranscriptDB:
    def __init__(self, db, preset='asm20'):
        self.sdf = utils.load(f'{db}.df')
        fa, mmi = Path(f'{db}.fa'), Path(f'{db}.{preset}.mmi')
        if not fa.exists():
            with open(fa, 'w') as f:
                for t, s in zip(self.sdf.index, self.sdf.seq): f.write(f'>{t}\n{s}\n')
        self.al = mappy.Aligner(str(mmi), preset=preset) if mmi.exists() else \
            mappy.Aligner(str(fa), preset=preset, fn_idx_out=str(mmi))
        if not self.al: raise RuntimeError(f'cannot load / build minimap2 index for {db}')

    def search(self, seq):
        """(reference transcript id, strand) of the best primary hit, or (None, None)."""
        hits = [h for h in self.al.map(seq) if h.is_primary]
        if not hits: return None, None
        h = max(hits, key=lambda h: h.mlen)
        return h.ctg, h.strand


def align(ref, que):
    """Gapped (ref, query) strings: infix alignment of the shorter sequence in the longer one (edit distance has no
    affine gaps, so a global alignment would scatter a short query), unaligned ends of the longer one as terminal gaps."""
    short_is_que = len(que) <= len(ref)
    a, b = (que, ref) if short_is_que else (ref, que)
    r = edlib.align(a, b, mode='HW', task='path')
    s0, e0 = r['locations'][0]
    n = edlib.getNiceAlignment(r, a, b)
    a_aln = '-' * s0 + n['query_aligned'] + '-' * (len(b) - e0 - 1)
    b_aln = b[:s0] + n['target_aligned'] + b[e0 + 1:]
    return (b_aln, a_aln) if short_is_que else (a_aln, b_aln)


def ref2que(refseq):
    """reference position -> alignment column."""
    d, shift = {}, 0
    for i in range(len(refseq)):
        if refseq[i] == '-':
            shift -= 1
        d[i + shift] = i
    d[1 + i + shift] = i + 1
    return d


def map_query(fa, name, db):
    """Site table of one query sequence (rows: query + all isoforms of the reference gene); empty if no hit."""
    sdf = db.sdf
    ref, strand = db.search(fa)
    if ref is None: return pd.DataFrame()
    if strand == -1: fa = fa[::-1].translate(COMP)
    refseq, queseq = align(sdf.loc[ref].seq, fa)
    d = ref2que(refseq)

    refsdf = sdf.loc[ref].copy()
    refsdf['pos'] = list(get_drach(refsdf.seq, DRACH_PAT))
    refsdf['posgrp'] = [(get_genome_pos(i, refsdf)) for i in refsdf['pos']]
    for i in ['splice', 'cds', 'pos']:
        refsdf[i] = list(d.get(i) for i in refsdf[i])
    refsdf['length'] = d.get(refsdf['length'])
    refsdf['refseq'] = refseq
    refsdf['seq'] = queseq
    refsdf.name = f'{name} to {ref}'
    refsdf['quepos'] = list(get_drach(refsdf.seq, DRACH_PAT))

    evaldf = []
    for i, genome_pos in zip(refsdf.pos, refsdf.posgrp):
        if i in refsdf.quepos:
            grp = refsdf[0] + refsdf[6] + str(genome_pos)
            label = (grp in utils.notnaor(refsdf.grp, [])) * 1
            evaldf += [(refsdf.name, i, grp, label)]

            gene_trans = sdf[sdf.id == refsdf.id]
            for j in gene_trans.itertuples():
                trans_pos = get_mature_pos(genome_pos, j)
                if trans_pos != -1:
                    evaldf += [(j.Index, trans_pos, grp, label)]

    for i in refsdf.quepos:
        if i not in refsdf.pos:
            evaldf += [(refsdf.name, i, f'new_{i}', 0)]

    evaldf = pd.DataFrame(evaldf, columns=['trans', 'pos', 'grp', 'label'])
    evaldf = evaldf.merge(pd.concat([sdf, pd.DataFrame(refsdf).T])[['cds', 'splice', 'length', 'min', 'max', 'seq', 'refseq']], left_on='trans', right_index=True, how='left')
    return evaldf


def read_fasta(text):
    recs, name, buf = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith('>'):
            if name is not None: recs.append((name, ''.join(buf)))
            name, buf = line[1:].split()[0] if len(line) > 1 else '', []
        else:
            buf.append(line.upper().replace('U', 'T'))
    if name is not None: recs.append((name, ''.join(buf)))
    return recs


def inference(fasta_text, db, model_path, device=None, nonbr=False):
    """Scores of the DRACH sites of every query. Output columns: query, ref, qpos (0-based position in the query,
    reverse-complemented if the hit was on '-'), motif, known (site is a known m6A in the database), pred."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = load_model(model_path, device=device)
    db = db if isinstance(db, TranscriptDB) else TranscriptDB(db)
    out = []
    for name, seq in read_fasta(fasta_text):
        evaldf = map_query(seq, name, db)
        if len(evaldf) == 0:
            print(f'[deepsramp] {name}: no hit in the transcript database, skipped', flush=True)
            continue
        ds, grpidx = df2ds_multi(evaldf, return_grp=True, cap=cfg['cap'], nonbr=nonbr)
        preds, _ = pred_loop(ds2dl(ds, shuffle=False, batch_size=128), model, device=device)
        q = evaldf[evaldf.trans.str.contains(' to ')].set_index('grp').loc[grpidx]
        q['pred'] = preds
        q = q.reset_index()
        q['query'] = name
        q['ref'] = q.trans.str.split(' to ').str[-1]
        q['qpos'] = [int(c) - s[:int(c)].count('-') for c, s in zip(q.pos, q.seq)]
        q['motif'] = [s.replace('-', '')[max(p - 2, 0):p + 3] for p, s in zip(q.qpos, q.seq)]
        q['known'] = q.label
        out.append(q[['query', 'ref', 'qpos', 'motif', 'known', 'pred']].sort_values('qpos'))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['query', 'ref', 'qpos', 'motif', 'known', 'pred'])


def inference_wrapper(args):
    with open(args.fasta) as f:
        res = inference(f.read(), db=args.db, model_path=args.model, device=args.device, nonbr=args.nonbr)
    res.to_csv(args.out, index=False)
