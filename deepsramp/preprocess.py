"""Site tables from GTF + FASTA. One GTF pass, sequences read on demand with pyfaidx, only the genes needed.
    G = Genome('Homo_sapiens.GRCh38.79.gtf.gz', 'hg38.fa', ucsc_names=True)
    df = sramp_dataset(G, 'mature_test.csv', mode='mature')
Coordinate helpers (get_genome_pos / get_mature_pos / get_full_pos / get_drach) are the original deepSRAMP functions."""
import gzip, re
from collections import defaultdict
import numpy as np
import pandas as pd

DRACH_PAT = re.compile(r'(?=([ATG][AG]AC[ATC]))')
RRACH_PAT = re.compile(r'(?=([AG][AG]AC[ATC]))')


def get_genome_pos(pos, sdf, mode='mature'):
    ''' Get the genome position of the transcript position with through the transcript row in GTF object '''
    if mode == 'full':
        if sdf[6] == '+':
            return pos + sdf['min']
        else:
            return sdf['max'] - pos - 1

    for idx, i in enumerate(sorted(sdf['splice'])):
        if i > pos: break
    n_exon = idx-1

    if sdf[6] == '+':
        return sdf['range'][n_exon][0] + pos - sorted(sdf['splice'])[n_exon]
    else:
        return sdf['range'][n_exon][1] - pos + sorted(sdf['splice'])[n_exon] - 1

    return -1

def get_mature_pos(k, sdf):
    ''' Get the mature transcript position of the genome position with through the transcript row in GTF object '''
    for (i, j), d in zip(sdf.range, sorted(sdf.splice)):
        if i <= k < j:
            if sdf[6] == '+':
                return k-i+d
            else:
                return j-k+d-1
    return -1

def get_full_pos(k, sdf):
    ''' Get the full transcript position of the genome position with through the transcript row in GTF object '''
    if sdf['min'] <= k < sdf['max']:
        if sdf[6] == '+':
            return k-sdf['min']
        else:
            return sdf['max']-k-1
    return -1

def get_drach(seq, pat):
    ''' Get all [pat] locations from sequence '''
    drach = set()
    for j in re.finditer(pat, seq):
        pos = j.span()[0] + 2
        # pos = sum(j.span()) // 2
        drach.add(pos)
    return drach

COMP = str.maketrans('ACGT', 'TGCA')   # same as the original complement() (only A/C/G/T swapped)
COLS = ['trans', 'cds', 0, 6, 'range', 'length', 'splice', 'min', 'max', 'seq']


class _R(dict):
    __getattr__ = dict.__getitem__


def read_tx(gtf, biotype='protein_coding'):
    """exon/CDS rows, chrom.split('.')[0] with len < 5. biotype='protein_coding': exons + CDS of protein_coding
    transcripts; biotype=None: exons of all transcripts, CDS only from protein_coding (v1 defaults)."""
    tx = {}
    op = gzip.open if str(gtf).endswith('gz') else open
    with op(gtf, 'rt') as f:
        for line in f:
            if line[0] == '#': continue
            c = line.rstrip('\n').split('\t')
            if c[2] not in ('exon', 'CDS'): continue
            ch = c[0].split('.')[0]
            if len(ch) >= 5: continue
            pc = 'transcript_biotype "protein_coding"' in c[8]
            if not pc and (biotype is not None or c[2] == 'CDS'): continue
            t = re.search(r'transcript_id "([^"]+)"', c[8]).group(1)
            d = tx.get(t)
            if d is None:
                d = tx[t] = {'id': re.search(r'gene_id "([^"]+)"', c[8]).group(1), 0: ch, 6: c[6], 'exons': [], 'cdsr': []}
            (d['exons'] if c[2] == 'exon' else d['cdsr']).append((int(c[3]) - 1, int(c[4])))
    return {t: d for t, d in tx.items() if d['exons']}


class Genome:
    """gtf + fasta (pyfaidx, .fai created if missing). ucsc_names: FASTA uses chr1.., chrM; mt_fasta: take MT from
    another FASTA (e.g. hg38 chrM = rCRS for UCSC hg19)."""
    def __init__(self, gtf, fasta, ucsc_names=False, mt_fasta=None, biotype='protein_coding'):
        import pyfaidx
        self.tx = read_tx(gtf, biotype)
        self.fa = pyfaidx.Fasta(str(fasta), sequence_always_upper=True)
        self.fa_mt = pyfaidx.Fasta(str(mt_fasta), sequence_always_upper=True) if mt_fasta else None
        self.fname = (lambda c: 'chrM' if c == 'MT' else 'chr' + c) if ucsc_names else (lambda c: c)
        self.by_gene = defaultdict(list)
        for t in sorted(self.tx, key=lambda t: (self.tx[t]['id'], t)):
            self.by_gene[self.tx[t]['id']].append(t)
        self.cache = {}

    def sub(self, ch, a, b, strand):
        fa = self.fa_mt if (ch == 'MT' and self.fa_mt) else self.fa
        s = str(fa[self.fname(ch)][a:b])
        return s if strand == '+' else s[::-1].translate(COMP)

    def rec(self, t, mode='mature'):
        """ndf row of transcript t (mature: get_mature_splice + get_mature_cds; full: get_full_splice + get_full_cds;
        None for full-mode transcripts without CDS)."""
        key = (t, mode)
        if key in self.cache: return self.cache[key]
        d = self.tx[t]; rng = d['exons']
        r = _R({'trans': t, 0: d[0], 6: d[6], 'range': rng, 'min': min(i for i, _ in rng), 'max': max(j for _, j in rng)})
        if mode == 'mature':
            r['length'] = int(sum(j - i for i, j in rng))
            r['splice'] = set([0] + np.cumsum([j - i for i, j in rng]).tolist())
            r['seq'] = ''.join(self.sub(d[0], i, j, d[6]) for i, j in rng)
            cds = (min(a for a, _ in d['cdsr']), max(b for _, b in d['cdsr'])) if d['cdsr'] else (0, 0)
            r['cds'] = set((get_mature_pos(cds[0], r) + (1 if r[6] == '-' else 0), get_mature_pos(cds[1] - 1, r) + (1 if r[6] == '+' else 0)))
        else:
            if not d['cdsr']:
                self.cache[key] = None; return None
            r['splice'] = set(i - r['min'] if r[6] == '+' else r['max'] - i for i in sum([[i, j] for i, j in rng], []))
            r['seq'] = self.sub(d[0], r['min'], r['max'], d[6])
            r['length'] = len(r['seq'])
            cds = (min(a for a, _ in d['cdsr']), max(b for _, b in d['cdsr']))
            r['cds'] = set((get_full_pos(cds[0], r) + (1 if r[6] == '-' else 0), get_full_pos(cds[1] - 1, r) + (1 if r[6] == '+' else 0)))
        self.cache[key] = r
        return r


def sramp_dataset(G, csv, mode='mature', downsample=False):
    """== fig1.ipynb get_sramp_dataset_all: SRAMP1-style csv (TranscriptID, Position 1-based, Class +-1) -> one row per
    (genomic site, isoform of its gene) with pos, label, grp; DRACH filter on the listed transcript; downsample: 1:1
    negatives with pandas .sample (seed np.random beforehand for repeatability)."""
    train = pd.read_csv(csv)
    train['Class'] = (train['Class'] + 1) // 2
    train['Position'] -= 1
    keep = []
    for _, trans, pos, claz in train.itertuples():
        r = G.rec(trans, mode) if trans in G.tx else None
        keep.append(1 if r is not None and DRACH_PAT.findall(r['seq'][pos - 2:pos + 3]) else 0)
    train['keep'] = keep
    train = train[train.keep == 1]
    if downsample:
        p = train[train.Class == 1]
        n = train[train.Class == 0].sample(p.shape[0])
        train = pd.concat([p, n], axis=0)
    out, idx = [], []
    for _, trans, pos, claz, _k in train.itertuples():
        r = G.rec(trans, mode)
        g = get_genome_pos(pos, r, mode=mode)
        for t in G.by_gene[G.tx[trans]['id']]:
            k = G.rec(t, mode)
            if k is None: continue
            p2 = get_mature_pos(g, k) if mode == 'mature' else get_full_pos(g, k)
            if p2 == -1: continue
            out.append([k[c] for c in COLS] + [p2, claz, k[0] + k[6] + str(g)]); idx.append(G.tx[t]['id'])
    df = pd.DataFrame(out, columns=COLS + ['pos', 'label', 'grp'], index=pd.Index(idx, name='id'))
    return df.dropna()
