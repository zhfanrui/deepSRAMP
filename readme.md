# deepSRAMP

[SRAMP](http://www.cuilab.cn/sramp) is a popular mammalian m6A site predictor we previously developed ([Nucleic Acids Res 2016](https://pubmed.ncbi.nlm.nih.gov/26896799/)). SRAMP has been totally cited by more than 570 papers (Google Scholar, 4-16, 2024) and represents the mostly used algorithm in this field. A large number of m6A sites were identified by the helps of SRAMP. 

After ~8 years after its development, Now we released [deepSRAMP (www.cuilab.cn/deepsramp)](http://www.cuilab.cn/deepsramp) ([Cell Genomics 2024](https://doi.org/10.1016/j.xgen.2024.100697)), which is designed based on a combined framework of transformer neural network and recurrent neural network by fusing the sequence and genomic position features. The results showed that SRAMP2 greatly outperforms its predecessor SRAMP with 15.0% increase of AUROC and 30.9% increase of AUPRC, and greatly outperforms other state-of-the-art m6A predictors (WHISTLE and DeepPromise) with average 16.1% and 18.3% increase of AUC and 43.9% and 46.4% increase of AUPRC, respectively.

![](fig/fig1a.png)


## Version 0.2 

Changes from 0.1 (models are not compatible with 0.1):
- **Neighbour-m6A features (9/10)**: capped at 400 nt.
- **Packed forward**: only real isoforms are computed; padding no longer enters the isoform softmax (0.1 predictions
  depended on the other sites in the batch). fp16 autocast on CUDA.
- **Training without labels**: `nbr_mute` replaces the zero-mute; in half of the batches the neighbour features are
  set to the "no known m6A" state, so the model also predicts well without known sites.
- **Faster data processing** (one GTF pass + pyfaidx, ~15x) and **inference with minimap2 + edlib** instead of
  BLAST + muscle (~7x faster; handles reverse-complement queries; queries without a hit are skipped).

## Installation
```sh
pip install .            # torch, pandas, scikit-learn, safetensors, pyfaidx, mappy, edlib
sh setup_inference.sh    # transcript databases db/hg38_mature, db/mm39_mature
```

## Models
Test sets: SRAMP1 benchmark (human + mouse), mature transcripts 119,110 sites / full transcripts 131,769 sites.

| model | data | features | AUROC / AUPRC (known m6A as neighbours) | AUROC / AUPRC (without known m6A) |
| :--- | :---: | :---: | :---: | :---: |
| `model/deepsramp_mature` | mature transcripts | sequence + genome | **0.9144 / 0.5149** | 0.9048 / 0.4821 |
| `model/deepsramp_mature_seqonly` | mature transcripts | sequence only | 0.8529 / 0.3843 | 0.8529 / 0.3843 |
| `model/deepsramp_mature_genomeonly` | mature transcripts | genome only | 0.8302 / 0.3165 | 0.7877 / 0.2281 |
| SRAMP (2016)* | mature transcripts | sequence | 0.793 / 0.315 | - |
| `model/deepsramp_full` | full transcripts | sequence + genome | **0.9470 / 0.6247** | 0.9431 / 0.6139 |
| `model/deepsramp_full_seqonly` | full transcripts | sequence only | 0.9223 / 0.5396 | 0.9223 / 0.5396 |
| `model/deepsramp_full_genomeonly` | full transcripts | genome only | 0.8774 / 0.3951 | 0.8386 / 0.3371 |
| SRAMP (2016)* | full transcripts | sequence | 0.853 / 0.451 | - |

\* SRAMP web-server scores on the same benchmark, as reported in the deepSRAMP paper (Fig. 1B).
ROC / PR curves: `fig/fig1b_{roc,prc}_{mature,full}.svg`; full metric tables: `fig/fig1b_{mature,full}.csv`.

`<name>.safetensors` = weights, `<name>.json` = architecture + training settings.

## Inference
```sh
deepsramp predict --fasta query.fa --db db/hg38_mature --model model/deepsramp_mature --out result.csv
#   --nonbr : ignore the known m6A sites of the database   --device cpu|cuda
```
Output: `query, ref` (matched reference transcript), `qpos` (0-based position in the query), `motif`, `known`
(site is a known m6A in the database), `pred`.

Python:
```python
import deepsramp
res = deepsramp.inference(open('query.fa').read(), db='db/hg38_mature', model_path='model/deepsramp_mature')
```

## Training
```python
import torch
import deepsramp as D
G = D.Genome('Homo_sapiens.GRCh38.79.gtf.gz', 'hg38.fa', ucsc_names=True)      # + mouse: concatenate tables
train = D.sramp_dataset(G, 'data/sramp1/mature_train.csv', downsample=True)
test = D.sramp_dataset(G, 'data/sramp1/mature_test.csv')
model = D.MultiSRAMP(amp=True, nbr_mute=0.5, cap=400).cuda()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, 1, 2)
D.train(model, D.TriLoss(), opt, sch, D.ds2dl(D.df2ds_multi(train), drop_last=True, num_workers=8),
        None, epochs=31, device='cuda')
D.test_loop(D.ds2dl(D.df2ds_multi(test), shuffle=False, num_workers=8), model, 'cuda', D.TriLoss())
D.save_model(model, 'model/my_model')
```
The notebooks `fig1-3.ipynb` document the 0.1 paper analyses and use the 0.1 API / models.


## Performance

![](fig/fig1b_roc_mature.svg)
![](fig/fig1b_prc_mature.svg)


## Citation

If you use deepSRAMP, please cite:

> Fan R, Cui C, Kang B, Chang Z, Wang G, Cui Q. A combined deep learning framework for mammalian m6A site prediction.
> *Cell Genomics* 2024;4(12):100697. https://doi.org/10.1016/j.xgen.2024.100697

SRAMP:

> Zhou Y, Zeng P, Li YH, Zhang Z, Cui Q. SRAMP: prediction of mammalian N6-methyladenosine (m6A) sites based on
> sequence-derived features. *Nucleic Acids Research* 2016;44(10):e91. https://doi.org/10.1093/nar/gkw104

