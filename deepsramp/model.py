import json
import random
import torch
from torch import nn
from . import utils


class Permute(nn.Module):
    def __init__(self, *order):
        super().__init__()
        self.order = order
        
    def forward(self, x):
        return x.permute(self.order)

class Onehot(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        
    def forward(self, x):
        return nn.functional.one_hot(x.type(torch.long), num_classes=self.n).type(torch.float32)

class SRAMP(nn.Module):
    def __init__(self, mode='full', halfseqlen=400, oh=True):
        super().__init__()
        self.mode = mode
        self.halfseqlen = halfseqlen
        
        if oh: self.oh = Onehot(6)
        else: self.oh = oh
        
        self.conv_model = nn.Sequential(
            Permute(0, 2, 1),
            nn.Conv1d(6, utils.conv_len, 3, padding=1),
            nn.Conv1d(utils.conv_len, utils.conv_len, 5, padding=2),
            Permute(0, 2, 1),
        )
        
        self.token_emb = nn.Sequential(
            nn.Linear(6, utils.latent - utils.conv_len - utils.emb_len)
        )
        
        self.genometrans = nn.Sequential(
            nn.Linear(utils.emb_len, utils.emb_len),
        )
        
        self.trans = nn.Sequential(
            nn.TransformerEncoderLayer(utils.latent, 4, 4*utils.latent, dropout=0.2, activation='gelu', batch_first=True, norm_first=True),
        )
        
        self.lstm = nn.GRU(utils.latent, utils.latent // 2, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2) 
        
        self.tail = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(utils.latent + utils.fea_len, utils.latent // 4),
            Permute(0, 2, 1),
            nn.BatchNorm1d(utils.latent // 4),
            Permute(0, 2, 1),
            nn.GELU(),
            nn.Linear(utils.latent // 4, utils.latent // 8),
            Permute(0, 2, 1),
            nn.BatchNorm1d(utils.latent // 8),
            Permute(0, 2, 1),
            nn.GELU(),
            nn.Linear(utils.latent // 8, 2),
            # nn.Sigmoid(),
        )
        
    def forward(self, x, emb, *args):
        if utils.half_length > self.halfseqlen:
            x = x[:, utils.half_length-self.halfseqlen:utils.half_length+self.halfseqlen+1]
            emb = emb[:, utils.half_length-self.halfseqlen:utils.half_length+self.halfseqlen+1]
        
        if self.oh: x = self.oh(x)
        
        te = self.token_emb(x)
        me = self.conv_model(x)
        
        x = torch.cat([te, me], axis=-1)

        # if self.training and random.random() < 0.5:
        #     emb[:, :, -3:] = 0
        # if not self.training:
        #     emb[:, :, -3:] = 0
        
        if self.mode == 'seqonly': emb = emb.zero_()
        elif self.mode == 'genomeonly': x = x.zero_()
        
        y = self.genometrans(emb)
        
        x = torch.cat([x, y], axis=-1)
        
        x = self.trans(x)
        x = self.lstm(x)[0]
        x = self.tail(x)
        
        if utils.half_length > self.halfseqlen:
            x = nn.functional.pad(x, (0, 0, utils.half_length-self.halfseqlen, utils.half_length-self.halfseqlen), value=0)
            
        if not self.oh:
            x = torch.sigmoid(x[:, utils.half_length, -1:])
            return x
        else:
            return x[:, utils.half_length]
    
class MultiSRAMP(nn.Module):
    """deepSRAMP: SRAMP on every isoform of a site, isoform-softmax-weighted m6A logit.
    Input is packed (only real isoforms): x [N, 1001] (sequence codes), emb [N, 1001, 12], counts [B] (isoforms per
    site, sum = N) -> logit [B, 1]. Padding is never computed and does not enter the isoform softmax.
    amp: fp16 autocast for the SRAMP trunk (CUDA only).
    nbr_mute: in training, per-batch probability of replacing the neighbour-m6A features (9-11) by the
    'no known m6A' state (centre 9/10 = cap, 11 = 0), so the model also learns to predict without m6A labels."""
    def __init__(self, mode='full', halfseqlen=400, oh=True, sramp=None, amp=False, nbr_mute=0.0, cap=400):
        super().__init__()
        if not sramp: self.sramp = SRAMP(mode=mode, halfseqlen=halfseqlen, oh=oh)
        else: self.sramp = sramp
        self.amp, self.nbr_mute, self.cap = amp, nbr_mute, cap

    def _to_nonbr(self, emb):
        emb = emb.clone(); emb[..., 9:12] = 0
        emb[:, utils.half_length, 9] = self.cap; emb[:, utils.half_length, 10] = self.cap
        return emb

    def forward(self, x, emb, counts, *args):
        x = x.long()
        if self.training and self.nbr_mute and random.random() < self.nbr_mute:
            emb = self._to_nonbr(emb)
        if self.amp and x.is_cuda:
            with torch.autocast('cuda', dtype=torch.float16):
                out = self.sramp(x, emb.clone(), *args)
            out = out.float()
        else:
            out = self.sramp(x, emb.clone(), *args)
        B, T = counts.shape[0], int(counts.max())
        g = torch.repeat_interleave(torch.arange(B, device=out.device), counts)
        pos = torch.arange(out.shape[0], device=out.device) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        w = torch.full((B, T), float('-inf'), device=out.device, dtype=out.dtype)
        l = torch.zeros((B, T), device=out.device, dtype=out.dtype)
        w[g, pos] = out[:, 0]; l[g, pos] = out[:, -1]
        return (nn.functional.softmax(w, dim=-1) * l).sum(axis=-1).unsqueeze(-1)


class TriLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, y):
        loss = 0
        loss += nn.functional.binary_cross_entropy_with_logits(x[:, -1], y[:, -1])
        return loss


def save_model(model, path, **config):
    """Write path.safetensors (weights) + path.json (architecture + provenance)."""
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, f'{path}.safetensors')
    cfg = dict(format='deepsramp', mode=model.sramp.mode, halfseqlen=model.sramp.halfseqlen, cap=model.cap,
               half_length=utils.half_length, max_t=utils.max_t)
    cfg.update(config)
    with open(f'{path}.json', 'w') as f: json.dump(cfg, f, indent=2)


def load_model(path, device='cpu', amp=None):
    """Load path.safetensors + path.json (path may end in .safetensors / .json) -> (MultiSRAMP in eval mode, config).
    amp defaults to True on CUDA."""
    from safetensors.torch import load_file
    path = str(path)
    for ext in ('.safetensors', '.json'):
        if path.endswith(ext): path = path[:-len(ext)]
    with open(f'{path}.json') as f: cfg = json.load(f)
    amp = (str(device).startswith('cuda')) if amp is None else amp
    m = MultiSRAMP(mode=cfg['mode'], halfseqlen=cfg['halfseqlen'], amp=amp, cap=cfg['cap'])
    m.load_state_dict(load_file(f'{path}.safetensors', device='cpu'))
    return m.to(device).eval(), cfg
