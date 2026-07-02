"""FRSMASH v3.6 全量训练: pretrain (minimind pretrain_t2t) → sft (minimind sft)
复用 train_60m 的 tokenized 缓存 (voc=23005, 和 v3.6 一致), 无需 jieba.
用法:
  冒烟: python v36_train.py --max_steps 50
  全量 pretrain: python v36_train.py --stage pretrain --epochs 3
  全量 sft:      python v36_train.py --stage sft --epochs 2 --from_weight pretrain
"""
import torch, torch.nn.functional as F, math, time, os, argparse, gc
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frsmash_v36 import FRSMASHv36

VOCAB = 23005; HD = 768; HEADS = 8; LAYERS = 12; NS = 4
CACHE_DIR = r'F:\OpenASH2605\train_60m\cache'
OUT_DIR = r'F:\rwkv\frsmash_v36\out'
DEV = 'cuda'
BATCH = 32; GRAD_ACCUM = 1
os.makedirs(OUT_DIR, exist_ok=True)


class CachedDS(Dataset):
    def __init__(self, cache_name, seq_len, max_lines=None):
        path = f'{CACHE_DIR}/{cache_name}'
        print(f'Loading cache {path}...', flush=True)
        self.data = torch.load(path, weights_only=False)
        if max_lines: self.data = self.data[:max_lines]
        self.seq_len = seq_len
        print(f'  {len(self.data)} samples', flush=True)
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i][:self.seq_len + 1]
    @staticmethod
    def collate(items):
        p = pad_sequence(items, batch_first=True, padding_value=0)
        return p[:, :-1], p[:, 1:]


def safe_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    if os.path.exists(path): os.remove(path)
    os.rename(tmp, path)


def train(model, ds, tag, epochs, seq_len, lr, max_steps=0, from_weight=None):
    ckp = f'{OUT_DIR}/v36_{tag}_latest.pth'
    final = f'{OUT_DIR}/v36_{tag}_final.pth'
    if from_weight and from_weight != 'none':
        fw = f'{OUT_DIR}/v36_{from_weight}_final.pth'
        if not os.path.exists(fw): fw = f'{OUT_DIR}/v36_{from_weight}_latest.pth'
        if os.path.exists(fw):
            model.load_state_dict(torch.load(fw, map_location=DEV, weights_only=False)['model'])
            print(f'[{tag}] loaded {fw}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler()
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0,
                        collate_fn=CachedDS.collate, drop_last=True, pin_memory=True)
    spe = len(loader); total = min(max_steps, epochs * spe) if max_steps else epochs * spe
    gs = 0; t0 = time.time(); rl = 0.0

    if os.path.exists(ckp):
        d = torch.load(ckp, map_location=DEV, weights_only=False)
        model.load_state_dict(d['model']); opt.load_state_dict(d['optimizer'])
        scaler.load_state_dict(d['scaler']); gs = d.get('step', 0)
        print(f'[{tag}] resume step {gs}', flush=True)

    print(f'[{tag}] {spe} steps/epoch, target {total} steps, seq={seq_len}, bs={BATCH}', flush=True)
    model.train()
    while gs < total:
        for x, t in loader:
            if gs >= total: break
            x = x.clamp(0, VOCAB - 1).to(DEV); t = t.clamp(0, VOCAB - 1).to(DEV)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                o = model(x)
                loss = F.cross_entropy(o.reshape(-1, VOCAB), t.reshape(-1), ignore_index=0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            cur_lr = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * gs / total)))
            for pg in opt.param_groups: pg['lr'] = cur_lr
            gs += 1; rl += loss.item()
            if gs % 50 == 0:
                el = time.time() - t0
                tok = gs * BATCH * seq_len / el
                print(f'  [{tag}] s{gs}/{total} loss={rl/50:.4f} lr={cur_lr:.2e} {tok:.0f}tok/s', flush=True)
                rl = 0.0
            if gs % 500 == 0:
                safe_save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                           'scaler': scaler.state_dict(), 'step': gs}, ckp)
    safe_save({'model': model.state_dict(), 'step': gs}, final)
    print(f'[{tag}] DONE -> {final} ({time.time()-t0:.0f}s)', flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='both', choices=['pretrain', 'sft', 'both'])
    ap.add_argument('--epochs', type=int, default=0)
    ap.add_argument('--pt_epochs', type=int, default=0)
    ap.add_argument('--sft_epochs', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--from_weight', default='none')
    ap.add_argument('--hidden', type=int, default=432)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--pt_seq', type=int, default=512)
    ap.add_argument('--sft_seq', type=int, default=768)
    ap.add_argument('--pt_max', type=int, default=0, help='limit pretrain samples')
    ap.add_argument('--sft_max', type=int, default=0)
    args = ap.parse_args()

    model = FRSMASHv36(VOCAB, args.hidden, args.heads, args.layers, n_slots=NS).to(DEV)
    print(f'v3.6 params: {sum(p.numel() for p in model.parameters()):,} (d={args.hidden} L={args.layers} h={args.heads})', flush=True)

    if args.stage in ('pretrain', 'both'):
        ds = CachedDS('pt_cache_512.pt', args.pt_seq, args.pt_max or None)
        ep = args.pt_epochs or args.epochs or 2
        ms = args.max_steps if args.stage == 'pretrain' else 0
        train(model, ds, 'pretrain', ep, args.pt_seq, 5e-4, ms, 'none')
        gc.collect(); torch.cuda.empty_cache()

    if args.stage in ('sft', 'both'):
        ds = CachedDS('sft_cache_768.pt', args.sft_seq, args.sft_max or None)
        ep = args.sft_epochs or args.epochs or 1
        ms = args.max_steps if args.stage == 'sft' else 0
        fw = 'pretrain' if args.from_weight == 'none' else args.from_weight
        train(model, ds, 'sft', ep, args.sft_seq, 5e-5, ms, fw)


if __name__ == '__main__':
    main()
