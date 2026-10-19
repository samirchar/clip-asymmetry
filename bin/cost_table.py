# Params + per-sample forward FLOPs for the 30 CLIP configs (CPU only). FLOPs: 1 multiply-add = 2 FLOPs.
import os, time; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch, open_clip, pandas as pd
from pathlib import Path
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel, SDPBackend

ARCH = Path(__file__).resolve().parents[1] / "src/architectures"; open_clip.add_model_config(ARCH)
VIS = ["ViT-Atto-16", "ViT-Tiny-16", "ViT-B-16", "ViT-Giant-16", "ViT-Colossal-16"]
TXT = ["Femto", "Atto", "Nano", "Tiny", "Base", "Giant"]
SEEN = {"cc3m": 40 * 2_916_352, "cc12m": 35 * 10_977_280}  # epochs x samples/epoch (from out.log)
torch.set_num_threads(8)

def gflops(fn):
    # MATH SDPA: CPU flash-attention op has no FLOP formula; grad stays ON (no_grad -> uncounted MHA fast path)
    fc = FlopCounterMode(display=False)
    with sdpa_kernel(SDPBackend.MATH), fc:
        fn()
    return fc.get_total_flops() / 1e9

n = lambda ps: sum(p.numel() for p in ps)
rows, t0 = [], time.time()
for v in VIS:
    for t in TXT:
        name = f"{v}--{t}"; assert os.path.exists(f"{ARCH}/{name}.json"), name
        m = open_clip.create_model(name).eval()
        vis = n(m.visual.parameters())
        txt = n(m.parameters()) - vis - m.logit_scale.numel()  # token/pos emb, transformer, ln_final, text_projection
        emb = m.token_embedding.weight.numel() + m.positional_embedding.numel()
        img = gflops(lambda: m.encode_image(torch.ones(1, 3, 224, 224)))
        txf = gflops(lambda: m.encode_text(torch.ones(1, 77, dtype=torch.long)))
        r = dict(model=name, total_M=n(m.parameters()) / 1e6, vision_M=vis / 1e6, text_M=txt / 1e6,
                 text_nonemb_M=(txt - emb) / 1e6, img_GFLOPs=img, txt_GFLOPs=txf, pair_GFLOPs=img + txf)
        r.update({f"train_EFLOPs_{d}": 3 * (img + txf) * s / 1e9 for d, s in SEEN.items()})  # 3x fwd x seen
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(Path(__file__).resolve().parents[1] / "data/analysis/cost_table.csv", index=False)
print(df.round(3).to_string(index=False)); print(f"runtime {time.time() - t0:.0f}s")
