# Latency and training memory of the 30 CLIP configs on one idle GPU (check nvidia-smi first).
# fp16 autocast + GradScaler, as in OpenCLIP --precision amp. Latency: median of 100 synchronized calls after
# 20 warm-up calls; training step: median of 20 steps after 5 warm-up steps.
import time, statistics, torch, open_clip, pandas as pd
from pathlib import Path

VIS = ["ViT-Atto-16", "ViT-Tiny-16", "ViT-B-16", "ViT-Giant-16", "ViT-Colossal-16"]  # same configs as cost_table.py
TXT = ["Femto", "Atto", "Nano", "Tiny", "Base", "Giant"]
INFER_BS, TRAIN_BS, GB = (1, 256), 256, 2**30  # 256 = per-GPU batch of most CC12M runs
open_clip.add_model_config(Path(__file__).resolve().parents[1] / "src/architectures")
torch.backends.cuda.matmul.allow_tf32 = True  # as in OpenCLIP training (open_clip_train/main.py)
torch.backends.cudnn.benchmark = True


def fp16():
    return torch.autocast("cuda", dtype=torch.float16)


def median_ms(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()  # GPU calls return early; wait for the work to finish
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


def random_batch(bs):
    return torch.randn(bs, 3, 224, 224, device="cuda"), torch.randint(0, 49408, (bs, 77), device="cuda")


def bench(name):
    model, row = open_clip.create_model(name).cuda(), {"model": name}

    model.eval()
    with torch.inference_mode(), fp16():
        for bs in INFER_BS:
            img, txt = random_batch(bs)
            row[f"img_ms_bs{bs}"] = median_ms(lambda: model.encode_image(img))
            row[f"txt_ms_bs{bs}"] = median_ms(lambda: model.encode_text(txt))

    model.train()
    loss_fn, opt, scaler = open_clip.ClipLoss(), torch.optim.AdamW(model.parameters()), torch.amp.GradScaler()
    img, txt = random_batch(TRAIN_BS)

    def forward():
        with fp16():
            return loss_fn(*model(img, txt))

    def update(loss):
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    row["train_step_ms"] = median_ms(lambda: update(forward()), warmup=5, iters=20)  # warm-up creates AdamW state

    torch.cuda.reset_peak_memory_stats()
    static = torch.cuda.memory_allocated()  # weights + AdamW state + batch
    loss = forward()
    row["activation_GB"] = (torch.cuda.memory_allocated() - static) / GB  # kept for the backward pass
    update(loss)
    row.update(static_GB=static / GB, train_peak_GB=torch.cuda.max_memory_allocated() / GB)
    print(row, flush=True)
    return row


df = pd.DataFrame([bench(f"{v}--{t}") for v in VIS for t in TXT])
df = df.assign(train_bs=TRAIN_BS, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
df.to_csv(Path(__file__).resolve().parents[1] / "data/analysis/gpu_bench.csv", index=False)
print(df.round(3).to_string(index=False))
