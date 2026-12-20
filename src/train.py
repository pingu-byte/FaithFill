import time, torch, torch.nn as nn

def train(model, train_dl, val_dl, device, epochs=10, lr=1e-3, verbose=True):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def run(dl, is_train):
        model.train(is_train); n = c = 0; s = 0.0
        with torch.set_grad_enabled(is_train):
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    out = model(x); loss = loss_fn(out, y)
                if is_train: opt.zero_grad(); loss.backward(); opt.step()
                s += loss.item() * len(y); c += (out.argmax(1) == y).sum().item(); n += len(y)
        return s / n, c / n

    t0, hist = time.time(), []
    for ep in range(epochs):
        tr, va = run(train_dl, True), run(val_dl, False); sched.step()
        hist.append((tr, va))
        if verbose: print(f"ep {ep+1:2d} | train {tr[1]:.1%} | val {va[1]:.1%} (loss {va[0]:.3f})")
    n_train = sum(p.numel() for p in params)
    return {"val_acc": hist[-1][1][1], "trainable": n_train, "min": (time.time() - t0) / 60}