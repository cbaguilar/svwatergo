"""Torch bootstrap, CNN architectures, and forward-pass helpers."""
from __future__ import annotations

from typing import Any, Dict, Optional


def require_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        from torch.utils.data import DataLoader, TensorDataset  # type: ignore
    except Exception as e:
        msg = str(e)
        if "cannot enable executable stack" in msg and "libtorch_cpu.so" in msg:
            raise RuntimeError(
                "Torch is installed but failed to load native libs: "
                f"{msg}. This is commonly an executable-stack policy issue. "
                "Try clearing execstack on torch libs, e.g. "
                "`execstack -c $CONDA_PREFIX/lib/python*/site-packages/torch/lib/*.so`."
            ) from e
        raise RuntimeError(f"Torch import failed: {msg}") from e
    return torch, nn, DataLoader, TensorDataset


def seed_torch(torch, seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def select_device(torch, hint: str = "auto"):
    key = str(hint or "auto").strip().lower()
    if key == "cpu":
        return torch.device("cpu")
    if key == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device but torch.cuda.is_available() is false")
        return torch.device("cuda")
    if key == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("Requested MPS device but Apple MPS is unavailable")
        return torch.device("mps")
    if key in ("auto", ""):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"unsupported device: {hint}")


def build_tiny_cnn_model(nn, *, out_dim: int):
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 8)),
        nn.Flatten(),
        nn.Linear(16 * 4 * 8, 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, int(out_dim)),
    )


def _res_block(nn, in_ch: int, out_ch: int, stride: int = 1):
    block = nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
    )
    if stride != 1 or in_ch != out_ch:
        skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch),
        )
    else:
        skip = nn.Identity()
    relu = nn.ReLU()
    return nn.ModuleList([block, skip, relu])


def build_small_resnet_model(nn, *, out_dim: int):
    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),
            )
            self.b1 = _res_block(nn, 16, 16, stride=1)
            self.b2 = _res_block(nn, 16, 32, stride=2)
            self.b3 = _res_block(nn, 32, 64, stride=2)
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, int(out_dim)),
            )

        @staticmethod
        def _run_block(block_parts, x):
            block, skip, relu = block_parts
            return relu(block(x) + skip(x))

        def forward(self, x):
            x = self.stem(x)
            x = self._run_block(self.b1, x)
            x = self._run_block(self.b2, x)
            x = self._run_block(self.b3, x)
            return self.head(x)

    return _Net()


def build_model(nn, *, out_dim: int, model_arch: str):
    arch = str(model_arch).strip().lower()
    if arch in ("tiny", "tiny_cnn", "tiny_cnn_v1"):
        return build_tiny_cnn_model(nn, out_dim=out_dim), "tiny_cnn_v1"
    if arch in ("resnet", "resnet_small", "resnet_small_v1"):
        return build_small_resnet_model(nn, out_dim=out_dim), "resnet_small_v1"
    raise ValueError(f"Unknown model_arch: {model_arch!r}")


def forward_logits_and_embedding(model, xb, *, arch_kind: str):
    kind = str(arch_kind)
    if kind == "tiny_cnn_v1":
        emb = model[:-1](xb)
        logits = model[-1](emb)
        return logits, emb
    if kind == "resnet_small_v1":
        x = model.stem(xb)
        x = model._run_block(model.b1, x)
        x = model._run_block(model.b2, x)
        x = model._run_block(model.b3, x)
        emb = model.head[:-1](x)
        logits = model.head[-1](emb)
        return logits, emb
    logits = model(xb)
    return logits, None


def balanced_loss_kwargs(
    *,
    torch,
    y_train,
    task: str,
    class_weight: Optional[str],
) -> Dict[str, Any]:
    import numpy as np

    if class_weight != "balanced":
        return {}
    if task == "binary":
        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        if n_pos <= 0:
            return {}
        pos_w = float(n_neg / max(1, n_pos))
        return {"pos_weight": torch.tensor(pos_w, dtype=torch.float32)}

    classes, counts = np.unique(y_train, return_counts=True)
    if len(classes) <= 1:
        return {}
    total = float(np.sum(counts))
    n_cls = float(len(classes))
    w = np.zeros(int(np.max(classes)) + 1, dtype=np.float32)
    for c, cnt in zip(classes.tolist(), counts.tolist()):
        if cnt > 0:
            w[int(c)] = total / (n_cls * float(cnt))
    return {"weight": torch.tensor(w, dtype=torch.float32)}


def move_loss_kwargs_to_device(loss_kwargs: Dict[str, Any], device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in loss_kwargs.items():
        if hasattr(v, "to"):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out
