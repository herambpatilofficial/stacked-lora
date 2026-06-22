"""
Split-CIFAR100 experiment: SLoRA on 10-task sequence, 3 seeds.
Uses Modal Volume to cache CIFAR100 dataset (169MB download is too slow otherwise).
Paper: 61.8% final avg accuracy, near-zero forgetting.
"""

import modal
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = modal.App("slora-split-cifar100")

VOLUME = modal.Volume.from_name("slora-data", create_if_missing=True)
CACHE_DIR = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.1.0", "torchvision>=0.16.0", "numpy>=1.24.0", "tqdm>=4.65.0")
    .add_local_python_source("slora")
)


@app.function(image=image, volumes={CACHE_DIR: VOLUME}, timeout=3600, gpu=None)
def download_cifar100():
    """One-time download of CIFAR100 into the shared volume."""
    import torch
    from torchvision import datasets, transforms
    import pickle

    os.makedirs(f"{CACHE_DIR}/cifar100", exist_ok=True)

    t = transforms.ToTensor()
    train = datasets.CIFAR100(f"{CACHE_DIR}/cifar100", train=True, download=True, transform=t)
    test = datasets.CIFAR100(f"{CACHE_DIR}/cifar100", train=False, download=True, transform=t)

    # Save as raw tensors for fast loading
    x_train = torch.stack([train[i][0] for i in range(len(train))])
    y_train = torch.tensor(train.targets)
    x_test = torch.stack([test[i][0] for i in range(len(test))])
    y_test = torch.tensor(test.targets)

    pt_path = f"{CACHE_DIR}/cifar100/cifar100_cached.pt"
    torch.save({"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}, pt_path)
    VOLUME.commit()
    print(f"CIFAR100 cached to {pt_path}")
    return "done"


def run_split_cifar100(seed: int):
    import torch
    import torch.nn as nn
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset
    from slora.model import SLoRALinear, apply_slora_to_model, set_slora_task

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load cached data
    data = torch.load(f"{CACHE_DIR}/cifar100/cifar100_cached.pt", weights_only=True)
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]

    # Normalize
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    # Split into 10 tasks (10 classes each)
    task_loaders = []
    for t in range(10):
        cs, ce = t * 10, (t + 1) * 10
        train_mask = (y_train >= cs) & (y_train < ce)
        test_mask = (y_test >= cs) & (y_test < ce)
        train_ldr = DataLoader(
            TensorDataset(x_train[train_mask], y_train[train_mask] - cs),
            batch_size=64, shuffle=True
        )
        test_ldr = DataLoader(
            TensorDataset(x_test[test_mask], y_test[test_mask] - cs),
            batch_size=64, shuffle=False
        )
        task_loaders.append((train_ldr, test_ldr))

    # Build model
    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3), nn.ReLU(), nn.MaxPool2d(2),
            )
            for p in self.conv.parameters():
                p.requires_grad_(False)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 2 * 2, 512),
                nn.ReLU(),
                nn.Linear(512, 100),
            )

        def forward(self, x):
            return self.classifier(self.conv(x))

    model = SimpleCNN().to(device)
    model = apply_slora_to_model(
        model, base_rank=16, base_alpha=32, stack_rank=8, stack_alpha=16
    )

    criterion = nn.CrossEntropyLoss()

    for task_id in range(10):
        print(f"  Task {task_id}...")
        for mod in model.modules():
            if isinstance(mod, SLoRALinear):
                if task_id == 0:
                    mod.add_base_adapter()
                else:
                    mod.add_stack_adapter()
                mod.freeze_all()
                if task_id == 0:
                    for p in mod.base_adapter.parameters():
                        p.requires_grad_(True)
                else:
                    last_key = list(mod.stack_adapters.keys())[-1]
                    for p in mod.stack_adapters[last_key].parameters():
                        p.requires_grad_(True)

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(trainable, lr=1e-3)

        model.train()
        for epoch in range(50):
            for x, y in task_loaders[task_id][0]:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                set_slora_task(model, task_id)
                loss = criterion(model(x), y)
                loss.backward()
                opt.step()

        # Evaluate
        accs = []
        for eval_tid in range(task_id + 1):
            set_slora_task(model, eval_tid)
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for x, y in task_loaders[eval_tid][1]:
                    x, y = x.to(device), y.to(device)
                    correct += (model(x).argmax(dim=1) == y).sum().item()
                    total += y.size(0)
            accs.append(100.0 * correct / total if total > 0 else 0.0)
        print(f"    accs: {[f'{a:.1f}' for a in accs]}")

    final_avg = np.mean(accs)
    print(f"  Final avg: {final_avg:.1f}%")
    return {"seed": seed, "final_avg_accuracy": final_avg, "per_task": accs}


@app.function(image=image, gpu="T4", timeout=7200, volumes={CACHE_DIR: VOLUME})
def train(seed: int = 42):
    return run_split_cifar100(seed)


@app.function(image=image, gpu="T4", timeout=7200, volumes={CACHE_DIR: VOLUME})
def train_all_seeds():
    import numpy as np
    print("=== Split-CIFAR100 SLoRA (3 seeds) ===\n")
    all_results = []
    for seed in [42, 43, 44]:
        print(f"\n--- Seed {seed} ---")
        res = run_split_cifar100(seed)
        all_results.append(res)
    print("\n=== Aggregated ===")
    avgs = [r["final_avg_accuracy"] for r in all_results]
    print(f"SLoRA final avg: {np.mean(avgs):.2f} ± {np.std(avgs):.2f}")
    print(f"(Paper: 61.8%)")
    return all_results


@app.local_entrypoint()
def main():
    # Ensure data is downloaded first, then spawn training
    download_result = download_cifar100.spawn()
    print(f"CIFAR100 download launched. ID: {download_result.object_id}")
    train_result = train_all_seeds.spawn()
    print(f"CIFAR100 training launched. ID: {train_result.object_id}")
    print("Monitor: modal app logs slora-split-cifar100")
