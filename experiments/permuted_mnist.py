"""
Permuted-MNIST experiment: SLoRA on 5-task sequence, 3 seeds.
Paper: 2-layer MLP (784->256->10), SLoRA on both linear layers.
Config: base_rank=8, base_alpha=16, stack_rank=4, stack_alpha=16.
       2 epochs/task, batch=64, lr=1e-3.
Paper result: ~83.5% avg final accuracy, near-zero forgetting.
"""

import modal
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = modal.App("slora-permuted-mnist")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.1.0", "torchvision>=0.16.0", "numpy>=1.24.0", "tqdm>=4.65.0")
    .add_local_python_source("slora")
)


def run_permuted_mnist(seed: int):
    import torch
    import torch.nn as nn
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision import datasets, transforms
    from slora.model import SLoRALinear, apply_slora_to_model, set_slora_task

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    ).to(device)

    model = apply_slora_to_model(
        model, base_rank=8, base_alpha=16, stack_rank=4, stack_alpha=16
    )

    # Generate 5 permuted-MNIST tasks
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST("/tmp/mnist", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("/tmp/mnist", train=False, download=True, transform=transform)

    x_train = train_ds.data.float() / 255.0
    y_train = train_ds.targets
    x_test = test_ds.data.float() / 255.0
    y_test = test_ds.targets

    task_loaders = []
    for t in range(5):
        rng = np.random.RandomState(t * 100)
        perm = rng.permutation(784)
        px_train = x_train.view(-1, 784)[:, perm]
        px_test = x_test.view(-1, 784)[:, perm]
        train_ldr = DataLoader(TensorDataset(px_train, y_train), batch_size=64, shuffle=True)
        test_ldr = DataLoader(TensorDataset(px_test, y_test), batch_size=64, shuffle=False)
        task_loaders.append((train_ldr, test_ldr))

    per_task_acc = []
    criterion = nn.CrossEntropyLoss()

    for task_id in range(5):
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
        for epoch in range(2):
            for x, y in task_loaders[task_id][0]:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                set_slora_task(model, task_id)
                loss = criterion(model(x), y)
                loss.backward()
                opt.step()

        # Evaluate all tasks seen so far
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
            accs.append(100.0 * correct / total)
        per_task_acc.append(accs)
        print(f"    accs after task {task_id}: {[f'{a:.2f}' for a in accs]}")

    return {"seed": seed, "final_accuracies": per_task_acc[-1], "avg_accuracy": np.mean(per_task_acc[-1])}


@app.function(image=image, gpu="T4", timeout=3600)
def train(seed: int = 42):
    return run_permuted_mnist(seed)


@app.function(image=image, gpu="T4", timeout=3600)
def train_all_seeds():
    print("=== Permuted-MNIST SLoRA (3 seeds) ===\n")
    import numpy as np
    all_results = []
    for seed in [42, 43, 44]:
        print(f"\n--- Seed {seed} ---")
        res = run_permuted_mnist(seed)
        all_results.append(res)
    print("\n=== Aggregated ===")
    avg = np.mean([r["avg_accuracy"] for r in all_results])
    std = np.std([r["avg_accuracy"] for r in all_results])
    print(f"SLoRA final avg accuracy: {avg:.2f} ± {std:.2f}")
    print(f"(Paper reports ~83.5%)")
    return all_results


@app.local_entrypoint()
def main():
    for result in train_all_seeds.remote():
        print(result)
