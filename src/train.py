import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import build_model


def choose_device(requested: str):
    """选择训练设备；auto 按 MPS、CUDA、CPU 的顺序回退。"""
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but torch.backends.mps.is_available() is False")
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but CUDA is unavailable")
    return torch.device(requested)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """执行一个训练或验证 epoch，并返回样本加权的平均损失和准确率。

    传入 optimizer 表示训练；不传 optimizer 则只前向计算指标，不更新参数。
    """
    # train()/eval() 同时控制 Dropout、BatchNorm 等层的训练/推理行为。
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total = 0.0, 0, 0
    for images, labels in loader:
        # 模型和输入必须位于同一设备；标签是类别索引，供交叉熵损失使用。
        images = images.to(device)
        labels = labels.to(device)
        if training:
            # 清除上一批次累积的梯度；set_to_none 可减少一些内存写入。
            optimizer.zero_grad(set_to_none=True)
        # 验证阶段关闭梯度记录，节省显存/内存；训练阶段正常构建计算图。
        with torch.set_grad_enabled(training):
            # CNN 前向传播得到各类别 logits（尚未经过 softmax）。
            logits = model(images)
            # CrossEntropyLoss 内部会处理 log-softmax，目标标签应为类别编号。
            loss = criterion(logits, labels)
            if training:
                # 反向传播计算梯度，再由优化器按梯度更新网络参数。
                loss.backward()
                optimizer.step()
        # loss 是批次均值，乘以样本数后累计，最后得到整个数据集的样本均值。
        total_loss += loss.item() * labels.size(0)
        # 最大 logit 对应预测类别；累计预测正确的样本数。
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, total_correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/neu"))
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    # 固定随机种子有助于复现实验；GPU 算子仍可能存在少量非确定性。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = choose_device(args.device)
    print(f"Device: {device}")
    if device.type == "mps":
        print("Apple MPS backend enabled")

    # 训练集采用随机翻转、旋转等增强，提升模型对姿态变化的泛化能力；
    # 验证集只做确定性预处理，避免评估结果受随机增强影响。
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # ImageFolder 根据子目录名组织类别；训练集和验证集的类别/编号顺序必须一致。
    train_ds = datasets.ImageFolder(args.data / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.data / "val", transform=eval_tf)
    if train_ds.classes != val_ds.classes:
        raise SystemExit(f"Class mismatch: train={train_ds.classes}, val={val_ds.classes}")

    # 训练时打乱样本顺序；验证时不打乱，便于稳定评估和复现。
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # 迁移学习模型、分类损失与优化器：AdamW 带权重衰减，帮助控制过拟合。
    model = build_model(len(train_ds.classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # 余弦退火逐 epoch 调低学习率，使训练后期更新更平稳。
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / "class_names.json").write_text(json.dumps(train_ds.classes, ensure_ascii=False, indent=2))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        # 同一轮先更新训练集参数，再用验证集检查泛化表现（验证不更新参数）。
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f}")

        if val_acc > best_val_acc:
            # 按验证集准确率保存当前最优模型；测试集只留到最终评估使用。
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "classes": train_ds.classes,
                "img_size": args.img_size,
                "architecture": "resnet18",
            }, out / "best_model.pth")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"\nBest validation accuracy: {best_val_acc:.3f}")
    print(f"Saved checkpoint: {(out / 'best_model.pth').resolve()}")


if __name__ == "__main__":
    main()
