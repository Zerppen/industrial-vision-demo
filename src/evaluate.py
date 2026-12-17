import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/neu"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pth"))
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    # 从检查点读取训练时的类别顺序和输入尺寸，保证测试预处理与训练一致。
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    classes = checkpoint["classes"]
    size = checkpoint["img_size"]
    # 测试阶段不做随机增强，只执行灰度转三通道、缩放、张量化和归一化。
    tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    # ImageFolder 的类别编号由目录顺序决定，必须与训练检查点中的映射完全相同。
    ds = datasets.ImageFolder(args.data / "test", transform=tf)
    if ds.classes != classes:
        raise SystemExit(f"Test class order mismatch: {ds.classes} != {classes}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # 加载权重后切换到 eval 模式；测试数据不需要打乱。
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    y_true, y_pred = [], []
    misclassified = []
    sample_index = 0
    # no_grad 禁止构建反向传播计算图，减少测试时的内存占用。
    with torch.no_grad():
        for x, y in loader:
            # argmax 取最大 logit 对应的类别；只收集预测和标签用于离线指标统计。
            pred = model(x.to(device)).argmax(1).cpu()
            true_labels = y.tolist()
            predicted_labels = pred.tolist()
            y_true.extend(true_labels)
            y_pred.extend(predicted_labels)

            # DataLoader 未打乱样本，数据集索引可对应回 ImageFolder.samples 中的图片路径。
            for true_idx, pred_idx in zip(true_labels, predicted_labels):
                if true_idx != pred_idx:
                    image_path, _ = ds.samples[sample_index]
                    misclassified.append((image_path, classes[true_idx], classes[pred_idx]))
                sample_index += 1

    # accuracy 是整体命中率；classification_report 另给出逐类别 precision/recall/F1。
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))
    if misclassified:
        print(f"Misclassified images ({len(misclassified)}):")
        for image_path, true_class, predicted_class in misclassified:
            print(f"  {image_path} | true={true_class} | predicted={predicted_class}")
    else:
        print("No misclassified images.")

    # 混淆矩阵按真实类别（行）和预测类别（列）统计，便于定位易混淆类别。
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(9, 8))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False)
    fig.tight_layout()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    print(f"Saved confusion matrix: {(out / 'confusion_matrix.png').resolve()}")


if __name__ == "__main__":
    main()
