import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pth"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    # 检查点保存了训练时的类别映射与图像尺寸，推理输入需沿用相同预处理。
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    classes, size = ckpt["classes"], ckpt["img_size"]
    # 单张图片使用和测试阶段一致的确定性变换，不做训练期随机增强。
    tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    # 添加 batch 维度，使单张图像符合 CNN 的 [N, C, H, W] 输入格式。
    image = Image.open(args.image).convert("RGB")
    x = tf(image).unsqueeze(0).to(device)
    # 先按检查点结构创建网络，再加载训练得到的参数并切到推理模式。
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    # 推理不需要梯度；softmax 将 logits 转成概率分布，便于解释置信度。
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    # 展示概率最高的至多 3 个类别，方便查看模型的候选判断。
    values, indices = torch.topk(probs, k=min(3, len(classes)))
    print(f"Image: {args.image}")
    for prob, idx in zip(values.tolist(), indices.tolist()):
        print(f"{classes[idx]:18s} confidence={prob:.4f}")


if __name__ == "__main__":
    main()
