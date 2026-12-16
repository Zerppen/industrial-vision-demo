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
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    classes, size = ckpt["classes"], ckpt["img_size"]
    tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(args.image).convert("RGB")
    x = tf(image).unsqueeze(0).to(device)
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    values, indices = torch.topk(probs, k=min(3, len(classes)))
    print(f"Image: {args.image}")
    for prob, idx in zip(values.tolist(), indices.tolist()):
        print(f"{classes[idx]:18s} confidence={prob:.4f}")


if __name__ == "__main__":
    main()
