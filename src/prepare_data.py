
import argparse
import random
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

CLASS_ALIASES = {
    "crazing": {"crazing", "cr"},
    "inclusion": {"inclusion", "in"},
    "patches": {"patches", "patch", "pa"},
    "pitted_surface": {
        "pitted_surface", "pitted-surface", "pitted surface", "ps"
    },
    "rolled-in_scale": {
        "rolled-in_scale", "rolled_in_scale",
        "rolled-in-scale", "rolled in scale", "rs"
    },
    "scratches": {"scratches", "scratch", "sc"},
}

# NEU-CLS 平铺数据集的文件名前缀映射
PREFIX_TO_CLASS = {
    "cr": "crazing",
    "in": "inclusion",
    "pa": "patches",
    "ps": "pitted_surface",
    "rs": "rolled-in_scale",
    "sc": "scratches",
}

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def normalize(s: str) -> str:
    """统一类别目录名格式，忽略大小写、空格、下划线和连字符差异。"""
    return " ".join(
        s.lower().replace("_", " ").replace("-", " ").split()
    )


def find_class_dirs(source: Path):
    """递归查找六类图像目录，并在同名候选中优先选图片较多者。"""
    found = {}

    candidates = [p for p in source.rglob("*") if p.is_dir()]

    for class_name, aliases in CLASS_ALIASES.items():
        alias_norms = {normalize(a) for a in aliases}

        matches = [
            p for p in candidates
            if normalize(p.name) in alias_norms
        ]

        # 优先选择直接包含图片最多的目录
        matches.sort(
            key=lambda p: sum(
                1 for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            ),
            reverse=True
        )

        if matches:
            found[class_name] = matches[0]

    missing = sorted(set(CLASS_ALIASES) - set(found))

    if missing:
        return None

    return found


def scan_flat_dataset(source: Path):
    """
    扫描 NEU-CLS 平铺格式。
    根据文件名前缀识别类别，例如 Cr_1.bmp、PS_263.bmp。
    """
    class_files = {
        class_name: []
        for class_name in CLASS_ALIASES
    }

    for path in source.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTS:
            continue

        # 文件名示例：Cr_1.bmp
        parts = path.stem.split("_", 1)

        if len(parts) != 2:
            continue

        prefix = parts[0].lower()
        class_name = PREFIX_TO_CLASS.get(prefix)

        if class_name:
            class_files[class_name].append(path)

    # 检查六个类别是否都存在
    missing = [
        name for name, files in class_files.items()
        if not files
    ]

    if missing:
        raise SystemExit(
            "Could not locate images for classes: "
            + ", ".join(missing)
            + f"\nSource inspected: {source}"
        )

    return class_files


def main():
    parser = argparse.ArgumentParser(
        description="Create stratified train/val/test folders from NEU-CLS."
    )

    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Extracted NEU-CLS directory"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/neu")
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(
            f"Source directory does not exist: {args.source}"
        )

    if not args.source.is_dir():
        raise SystemExit(
            f"Source path is not a directory: {args.source}"
        )

    # 优先识别原来的类别目录格式
    class_dirs = find_class_dirs(args.source)

    if class_dirs:
        print("Dataset format: class directories")

        class_files = {
            class_name: sorted(
                p for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTS
            )
            for class_name, folder in class_dirs.items()
        }

    else:
        # 如果不存在类别目录，则尝试识别平铺格式
        print("Dataset format: flat NEU-CLS")

        class_files = scan_flat_dataset(args.source)

    # 删除旧输出目录
    if args.output.exists():
        shutil.rmtree(args.output)

    total = 0

    # 每个类别内部独立切分，保持原有逻辑
    for class_name, files in class_files.items():

        files = sorted(files)

        if len(files) < 10:
            raise SystemExit(
                f"Too few images found for {class_name}: {len(files)}"
            )

        # 70% 训练集，30% 临时集合
        train_files, remainder = train_test_split(
            files,
            test_size=0.30,
            random_state=args.seed,
            shuffle=True
        )

        # 临时集合均分为验证集和测试集
        val_files, test_files = train_test_split(
            remainder,
            test_size=0.50,
            random_state=args.seed,
            shuffle=True
        )

        # 按 ImageFolder 要求的目录结构复制文件
        for split, split_files in (
            ("train", train_files),
            ("val", val_files),
            ("test", test_files)
        ):

            dest = args.output / split / class_name
            dest.mkdir(parents=True, exist_ok=True)

            for i, src in enumerate(split_files):

                target = dest / (
                    f"{class_name}_{i:04d}{src.suffix.lower()}"
                )

                shutil.copy2(src, target)

        print(
            f"{class_name:18s} "
            f"total={len(files):4d} "
            f"train={len(train_files):4d} "
            f"val={len(val_files):4d} "
            f"test={len(test_files):4d}"
        )

        total += len(files)

    print(f"\nPrepared {total} images at: {args.output.resolve()}")

    print(
        "Note: split is stratified by class; "
        "if source images contain near-duplicates or "
        "capture-session grouping, split by source group instead."
    )


if __name__ == "__main__":
    main()
