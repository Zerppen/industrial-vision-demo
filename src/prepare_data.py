import argparse
import random
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

CLASS_ALIASES = {
    "crazing": {"crazing", "cr"},
    "inclusion": {"inclusion", "in"},
    "patches": {"patches", "patch" , "pa"},
    "pitted_surface": {"pitted_surface", "pitted-surface", "pitted surface", "ps"},
    "rolled-in_scale": {"rolled-in_scale", "rolled_in_scale", "rolled-in-scale", "rolled in scale", "rs"},
    "scratches": {"scratches", "scratch", "sc"},
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def normalize(s: str) -> str:
    return " ".join(s.lower().replace("_", " ").replace("-", " ").split())


def find_class_dirs(source: Path):
    found = {}
    candidates = [p for p in source.rglob("*") if p.is_dir()]
    for class_name, aliases in CLASS_ALIASES.items():
        alias_norms = {normalize(a) for a in aliases}
        matches = [p for p in candidates if normalize(p.name) in alias_norms]
        # Prefer the directory containing the largest number of image files.
        matches.sort(key=lambda p: sum(1 for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS), reverse=True)
        if matches:
            found[class_name] = matches[0]
    missing = sorted(set(CLASS_ALIASES) - set(found))
    if missing:
        raise SystemExit(
            "Could not locate class folders: " + ", ".join(missing) +
            f"\nSource inspected: {source}\nExpected six folders named like: " +
            ", ".join(next(iter(v)) for v in CLASS_ALIASES.values())
        )
    return found


def main():
    parser = argparse.ArgumentParser(description="Create stratified train/val/test folders from NEU-CLS class folders.")
    parser.add_argument("--source", required=True, type=Path, help="Extracted NEU-CLS directory")
    parser.add_argument("--output", type=Path, default=Path("data/neu"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(f"Source directory does not exist: {args.source}")

    class_dirs = find_class_dirs(args.source)
    if args.output.exists():
        shutil.rmtree(args.output)

    rng = random.Random(args.seed)
    total = 0
    for class_name, folder in class_dirs.items():
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if len(files) < 10:
            raise SystemExit(f"Too few images found in {folder}: {len(files)}")
        train_files, remainder = train_test_split(files, test_size=0.30, random_state=args.seed, shuffle=True)
        val_files, test_files = train_test_split(remainder, test_size=0.50, random_state=args.seed, shuffle=True)
        for split, split_files in (("train", train_files), ("val", val_files), ("test", test_files)):
            dest = args.output / split / class_name
            dest.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(split_files):
                # Prefix with class and index to avoid duplicate filenames.
                target = dest / f"{class_name}_{i:04d}{src.suffix.lower()}"
                shutil.copy2(src, target)
        print(f"{class_name:18s} total={len(files):4d} train={len(train_files):4d} val={len(val_files):4d} test={len(test_files):4d}")
        total += len(files)
    print(f"\nPrepared {total} images at: {args.output.resolve()}")
    print("Note: split is stratified by class; if source images contain near-duplicates or capture-session grouping, split by source group instead.")


if __name__ == "__main__":
    main()
