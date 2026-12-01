"""weightseg: one U-Net, three cross-entropy class weightings, everything else equal.

The study asks whether weighting the loss by class frequency buys recall on the
rare classes of a five-class segmentation task and what it costs in precision.

Labels: 0 background (every other category), 1 person, 2 car, 3 chair, 4 clock.

Arms (the only thing that differs between them is the weight vector of the loss):
    flat    every class weight is 1
    root    sqrt(background share / class share)
    capped  background share / class share, limited to Plan.weight_cap

The notebook calls the stages in this order:
    load_tables, build_label_maps, load_frames, image_stats   read and decode
    hamming_table, near_duplicate_groups, balanced_split      screen and split
    loss_weights, time_pilot, fit_all                         train
    choose_arm, score_test, paired_bootstrap                  select, then test
    score_comparator, segment_image, pack_evidence            reference, inference, package
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pycocotools import mask as rle_tools
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as TF

LABELS = ("background", "person", "car", "chair", "clock")
FOREGROUND = LABELS[1:]
SHARED3 = ("person", "car", "chair")          # classes with enough test support to compare safely
N_LABELS = len(LABELS)
ARM_NAMES = {"flat": "Uniform", "root": "Square-root inverse", "capped": "Capped inverse"}
COLOURS = {"background": (0, 0, 0), "person": (204, 51, 119), "car": (0, 119, 187),
           "chair": (0, 153, 136), "clock": (238, 153, 51)}
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet statistics of the encoder
DATA_ZIP = "RMDS_segmentation_dataset_semA_2026.zip"
SEARCH_ROOTS = (Path("."), Path("/content"))
EVIDENCE = Path("evidence")
RUNS = EVIDENCE / "runs"
FIGURES = EVIDENCE / "figures"
CHECKPOINTS = Path("checkpoints")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
ENCODER_STRIDE = 32                          # ResNet-18 halves the resolution five times


# --------------------------------------------------------------------------- plan
@dataclasses.dataclass(frozen=True)
class Plan:
    """Every setting of the study in one place; its fingerprint decides whether a saved run may be reused."""

    arms: tuple = ("flat", "root", "capped")
    control: str = "flat"
    seeds: tuple = (211, 223, 227)
    split_seed: int = 2311
    split_shares: tuple = (0.70, 0.15, 0.15)
    split_trials: int = 3000          # random candidate splits scored for class balance
    min_clock_images: int = 7         # floor for clock images in validation and in test
    hash_grid: int = 16               # average hash on a grid by grid grey thumbnail
    hash_max_bits: int = 12           # images this close in Hamming distance stay in one split
    short_side: int = 384             # images are scaled so the shorter side has this many pixels
    crop: int = 256                   # side of the square training crop
    zoom: tuple = (0.75, 1.33)        # random scale applied before cropping
    focus_prob: float = 0.5           # share of crops forced to contain a labelled object
    flip_prob: float = 0.5
    colour_shift: float = 0.2         # brightness, contrast and saturation move by up to this fraction
    batch: int = 8
    epochs: int = 36
    updates_per_epoch: int = 120
    warmup_epochs: int = 2
    lr_encoder: float = 2e-4
    lr_decoder: float = 1e-3
    weight_decay: float = 1e-4
    weight_cap: float = 100.0         # ceiling of the capped arm, relative to background
    workers: int = 2
    bootstrap_reps: int = 2000
    bootstrap_seed: int = 2333
    pilot_updates: int = 20
    probe_share: float = 0.03         # predicted share of an image that flags a possibly unlabelled object
    time_budget_min: int = 150

    def __post_init__(self):
        if self.zoom[0] * self.short_side < self.crop:
            raise ValueError("the smallest zoom must leave the image at least as large as the crop")
        if self.control not in self.arms or abs(sum(self.split_shares) - 1) > 1e-9:
            raise ValueError("the control must be one of the arms and the split shares must sum to one")

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()[:16]


@dataclasses.dataclass
class Corpus:
    """Everything decoded from the dataset, kept in memory for the whole session."""

    source: Path
    images: pd.DataFrame      # one row per image id: file name, height, width, path inside the source
    anns: pd.DataFrame        # one row per annotation
    masks: dict               # image id to label map at the original size
    frames: dict              # image id to RGB array at the working size
    maps: dict                # image id to label map at the working size
    stats: pd.DataFrame       # per-image pixel counts per label
    split: dict               # train, val and test image ids


# --------------------------------------------------------------------------- small helpers
def to_builtin(value):
    """Turn numpy scalars, arrays, tuples and NaN into plain JSON values (NaN becomes null)."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [to_builtin(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    return value


def save_json(value, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(to_builtin(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Seed every generator the run touches and ask cuDNN for repeatable kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def describe_environment(device: torch.device) -> dict:
    """Exact versions and hardware of this session, so the evidence says what produced it."""
    packages = ("torch", "torchvision", "numpy", "pandas", "matplotlib", "pillow", "pycocotools")
    return {"python": platform.python_version(), "system": platform.system(),
            "packages": {name: importlib.metadata.version(name) for name in packages},
            "device": device.type,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
            "cuda": torch.version.cuda if device.type == "cuda" else None}


def start_session(plan: Plan, device: torch.device, start_clean: bool) -> None:
    """Create the output folders; with start_clean the two folders this notebook writes are removed first."""
    if start_clean:
        for folder in (EVIDENCE, CHECKPOINTS):
            shutil.rmtree(folder, ignore_errors=True)
    for folder in (RUNS, FIGURES, CHECKPOINTS):
        folder.mkdir(parents=True, exist_ok=True)
    save_json({**dataclasses.asdict(plan), "fingerprint": plan.fingerprint(), "labels": LABELS,
               "arm_names": ARM_NAMES}, EVIDENCE / "plan.json")
    save_json(describe_environment(device), EVIDENCE / "environment.json")


# --------------------------------------------------------------------------- reading the dataset
def _is_clutter(inner: str) -> bool:
    """Hidden files and tool folders that some archivers add next to the data."""
    return any(part.startswith((".", "__")) for part in Path(inner).parts)


def find_dataset(roots=SEARCH_ROOTS):
    """Return the dataset ZIP or an extracted folder (annotations.json beside images/), or None."""
    for root in roots:
        if not root.is_dir():
            continue
        if (root / DATA_ZIP).is_file():
            return root / DATA_ZIP
        for ann in [root / "annotations.json", *sorted(root.glob("*/annotations.json"))]:
            if ann.is_file() and (ann.parent / "images").is_dir():
                return ann.parent
    return None


def _listing(source: Path) -> list:
    if source.is_dir():
        return [p.relative_to(source).as_posix() for p in sorted(source.rglob("*")) if p.is_file()]
    with zipfile.ZipFile(source) as archive:
        return [n for n in archive.namelist() if not n.endswith("/")]


def _read(source: Path, inner: str) -> bytes:
    if source.is_dir():
        return (source / inner).read_bytes()
    with zipfile.ZipFile(source) as archive:
        return archive.read(inner)


def segmentation_kind(seg) -> str:
    if isinstance(seg, list):
        return "polygon"
    return "rle_uncompressed" if isinstance(seg["counts"], list) else "rle_compressed"


def load_tables(source: Path):
    """Read annotations.json into two DataFrames: images (indexed by id) and annotations.

    Only the four exact category names become labels 1 to 4. Every other category is
    kept in the table with label 0 so the audit can show what was sent to background.
    """
    inner = [n for n in _listing(source) if not _is_clutter(n)]
    found = [n for n in inner if Path(n).name == "annotations.json"]
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one annotations.json in {source.name}, found {len(found)}")
    coco = json.loads(_read(source, found[0]))
    where = {Path(n).name: n for n in inner if Path(n).suffix.lower() in IMAGE_SUFFIXES}
    images = pd.DataFrame(coco["images"]).rename(columns={"id": "image_id"}).set_index("image_id").sort_index()
    images["inner"] = images["file_name"].map(where)
    if images["inner"].isna().any():
        raise FileNotFoundError(f"{int(images['inner'].isna().sum())} image records have no file in {source.name}")
    names = {c["id"]: c["name"] for c in coco["categories"]}
    label_of = {cid: FOREGROUND.index(name) + 1 for cid, name in names.items() if name in FOREGROUND}
    if sorted(label_of.values()) != list(range(1, N_LABELS)):
        raise ValueError(f"the four target categories were not each found once: {label_of}")
    rows = [{"ann_id": a["id"], "image_id": a["image_id"], "category": names[a["category_id"]],
             "label": label_of.get(a["category_id"], 0), "kind": segmentation_kind(a["segmentation"]),
             "parts": len(a["segmentation"]) if isinstance(a["segmentation"], list) else 1,
             "crowd": int(a.get("iscrowd", 0)), "stored_area": float(a.get("area") or 0),
             "has_box": bool(a.get("bbox")), "segmentation": a["segmentation"]} for a in coco["annotations"]]
    return images, pd.DataFrame(rows)


def read_rgb(source: Path, images: pd.DataFrame, image_id: int) -> np.ndarray:
    row = images.loc[image_id]
    picture = Image.open(io.BytesIO(_read(source, row["inner"]))).convert("RGB")
    if picture.size != (row["width"], row["height"]):
        raise ValueError(f"image {image_id}: the file is {picture.size}, the record says {(row['width'], row['height'])}")
    return np.array(picture)             # a copy, so torch can wrap it without a read-only warning


def decode_instance(seg, height: int, width: int) -> np.ndarray:
    """One annotation as a boolean mask at the image's own size, whichever of the three encodings it uses."""
    kind = segmentation_kind(seg)
    if kind == "polygon":
        rings = [ring for ring in seg if len(ring) >= 6]
        if not rings:
            return np.zeros((height, width), bool)
        encoded = rle_tools.merge(rle_tools.frPyObjects(rings, height, width))
    else:
        if list(seg["size"]) != [height, width]:
            raise ValueError(f"run-length size {seg['size']} does not match the image {(height, width)}")
        if kind == "rle_uncompressed":
            encoded = rle_tools.frPyObjects(seg, height, width)
        else:
            counts = seg["counts"]
            encoded = {"size": [height, width], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
    return rle_tools.decode(encoded).astype(bool)


def build_label_maps(images: pd.DataFrame, anns: pd.DataFrame):
    """Paint the target annotations of every image into one label map.

    Where two target classes claim the same pixel the smaller instance wins, because a
    small object in front of a large one (a clock on a person's wrist, a chair in front
    of a car) would otherwise vanish. Instances are painted from largest to smallest and
    equal areas in annotation id order. The same maps are used for training and scoring.
    Returns the maps, the annotation table with the decoded pixel count added, and the
    number of pixels claimed by more than one target class.
    """
    anns = anns.copy()
    anns["decoded_px"] = 0
    masks, contested = {}, 0
    targets = {image_id: part for image_id, part in anns[anns["label"] > 0].groupby("image_id")}
    for image_id, row in images.iterrows():
        height, width = int(row["height"]), int(row["width"])
        canvas = np.zeros((height, width), np.uint8)
        claims = np.zeros((height, width), np.uint8)
        shapes = []
        for index, ann in targets.get(image_id, anns.iloc[:0]).iterrows():
            shape = decode_instance(ann["segmentation"], height, width)
            anns.at[index, "decoded_px"] = int(shape.sum())
            shapes.append((-int(shape.sum()), ann["ann_id"], int(ann["label"]), shape))
        for label in range(1, N_LABELS):
            members = [s[3] for s in shapes if s[2] == label]
            if members:
                claims += np.logical_or.reduce(members).astype(np.uint8)
        for _, _, label, shape in sorted(shapes, key=lambda s: s[:2]):
            canvas[shape] = label
        contested += int((claims > 1).sum())
        masks[image_id] = canvas
    return masks, anns, contested


def working_size(height: int, width: int, short_side: int) -> tuple:
    """Size at which the network sees an image: shorter side near short_side, both sides multiples of the stride."""
    scale, step = short_side / min(height, width), ENCODER_STRIDE
    return max(step, round(height * scale / step) * step), max(step, round(width * scale / step) * step)


def average_hash(rgb: np.ndarray, grid: int) -> np.ndarray:
    """Bits of an average hash: which cells of a grey grid thumbnail are brighter than its mean."""
    thumb = np.asarray(Image.fromarray(rgb).convert("L").resize((grid, grid), Image.Resampling.BOX), np.float32)
    return (thumb > thumb.mean()).ravel()


def load_frames(source: Path, images: pd.DataFrame, masks: dict, plan: Plan):
    """Read every JPEG once: keep it at the working size, resize its label map to match, and hash it."""
    frames, maps, bits = {}, {}, []
    for image_id, row in images.iterrows():
        rgb = read_rgb(source, images, image_id)
        height, width = working_size(row["height"], row["width"], plan.short_side)
        frames[image_id] = np.array(Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR))
        maps[image_id] = np.array(Image.fromarray(masks[image_id]).resize((width, height), Image.Resampling.NEAREST))
        bits.append(average_hash(rgb, plan.hash_grid))
    return frames, maps, np.stack(bits)


def image_stats(images: pd.DataFrame, masks: dict, maps: dict) -> pd.DataFrame:
    """Pixel counts per label for every image, at the original size and at the working size."""
    native = np.stack([np.bincount(masks[i].ravel(), minlength=N_LABELS) for i in images.index])
    small = np.stack([np.bincount(maps[i].ravel(), minlength=N_LABELS) for i in images.index])
    stats = images[["file_name", "height", "width"]].copy()
    for k, name in enumerate(LABELS):
        stats[f"px_{name}"] = native[:, k]
        stats[f"work_px_{name}"] = small[:, k]
    return stats


def audit_tables(images: pd.DataFrame, anns: pd.DataFrame, stats: pd.DataFrame, contested: int):
    """Facts about the raw annotations that the pre-processing has to cope with."""
    target = anns[anns["label"] > 0]
    grouped = target.groupby("category")
    table = pd.DataFrame({
        "label": grouped["label"].first(),
        "annotations": grouped.size(),
        "images": grouped["image_id"].nunique(),
        "polygon": grouped["kind"].agg(lambda k: int((k == "polygon").sum())),
        "rle compressed": grouped["kind"].agg(lambda k: int((k == "rle_compressed").sum())),
        "rle uncompressed": grouped["kind"].agg(lambda k: int((k == "rle_uncompressed").sum())),
        "multipart polygons": grouped["parts"].agg(lambda p: int((p > 1).sum())),
        "crowd": grouped["crowd"].sum(),
        "empty box": grouped["has_box"].agg(lambda b: int((~b).sum())),
        "decoded to nothing": grouped["decoded_px"].agg(lambda p: int((p == 0).sum())),
    }).sort_values("label")
    stored = target[target["stored_area"] > 0]
    off = (stored["decoded_px"] - stored["stored_area"]).abs() > 0.1 * stored["stored_area"]
    foreground_px = stats[[f"px_{name}" for name in FOREGROUND]].sum(axis=1)
    facts = {"image records": len(images), "annotations": len(anns),
             "categories in the file": int(anns["category"].nunique()),
             "categories sent to background": sorted(set(anns.loc[anns["label"] == 0, "category"])),
             "pixels claimed by two target classes": contested,
             "stored area differs from decoded area by more than a tenth": int(off.sum()),
             "images without any target pixel": int((foreground_px == 0).sum()),
             "distinct image sizes": int(len(set(zip(stats["height"], stats["width"]))))}
    return table, facts


# --------------------------------------------------------------------------- duplicates and split
def hamming_table(bits: np.ndarray) -> np.ndarray:
    """Pairwise count of differing hash bits, with the diagonal pushed out of reach."""
    on = bits.astype(np.int32)
    distance = on @ (1 - on).T + (1 - on) @ on.T
    np.fill_diagonal(distance, bits.shape[1] + 1)
    return distance


def near_duplicate_groups(distance: np.ndarray, ids, max_bits: int) -> list:
    """Sets of images linked by chains of near-identical hashes (flood fill over the close pairs)."""
    ids = list(ids)
    close = distance <= max_bits
    unseen, groups = set(range(len(ids))), []
    while unseen:
        frontier, members = [unseen.pop()], []
        while frontier:
            node = frontier.pop()
            members.append(ids[node])
            linked = [j for j in np.flatnonzero(close[node]) if j in unseen]
            unseen.difference_update(linked)
            frontier.extend(linked)
        if len(members) > 1:
            groups.append(sorted(members))
    return sorted(groups)


def nearest_pairs(distance: np.ndarray, ids, count: int) -> pd.DataFrame:
    """The closest image pairs by hash distance, for a look by eye."""
    ids = np.asarray(list(ids))
    upper = np.triu_indices(len(ids), k=1)
    order = np.argsort(distance[upper], kind="stable")[:count]
    return pd.DataFrame({"image a": ids[upper[0][order]], "image b": ids[upper[1][order]],
                         "bits apart": distance[upper][order]})


def balanced_split(stats: pd.DataFrame, groups: list, plan: Plan) -> dict:
    """Search seeded random splits by image and keep the one closest to the target shares.

    Near-duplicate groups move as one unit. Clock units and the rest are shuffled
    separately so each candidate has its share of clock images. A candidate is scored
    by how far each split's share of class images and class pixels is from the target
    share, with clock pixels counted twice, plus how much of the clock pixels of
    validation and of test sits in one image. The lowest score wins.
    """
    unit_of = {image_id: image_id for image_id in stats.index}
    for group in groups:
        unit_of.update({image_id: group[0] for image_id in group})
    pixels = stats[[f"px_{name}" for name in FOREGROUND]].to_numpy(float)
    per_unit = pd.DataFrame(np.hstack([np.ones((len(stats), 1)), pixels > 0, pixels]), index=stats.index)
    units = per_unit.groupby(pd.Series(unit_of)).sum()
    biggest_clock = stats["px_clock"].groupby(pd.Series(unit_of)).max().reindex(units.index).to_numpy(float)
    sizes, features = units[0].to_numpy(), units.drop(columns=0).to_numpy()
    emphasis = np.ones(features.shape[1])
    emphasis[-1] = 2.0
    clock_column = FOREGROUND.index("clock")           # the presence columns come first, in class order
    has_clock = features[:, clock_column] > 0
    shares = np.asarray(plan.split_shares)
    edges = np.cumsum(shares)[:-1]

    def deal(members, rng):
        order = rng.permutation(members)
        filled = (np.cumsum(sizes[order]) - sizes[order] / 2) / sizes[order].sum()
        return order, np.searchsorted(edges, filled)

    rng = np.random.default_rng(plan.split_seed)
    best = (np.inf, None)
    for _ in range(plan.split_trials):
        side = np.empty(len(units), int)
        for stratum in (np.flatnonzero(has_clock), np.flatnonzero(~has_clock)):
            order, where = deal(stratum, rng)
            side[order] = where
        totals = np.stack([features[side == s].sum(axis=0) for s in range(len(shares))])
        if totals[1:, clock_column].min() < plan.min_clock_images:
            continue
        got, clock_px = totals / features.sum(axis=0), totals[:, -1]
        concentration = [biggest_clock[side == s].max() / clock_px[s] for s in (1, 2)]
        score = float((np.abs(got - shares[:, None]) / shares[:, None] * emphasis).sum() + sum(concentration))
        if score < best[0]:
            best = (score, side.copy())
    if best[1] is None:
        raise RuntimeError("no candidate split met the clock image floor; raise split_trials")
    side_of_unit = dict(zip(units.index, best[1]))
    parts = {name: sorted(int(i) for i in stats.index if side_of_unit[unit_of[i]] == s)
             for s, name in enumerate(("train", "val", "test"))}
    return {**parts, "seed": plan.split_seed, "trials": plan.split_trials, "objective": best[0],
            "duplicate_groups": groups}


def check_split(split: dict, stats: pd.DataFrame, groups: list, plan: Plan) -> None:
    """Stop the notebook if the split leaks, loses an image, breaks a duplicate group or starves clock."""
    parts = [set(split[name]) for name in ("train", "val", "test")]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2]), "splits overlap"
    assert set().union(*parts) == set(stats.index), "the split does not cover every image exactly"
    for group in groups:
        assert sum(bool(set(group) & part) for part in parts) == 1, "a duplicate group is spread over splits"
    for name in ("val", "test"):
        clock_images = int((stats.loc[split[name], "px_clock"] > 0).sum())
        assert clock_images >= plan.min_clock_images, f"{name} has only {clock_images} clock images"


def split_table(split: dict, stats: pd.DataFrame) -> pd.DataFrame:
    """Per split and class: images containing the class, their share, pixel share and clock concentration."""
    rows = []
    for name in ("train", "val", "test"):
        part = stats.loc[split[name]]
        total_px = float((part["height"] * part["width"]).sum())
        for label in FOREGROUND:
            px = part[f"px_{label}"]
            rows.append({"split": name, "class": label, "images in split": len(part),
                         "images with class": int((px > 0).sum()),
                         "image share %": 100 * float((px > 0).mean()),
                         "pixel share %": 100 * float(px.sum()) / total_px,
                         "largest image share of class pixels %": 100 * float(px.max()) / max(float(px.sum()), 1.0)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- class weights
def pixel_shares(stats: pd.DataFrame, ids) -> np.ndarray:
    """Share of all pixels held by each label over the given images, at the original size."""
    counts = stats.loc[list(ids), [f"px_{name}" for name in LABELS]].sum().to_numpy(float)
    return counts / counts.sum()


def loss_weights(shares: np.ndarray, plan: Plan) -> pd.DataFrame:
    """Weight vectors of the three arms from training pixel shares, with background fixed at 1."""
    inverse = shares[0] / shares
    table = pd.DataFrame({"train pixel share %": 100 * shares, "uncapped inverse": inverse,
                          "flat": np.ones(N_LABELS), "root": np.sqrt(inverse),
                          "capped": np.minimum(inverse, plan.weight_cap)}, index=list(LABELS))
    return table[["train pixel share %", "uncapped inverse", *plan.arms]]


# --------------------------------------------------------------------------- training samples
class CropStream(Dataset):
    """Training crops addressed by a ticket number, so a seed fixes the whole stream.

    Ticket t always yields the same image with the same zoom, window, flip and colour
    shift for a given seed, whatever the arm and however many loader workers there are.
    That is what keeps the augmentation identical between the arms being compared.
    A fixed share of the crops (Plan.focus_prob) is placed so that they contain a pixel of a
    class drawn evenly from the classes present, which keeps small objects in view.
    """

    def __init__(self, frames: dict, maps: dict, ids, plan: Plan, seed: int):
        self.frames = [frames[i] for i in ids]
        self.maps = [maps[i] for i in ids]
        self.plan, self.seed = plan, seed
        total = plan.epochs * plan.updates_per_epoch * plan.batch
        rng = np.random.default_rng([seed, 0])
        passes = math.ceil(total / len(self.frames))
        self.order = np.concatenate([rng.permutation(len(self.frames)) for _ in range(passes)])[:total]

    def __len__(self) -> int:
        return len(self.order)

    def _window(self, target: torch.Tensor, rng) -> tuple:
        height, width = target.shape[-2:]
        side = self.plan.crop
        present = torch.unique(target)
        present = present[present > 0]
        if len(present) and rng.random() < self.plan.focus_prob:
            rows, cols = torch.nonzero(target == present[rng.integers(len(present))], as_tuple=True)
            pick = rng.integers(len(rows))
            row, col = int(rows[pick]), int(cols[pick])
            top = rng.integers(max(0, row - side + 1), min(row, height - side) + 1)
            left = rng.integers(max(0, col - side + 1), min(col, width - side) + 1)
        else:
            top, left = rng.integers(0, height - side + 1), rng.integers(0, width - side + 1)
        return int(top), int(left)

    def __getitem__(self, ticket: int):
        plan = self.plan
        rng = np.random.default_rng([self.seed, 1, int(ticket)])
        which = self.order[ticket]
        image = tv_tensors.Image(torch.from_numpy(self.frames[which]).permute(2, 0, 1))
        target = tv_tensors.Mask(torch.from_numpy(self.maps[which]))
        zoom = rng.uniform(*plan.zoom)
        size = [max(plan.crop, round(image.shape[-2] * zoom)), max(plan.crop, round(image.shape[-1] * zoom))]
        image = TF.resize(image, size, antialias=True)
        target = TF.resize(target, size)                      # masks are resized by nearest neighbour
        top, left = self._window(target, rng)
        image = TF.crop(image, top, left, plan.crop, plan.crop)
        target = TF.crop(target, top, left, plan.crop, plan.crop)
        if rng.random() < plan.flip_prob:
            image, target = TF.horizontal_flip(image), TF.horizontal_flip(target)
        low, high = 1 - plan.colour_shift, 1 + plan.colour_shift
        image = TF.adjust_brightness(image, rng.uniform(low, high))
        image = TF.adjust_contrast(image, rng.uniform(low, high))
        image = TF.adjust_saturation(image, rng.uniform(low, high))
        image = TF.normalize(TF.to_dtype(image, torch.float32, scale=True), PIXEL_MEAN, PIXEL_STD)
        return image.as_subclass(torch.Tensor), target.as_subclass(torch.Tensor).long()


def stream_shares(stream: CropStream, samples: int) -> tuple:
    """What the loss is actually fed over the first tickets of a crop stream.

    Returns the share of pixels per label and the share of crops that contain each label.
    The second number matters for small classes: a class can stay a tiny share of the
    pixels and still be present in enough crops to be learned.
    """
    counts, present = np.zeros(N_LABELS), np.zeros(N_LABELS)
    samples = min(samples, len(stream))
    for ticket in range(samples):
        seen = np.bincount(stream[ticket][1].numpy().ravel(), minlength=N_LABELS)
        counts += seen
        present += seen > 0
    return counts / counts.sum(), present / samples


def frame_tensor(frame: np.ndarray, device: torch.device) -> torch.Tensor:
    """Evaluation transform: the working-size RGB frame, scaled to 0..1 and normalised, as a batch of one."""
    pixels = torch.from_numpy(np.ascontiguousarray(frame)).to(device).permute(2, 0, 1).float() / 255
    mean = torch.tensor(PIXEL_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(PIXEL_STD, device=device).view(3, 1, 1)
    return ((pixels - mean) / std).unsqueeze(0)


# --------------------------------------------------------------------------- model
def _conv_unit(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Fuse(nn.Module):
    """One decoder step: enlarge the deep map to the skip map's size, join them, convolve twice."""

    def __init__(self, c_deep: int, c_skip: int, c_out: int):
        super().__init__()
        self.mix = nn.Sequential(_conv_unit(c_deep + c_skip, c_out), _conv_unit(c_out, c_out))

    def forward(self, deep: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.mix(torch.cat([deep, skip], dim=1))


class ResNetUNet(nn.Module):
    """U-Net decoder on a ResNet-18 encoder with one logit map per label."""

    def __init__(self, imagenet: bool = True, n_out: int = N_LABELS):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if imagenet else None
        net = torchvision.models.resnet18(weights=weights)
        self.encoder = nn.ModuleDict({"s2": nn.Sequential(net.conv1, net.bn1, net.relu),
                                      "s4": nn.Sequential(net.maxpool, net.layer1),
                                      "s8": net.layer2, "s16": net.layer3, "s32": net.layer4})
        self.decoder = nn.ModuleList([Fuse(512, 256, 256), Fuse(256, 128, 128), Fuse(128, 64, 64), Fuse(64, 64, 48)])
        self.head = nn.Sequential(_conv_unit(48, 32), nn.Conv2d(32, n_out, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for stage in self.encoder.values():
            x = stage(x)
            skips.append(x)
        y = skips.pop()
        for fuse in self.decoder:
            y = fuse(y, skips.pop())
        return F.interpolate(self.head(y), scale_factor=2, mode="bilinear", align_corners=False)

    def optimiser_groups(self, plan: Plan) -> list:
        """The pretrained encoder moves at a lower rate than the freshly initialised decoder and head."""
        fresh = [*self.decoder.parameters(), *self.head.parameters()]
        return [{"params": list(self.encoder.parameters()), "lr": plan.lr_encoder},
                {"params": fresh, "lr": plan.lr_decoder}]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- metrics
def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Elementwise top / bottom, NaN where the denominator is zero (an undefined score, not a zero)."""
    out = np.full(np.broadcast(top, bottom).shape, np.nan)
    np.divide(top, bottom, out=out, where=bottom > 0)
    return out


def score_arrays(confusion: np.ndarray) -> dict:
    """IoU, Dice, precision and recall per label from confusion counts with shape (..., true, predicted)."""
    confusion = np.asarray(confusion, float)
    hit = np.diagonal(confusion, axis1=-2, axis2=-1)
    true, predicted = confusion.sum(-1), confusion.sum(-2)
    return {"iou": _ratio(hit, true + predicted - hit), "dice": _ratio(2 * hit, true + predicted),
            "precision": _ratio(hit, predicted), "recall": _ratio(hit, true)}


def class_scores(confusion: np.ndarray) -> pd.DataFrame:
    """Per-label table plus two mean rows: fg4 (all four targets) and fg3 (person, car, chair).

    A mean row is NaN when any of its members is undefined, so two runs are never
    compared on means taken over different sets of classes.
    """
    scores = score_arrays(confusion)
    table = pd.DataFrame(scores, index=list(LABELS))
    table["true_px"], table["pred_px"] = confusion.sum(1), confusion.sum(0)
    for name, members in (("fg4", FOREGROUND), ("fg3", SHARED3)):
        table.loc[name] = table.loc[list(members)].mean(skipna=False)
        table.loc[name, ["true_px", "pred_px"]] = table.loc[list(members), ["true_px", "pred_px"]].sum()
    return table


def guarded_fg_miou(per_image: np.ndarray) -> float:
    """Selection score: the lowest four-class mean IoU left after removing any one clock image.

    Clock has so few validation images that the plain mean IoU can be carried by a
    single large clock. Taking the minimum over leave-one-clock-image-out totals means
    the score only counts clock skill that survives without the most helpful image.
    """
    total = per_image.sum(0)
    clock = N_LABELS - 1
    holders = np.flatnonzero(per_image[:, clock, :].sum(-1) > 0)
    candidates = np.stack([total] + [total - per_image[j] for j in holders])
    means = score_arrays(candidates)["iou"][:, 1:].mean(-1)
    finite = means[np.isfinite(means)]
    return float(finite.min()) if len(finite) else 0.0


def per_image_fg_iou(per_image: np.ndarray) -> np.ndarray:
    """One number per image: mean IoU over the target classes that are labelled or predicted in it."""
    iou = score_arrays(per_image)["iou"][:, 1:]
    defined = np.isfinite(iou)
    return _ratio(np.where(defined, iou, 0.0).sum(-1), defined.sum(-1))


@torch.no_grad()
def forward_labels(model: nn.Module, frame: np.ndarray, size: tuple, device: torch.device) -> torch.Tensor:
    """Predicted label map for one working-size frame, with the logits enlarged to `size` before the argmax."""
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(frame_tensor(frame, device))
    return F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False).argmax(1)[0]


def image_confusions(model: nn.Module, corpus: Corpus, ids, device: torch.device) -> np.ndarray:
    """One 5x5 confusion matrix per image, counted against the label map at the original image size."""
    model.eval()
    tables = []
    for image_id in ids:
        truth = torch.from_numpy(corpus.masks[image_id]).to(device).long()
        guess = forward_labels(model, corpus.frames[image_id], tuple(truth.shape), device)
        tables.append(torch.bincount((truth * N_LABELS + guess).flatten(), minlength=N_LABELS ** 2)
                      .reshape(N_LABELS, N_LABELS).cpu().numpy())
    return np.stack(tables)


# --------------------------------------------------------------------------- training
def run_tag(arm: str, seed: int) -> str:
    return f"{arm}-s{seed}"


def run_stamp(plan: Plan, split: dict) -> str:
    """Identity of a run's configuration: the plan and the exact image ids of the split."""
    ids = json.dumps([split[name] for name in ("train", "val", "test")])
    return hashlib.sha256((plan.fingerprint() + ids).encode()).hexdigest()[:16]


def make_schedule(optimiser, plan: Plan):
    """Linear warm-up from a twentieth of the rate, then a cosine decay to zero, stepped every update."""
    total = plan.epochs * plan.updates_per_epoch
    warm = min(plan.warmup_epochs * plan.updates_per_epoch, total // 2)
    if warm == 0:
        return CosineAnnealingLR(optimiser, T_max=total)
    return SequentialLR(optimiser, [LinearLR(optimiser, start_factor=0.05, total_iters=warm),
                                    CosineAnnealingLR(optimiser, T_max=total - warm)], milestones=[warm])


def make_loader(corpus: Corpus, plan: Plan, seed: int, device: torch.device) -> DataLoader:
    stream = CropStream(corpus.frames, corpus.maps, corpus.split["train"], plan, seed)
    return DataLoader(stream, batch_size=plan.batch, shuffle=False, drop_last=True,
                      num_workers=plan.workers, pin_memory=device.type == "cuda")


def train_step(model, batch, weight, optimiser, scaler, schedule, device) -> float:
    """One update of weighted cross-entropy; the weight vector is the only thing an arm changes."""
    images, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
    optimiser.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        loss = F.cross_entropy(model(images), targets, weight=weight)
    scaler.scale(loss).backward()
    scaler.step(optimiser)
    scaler.update()
    schedule.step()
    return float(loss.detach())


def _training_kit(plan: Plan, class_weights, device: torch.device):
    model = ResNetUNet().to(device)
    optimiser = torch.optim.AdamW(model.optimiser_groups(plan), weight_decay=plan.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    weight = torch.as_tensor(np.asarray(class_weights), dtype=torch.float32, device=device)
    return model, optimiser, make_schedule(optimiser, plan), scaler, weight


def epoch_line(tag: str, row: dict) -> str:
    return (f"{tag:>14} epoch {row['epoch']:>2}  loss {row['loss']:.3f}  val guarded {row['guarded']:.3f}  "
            f"fg4 {_show(row['fg4'])}  fg3 {_show(row['fg3'])}  clock IoU {_show(row['iou']['clock'])}  "
            f"clock recall {_show(row['recall']['clock'])}  {row['seconds']:.0f}s")


def _show(value) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{value:.3f}"


def fit_one(arm: str, seed: int, plan: Plan, corpus: Corpus, class_weights, device: torch.device, say=print) -> dict:
    """Train one arm with one seed, validate every epoch and keep the best checkpoint.

    A finished run saved in this working folder is reused only if its stamp equals the
    current plan and split; its full epoch log is printed again so the evidence stays
    visible. The best epoch is the one with the highest guarded validation score.
    """
    tag, stamp = run_tag(arm, seed), run_stamp(plan, corpus.split)
    folder, weights_file = RUNS / tag, CHECKPOINTS / f"{tag}.pt"
    record = folder / "history.json"
    if record.is_file() and weights_file.is_file():
        saved = load_json(record)
        if saved.get("stamp") == stamp and saved.get("finished"):
            say(f"{tag}: finished run with the same configuration stamp found in this folder, log replayed below")
            for row in saved["epochs"]:
                say(epoch_line(tag, row))
            return saved
    folder.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model, optimiser, schedule, scaler, weight = _training_kit(plan, class_weights, device)
    batches = iter(make_loader(corpus, plan, seed, device))
    history = {"arm": arm, "seed": seed, "stamp": stamp, "finished": False, "class_weights": list(class_weights),
               "best_epoch": 0, "best_guarded": -1.0, "epochs": []}
    began = time.perf_counter()
    for epoch in range(1, plan.epochs + 1):
        tick = time.perf_counter()
        model.train()
        losses = [train_step(model, next(batches), weight, optimiser, scaler, schedule, device)
                  for _ in range(plan.updates_per_epoch)]
        per_image = image_confusions(model, corpus, corpus.split["val"], device)
        table = class_scores(per_image.sum(0))
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "guarded": guarded_fg_miou(per_image),
               "fg4": table.loc["fg4", "iou"], "fg3": table.loc["fg3", "iou"],
               "iou": table.loc[list(FOREGROUND), "iou"].to_dict(),
               "recall": table.loc[list(FOREGROUND), "recall"].to_dict(),
               "seconds": time.perf_counter() - tick}
        row = to_builtin(row)
        history["epochs"].append(row)
        if row["guarded"] > history["best_guarded"]:
            history.update(best_epoch=epoch, best_guarded=row["guarded"])
            torch.save({"model": model.state_dict(), "arm": arm, "seed": seed, "epoch": epoch,
                        "short_side": plan.short_side, "labels": LABELS, "stamp": stamp}, weights_file)
            np.savez_compressed(folder / "val_confusions.npz", ids=np.asarray(corpus.split["val"]), per_image=per_image)
        say(epoch_line(tag, row))
    history.update(finished=True, minutes=(time.perf_counter() - began) / 60)
    save_json(history, record)
    return history


def fit_all(plan: Plan, corpus: Corpus, weights: pd.DataFrame, device: torch.device, say=print) -> None:
    """Every arm with every seed, one after the other, each from the same initial weights per seed."""
    began = time.perf_counter()
    for arm in plan.arms:
        for seed in plan.seeds:
            fit_one(arm, seed, plan, corpus, weights[arm].to_numpy(), device, say)
    say(f"all {len(plan.arms) * len(plan.seeds)} runs done, {(time.perf_counter() - began) / 60:.1f} min in this cell")


def time_pilot(plan: Plan, corpus: Corpus, class_weights, device: torch.device, session_began: float) -> dict:
    """Time a few real updates and a slice of validation, then project the cost of the whole notebook."""
    set_seed(plan.seeds[0])
    model, optimiser, schedule, scaler, weight = _training_kit(plan, class_weights, device)
    batches = iter(make_loader(corpus, plan, plan.seeds[0], device))
    model.train()
    warm = min(3, plan.pilot_updates - 1)                    # the first updates include start-up cost
    for step in range(plan.pilot_updates):
        if step == warm:
            tick = time.perf_counter()
        loss = train_step(model, next(batches), weight, optimiser, scaler, schedule, device)
    per_update = (time.perf_counter() - tick) / (plan.pilot_updates - warm)
    probe = corpus.split["val"][:16]
    tick = time.perf_counter()
    image_confusions(model, corpus, probe, device)
    per_image = (time.perf_counter() - tick) / len(probe)
    runs = len(plan.arms) * len(plan.seeds)
    training = runs * plan.epochs * (plan.updates_per_epoch * per_update + len(corpus.split["val"]) * per_image)
    testing = (runs + 1) * len(corpus.split["test"]) * per_image
    spent = time.perf_counter() - session_began
    with torch.no_grad():
        shape = tuple(model(frame_tensor(corpus.frames[probe[0]], device)).shape)
    return {"logits shape": shape,
            "parameters": count_parameters(model), "last pilot loss": loss,
            "seconds per update": per_update, "seconds per validation image": per_image,
            "updates per run": plan.epochs * plan.updates_per_epoch, "runs": runs,
            "projected training minutes": training / 60, "projected test scoring minutes": testing / 60,
            "minutes already spent": spent / 60, "projected total minutes": (training + testing + spent) / 60,
            "budget minutes": plan.time_budget_min}


def load_histories(plan: Plan) -> pd.DataFrame:
    """Every epoch of every run as one long table, read from the files the training wrote."""
    rows = []
    for arm in plan.arms:
        for seed in plan.seeds:
            saved = load_json(RUNS / run_tag(arm, seed) / "history.json")
            for row in saved["epochs"]:
                flat = {"arm": arm, "seed": seed, "best": row["epoch"] == saved["best_epoch"],
                        **{k: row[k] for k in ("epoch", "loss", "guarded", "fg4", "fg3", "seconds")}}
                flat.update({f"iou_{name}": row["iou"][name] for name in FOREGROUND})
                flat.update({f"recall_{name}": row["recall"][name] for name in FOREGROUND})
                rows.append(flat)
    table = pd.DataFrame(rows)
    scores = [c for c in table.columns if c in ("fg4", "fg3") or c.startswith(("iou_", "recall_"))]
    return table.astype({c: float for c in scores})


# --------------------------------------------------------------------------- selection
def choose_arm(plan: Plan) -> tuple:
    """Pick the arm and the checkpoint from validation alone and write the choice to disk.

    The arm with the highest seed-mean guarded validation score wins, and its best seed
    by the same score becomes the model used for inference. Returns the selection record,
    a per-seed table and a per-class validation table that shows what the score rests on.
    """
    per_seed, per_class = [], []
    for arm in plan.arms:
        for seed in plan.seeds:
            saved = np.load(RUNS / run_tag(arm, seed) / "val_confusions.npz")["per_image"]
            history = load_json(RUNS / run_tag(arm, seed) / "history.json")
            table = class_scores(saved.sum(0))
            per_seed.append({"arm": arm, "seed": seed, "best epoch": history["best_epoch"],
                             "guarded": guarded_fg_miou(saved), "fg4": table.loc["fg4", "iou"],
                             "fg3": table.loc["fg3", "iou"]})
            per_class.append({"arm": arm, "seed": seed, **table.loc[list(FOREGROUND), "iou"].to_dict()})
    per_seed, per_class = pd.DataFrame(per_seed), pd.DataFrame(per_class)
    by_arm = per_seed.groupby("arm", sort=False)["guarded"].agg(["mean", "std"])
    winner = by_arm["mean"].idxmax()
    of_winner = per_seed[per_seed["arm"] == winner]
    seed = int(of_winner.loc[of_winner["guarded"].idxmax(), "seed"])
    shutil.copyfile(CHECKPOINTS / f"{run_tag(winner, seed)}.pt", EVIDENCE / "selected_model.pt")
    record = {"rule": "highest seed-mean guarded validation foreground mIoU; then that arm's best seed",
              "winner": winner, "seed": seed, "checkpoint": "selected_model.pt",
              "guarded_mean": by_arm["mean"].to_dict(), "guarded_sd": by_arm["std"].to_dict(),
              "per_seed": per_seed.to_dict("records"), "fingerprint": plan.fingerprint()}
    save_json(record, EVIDENCE / "selection.json")
    per_class.to_csv(EVIDENCE / "validation_per_class.csv", index=False)
    return record, per_seed, per_class


def load_model(path, device: torch.device) -> tuple:
    """Rebuild the network from a checkpoint file; also returns what the file says about itself."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = ResNetUNet(imagenet=False).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), {k: v for k, v in saved.items() if k != "model"}


# --------------------------------------------------------------------------- test
def score_test(plan: Plan, corpus: Corpus, device: torch.device) -> pd.DataFrame:
    """Score every run's best checkpoint on the test images, once, after the selection file exists."""
    if not (EVIDENCE / "selection.json").is_file():
        raise RuntimeError("the test split is scored only after selection.json has been written")
    ids, rows = corpus.split["test"], []
    for arm in plan.arms:
        for seed in plan.seeds:
            tag = run_tag(arm, seed)
            model, _ = load_model(CHECKPOINTS / f"{tag}.pt", device)
            per_image = image_confusions(model, corpus, ids, device)
            np.savez_compressed(RUNS / tag / "test_confusions.npz", ids=np.asarray(ids), per_image=per_image)
            table = class_scores(per_image.sum(0)).rename_axis("class").reset_index()
            table.insert(0, "seed", seed)
            table.insert(0, "arm", arm)
            rows.append(table)
    runs = pd.concat(rows, ignore_index=True)
    runs.to_csv(EVIDENCE / "test_runs.csv", index=False)
    return runs


def test_confusions(plan: Plan) -> np.ndarray:
    """Saved per-image test confusion matrices stacked as (arm, seed, image, true, predicted)."""
    return np.stack([np.stack([np.load(RUNS / run_tag(arm, seed) / "test_confusions.npz")["per_image"]
                               for seed in plan.seeds]) for arm in plan.arms])


def _arm_metrics(totals: np.ndarray) -> dict:
    """Seed-mean IoU and recall per target class plus fg4 and fg3, from totals shaped (..., arm, seed, 5, 5)."""
    out = {}
    three = [FOREGROUND.index(name) for name in SHARED3]
    for metric in ("iou", "recall"):
        values = score_arrays(totals)[metric][..., 1:]
        values = np.concatenate([values, values.mean(-1, keepdims=True),
                                 values[..., three].mean(-1, keepdims=True)], axis=-1)
        out[metric] = values.mean(-2)                       # mean over seeds
    return out


def paired_bootstrap(plan: Plan) -> pd.DataFrame:
    """Each arm minus the control, with a paired image-level bootstrap interval.

    Whole test images are resampled with replacement and the same resample is applied to
    every arm and seed, so the comparison is paired by image. Scores are recomputed from
    summed counts in each replicate and averaged over seeds. A replicate in which a score
    is undefined (for example no clock image was drawn) is left out and counted.
    """
    cube = test_confusions(plan).astype(float)
    n_images = cube.shape[2]
    rng = np.random.default_rng(plan.bootstrap_seed)
    draws = rng.multinomial(n_images, np.full(n_images, 1 / n_images), size=plan.bootstrap_reps).astype(float)
    resampled = _arm_metrics(np.einsum("bn,asnij->basij", draws, cube))
    observed = _arm_metrics(cube.sum(2))
    control = plan.arms.index(plan.control)
    rows = []
    for a, arm in enumerate(plan.arms):
        if a == control:
            continue
        for metric in ("iou", "recall"):
            for k, name in enumerate([*FOREGROUND, "fg4", "fg3"]):
                gaps = resampled[metric][:, a, k] - resampled[metric][:, control, k]
                gaps = gaps[np.isfinite(gaps)]
                low, high = np.percentile(gaps, [2.5, 97.5]) if len(gaps) else (np.nan, np.nan)
                rows.append({"contrast": f"{arm} minus {plan.control}", "metric": metric, "class": name,
                             "difference pp": 100 * (observed[metric][a, k] - observed[metric][control, k]),
                             "ci low pp": 100 * low, "ci high pp": 100 * high,
                             "valid replicates": len(gaps), "replicates": plan.bootstrap_reps})
    table = pd.DataFrame(rows)
    table.to_csv(EVIDENCE / "bootstrap.csv", index=False)
    return table


def unlabelled_candidates(per_image: np.ndarray, ids, plan: Plan) -> pd.DataFrame:
    """Test images where the model paints a class over a large area although the reference has none of it.

    These are the cases worth opening by eye: either a real false positive or an object
    the annotators left out, which would make the measured precision too low.
    """
    rows = []
    area = per_image.sum((1, 2))
    for k, name in enumerate(FOREGROUND, start=1):
        absent = per_image[:, k, :].sum(-1) == 0
        share = per_image[:, :, k].sum(-1) / area
        for j in np.flatnonzero(absent & (share >= plan.probe_share)):
            rows.append({"image id": int(ids[j]), "class": name, "predicted share of image %": 100 * share[j]})
    columns = ["image id", "class", "predicted share of image %"]
    return pd.DataFrame(rows, columns=columns).sort_values(columns[-1], ascending=False, ignore_index=True)


# --------------------------------------------------------------------------- pretrained comparator
def score_comparator(corpus: Corpus, device: torch.device) -> tuple:
    """Zero-shot torchvision DeepLabV3-MobileNetV3 on the same test images.

    Its label set has person, car and chair but no clock, so it is read on those three
    classes only. Returns the per-class table and a few facts about the model.
    """
    from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large
    weights = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    net = deeplabv3_mobilenet_v3_large(weights=weights).to(device).eval()
    names = weights.meta["categories"]
    to_mine = torch.zeros(len(names), dtype=torch.long, device=device)
    for name in SHARED3:
        to_mine[names.index(name)] = LABELS.index(name)
    to_input = weights.transforms()
    tables = []
    with torch.no_grad():
        for image_id in corpus.split["test"]:
            rgb = torch.from_numpy(read_rgb(corpus.source, corpus.images, image_id)).permute(2, 0, 1)
            truth = torch.from_numpy(corpus.masks[image_id]).to(device).long()
            logits = net(to_input(rgb).unsqueeze(0).to(device))["out"]
            guess = to_mine[F.interpolate(logits, size=tuple(truth.shape), mode="bilinear", align_corners=False).argmax(1)[0]]
            tables.append(torch.bincount((truth * N_LABELS + guess).flatten(), minlength=N_LABELS ** 2)
                          .reshape(N_LABELS, N_LABELS).cpu().numpy())
    per_image = np.stack(tables)
    np.savez_compressed(EVIDENCE / "comparator_confusions.npz", ids=np.asarray(corpus.split["test"]), per_image=per_image)
    table = class_scores(per_image.sum(0)).loc[[*SHARED3, "fg3"]]
    table.to_csv(EVIDENCE / "comparator.csv")
    facts = {"model": "torchvision deeplabv3_mobilenet_v3_large", "weights": str(weights),
             "parameters": count_parameters(net), "classes it can output": len(names),
             "has a clock class": "clock" in names}
    save_json(facts, EVIDENCE / "comparator.json")
    return table, facts


# --------------------------------------------------------------------------- inference on any image
def paint(labels: np.ndarray) -> np.ndarray:
    """Label map to an RGB picture in the class colours."""
    return np.asarray([COLOURS[name] for name in LABELS], np.uint8)[labels]


def blend(rgb: np.ndarray, labels: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """The image with predicted target classes tinted; background pixels are left as they are."""
    out = rgb.astype(np.float32)
    marked = labels > 0
    out[marked] = (1 - strength) * out[marked] + strength * paint(labels)[marked]
    return out.astype(np.uint8)


def _with_legend(picture: np.ndarray) -> Image.Image:
    """Add a strip under the overlay that names the colour of each class."""
    height, width = picture.shape[:2]
    size = max(12, width // 45)
    font = ImageFont.load_default(size=size)
    sheet = Image.new("RGB", (width, height + 2 * size), "white")
    sheet.paste(Image.fromarray(picture), (0, 0))
    pen = ImageDraw.Draw(sheet)
    for k, name in enumerate(FOREGROUND):
        left = size // 2 + k * width // len(FOREGROUND)
        pen.rectangle([left, height + size // 2, left + size, height + size // 2 + size], fill=COLOURS[name])
        pen.text((left + size + size // 3, height + size // 3), f"{LABELS.index(name)} {name}", fill="black", font=font)
    return sheet


def segment_image(image_path, model: nn.Module, short_side: int, device: torch.device, save_to=None) -> np.ndarray:
    """Segment any image file and return the label map (0 to 4) at the image's original size.

    The image gets the evaluation transform (EXIF rotation applied, scaled to the working
    size, normalised). With save_to, the label map is written as <name>_labels.png and an
    overlay with a class legend as <name>_overlay.jpg.
    """
    image_path = Path(image_path)
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(image_path)).convert("RGB"))
    height, width = rgb.shape[:2]
    work_h, work_w = working_size(height, width, short_side)
    frame = np.array(Image.fromarray(rgb).resize((work_w, work_h), Image.Resampling.BILINEAR))
    labels = forward_labels(model.eval(), frame, (height, width), device).cpu().numpy().astype(np.uint8)
    if save_to is not None:
        save_to = Path(save_to)
        save_to.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels).save(save_to / f"{image_path.stem}_labels.png")
        _with_legend(blend(rgb, labels)).save(save_to / f"{image_path.stem}_overlay.jpg", quality=90)
    return labels


def label_shares(labels: np.ndarray) -> dict:
    """Share of the picture given to each label, in percent."""
    counts = np.bincount(labels.ravel(), minlength=N_LABELS)
    return dict(zip(LABELS, (100 * counts / counts.sum()).tolist()))


def gemini_inputs_present(folder="gemini", bundle="Gemini-images.zip") -> bool:
    """True when the generated images or their ZIP are in reach. Only names are checked, nothing is opened."""
    loose = Path(folder).is_dir() and any(p.suffix.lower() in IMAGE_SUFFIXES for p in Path(folder).rglob("*"))
    return loose or any((root / bundle).is_file() for root in SEARCH_ROOTS)


def find_gemini_images(folder="gemini", bundle="Gemini-images.zip") -> list:
    """Paths of the generated test images; a ZIP beside the notebook is unpacked into the folder first."""
    folder = Path(folder)

    def listed():
        return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and not _is_clutter(p.as_posix()))

    if not listed():
        for root in SEARCH_ROOTS:
            if (root / bundle).is_file():
                with zipfile.ZipFile(root / bundle) as archive:
                    archive.extractall(folder)
                break
    return listed()


def pack_evidence() -> str:
    """Zip the evidence folder next to the notebook and return the archive's file name."""
    return Path(shutil.make_archive("evidence_bundle", "zip", root_dir=".", base_dir=EVIDENCE.name)).name
