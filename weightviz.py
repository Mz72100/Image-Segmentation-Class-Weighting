"""weightviz: the tables and figures of the class-weighting study.

Every function takes data that weightseg produced in this session, draws one figure
or builds one table, and saves figures under evidence/figures. Nothing here trains
or scores a model except fig_gallery, which runs the given models on a few images.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageOps

import weightseg as W

ARM_INK = {"flat": "#555555", "root": "#1b7837", "capped": "#762a83"}
ARM_MARK = {"flat": "o", "root": "s", "capped": "^"}
CLASS_INK = {name: tuple(v / 255 for v in W.COLOURS[name]) for name in W.FOREGROUND}
SPLIT_INK = {"train": "#3b528b", "val": "#21918c", "test": "#d9a400"}


def house_style() -> None:
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "legend.frameon": False})


def _keep(fig, name: str):
    fig.savefig(W.FIGURES / name, bbox_inches="tight")
    return fig


def class_key(names=W.FOREGROUND) -> list:
    return [Patch(color=CLASS_INK[name], label=f"{W.LABELS.index(name)} {name}") for name in names]


# --------------------------------------------------------------------------- data description
def fig_support(table: pd.DataFrame):
    """How often each class appears per split, by image and by pixel."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    width = 0.26
    for k, (name, part) in enumerate(table.groupby("split", sort=False)):
        x = np.arange(len(part)) + (k - 1) * width
        axes[0].bar(x, part["image share %"], width, color=SPLIT_INK[name], label=f"{name} ({part['images in split'].iloc[0]} images)")
        axes[1].bar(x, part["pixel share %"], width, color=SPLIT_INK[name])
    for ax, title in zip(axes, ("Images that contain the class (% of split)", "Pixels of the class (% of split, log scale)")):
        ax.set_xticks(np.arange(len(W.FOREGROUND)), W.FOREGROUND)
        ax.set_title(title)
    axes[1].set_yscale("log")
    axes[0].legend()
    return _keep(fig, "eda_support.png")


def fig_sizes(stats: pd.DataFrame, plan: W.Plan):
    """Image sizes and shapes, which decide how much a fixed network input distorts or shrinks."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].scatter(stats["width"], stats["height"], s=8, alpha=0.4, color=SPLIT_INK["train"])
    axes[0].set(xlabel="width (px)", ylabel="height (px)",
                title=f"{len(stats)} training images, {len(set(zip(stats['height'], stats['width'])))} distinct sizes")
    aspect = stats["width"] / stats["height"]
    axes[1].hist(aspect, bins=30, color=SPLIT_INK["train"])
    axes[1].axvline(1, color="black", lw=1, ls=":")
    axes[1].set(xlabel="width / height", ylabel="images",
                title=f"Shorter side: median {int(stats[['height', 'width']].min(axis=1).median())} px, "
                      f"working size uses {plan.short_side} px")
    return _keep(fig, "eda_sizes.png")


def instance_table(anns: pd.DataFrame, stats: pd.DataFrame, ids, plan: W.Plan) -> pd.DataFrame:
    """One row per decoded target instance: its share of the image and its side length under two inputs."""
    part = anns[(anns["label"] > 0) & anns["image_id"].isin(list(ids)) & (anns["decoded_px"] > 0)]
    height, width = part["image_id"].map(stats["height"]), part["image_id"].map(stats["width"])
    out = pd.DataFrame({"class": part["category"], "image_id": part["image_id"],
                        "area share %": 100 * part["decoded_px"] / (height * width)})
    out["side px, whole image squeezed to the crop size"] = np.sqrt(part["decoded_px"] * plan.crop ** 2 / (height * width))
    out["side px, working size"] = np.sqrt(part["decoded_px"]) * plan.short_side / np.minimum(height, width)
    return out


def fig_instances(inst: pd.DataFrame, plan: W.Plan):
    """Object size by class, and what two candidate network inputs leave of a clock."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    groups = [inst.loc[inst["class"] == name, "area share %"] for name in W.FOREGROUND]
    boxes = axes[0].boxplot(groups, vert=False, patch_artist=True, showfliers=False)
    for box, name in zip(boxes["boxes"], W.FOREGROUND):
        box.set_facecolor(CLASS_INK[name])
    axes[0].set_yticks(range(1, len(W.FOREGROUND) + 1), [f"{name} (n={len(g)})" for name, g in zip(W.FOREGROUND, groups)])
    axes[0].set(xscale="log", xlabel="instance area (% of its image, log scale)", title="Instance size in the training split")
    clocks = inst[inst["class"] == "clock"]
    for column, ink in zip(inst.columns[-2:], ("#b2182b", "#2166ac")):
        values = np.sort(clocks[column].to_numpy())
        axes[1].step(values, np.arange(1, len(values) + 1) / len(values), where="post", color=ink,
                     label=f"{column.replace('side px, ', '')} (median {np.median(values):.0f} px)")
    axes[1].axvline(W.ENCODER_STRIDE, color="black", lw=1, ls=":")
    axes[1].set(xscale="log", xlabel="clock side length at the network input (px, log scale)",
                ylabel="share of training clocks", title=f"Dotted line: one cell of the deepest feature map ({W.ENCODER_STRIDE} px)")
    axes[1].legend(loc="lower right")
    return _keep(fig, "eda_instances.png")


def fig_cooccurrence(stats: pd.DataFrame):
    """Which classes share an image: each row shows where that class's images also hold the column class."""
    present = (stats[[f"px_{name}" for name in W.FOREGROUND]].to_numpy() > 0).astype(int)
    together = present.T @ present
    share = together / np.maximum(np.diag(together)[:, None], 1)
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(W.FOREGROUND)):
        for c in range(len(W.FOREGROUND)):
            ax.text(c, r, f"{together[r, c]}\n{100 * share[r, c]:.0f}%", ha="center", va="center",
                    color="white" if share[r, c] > 0.6 else "black", fontsize=8)
    ax.set_xticks(range(len(W.FOREGROUND)), W.FOREGROUND)
    ax.set_yticks(range(len(W.FOREGROUND)), W.FOREGROUND)
    ax.set(xlabel="also in the image", ylabel="images that contain", title="Training images: count and row share")
    ax.grid(False)
    return _keep(fig, "eda_cooccurrence.png")


def example_ids(anns: pd.DataFrame, stats: pd.DataFrame, ids) -> dict:
    """Training images that between them exercise every decoding path, plus the median and largest clock."""
    part = anns[(anns["label"] > 0) & anns["image_id"].isin(list(ids))]
    picks = {}
    for kind, text in (("polygon", "polygon"), ("rle_compressed", "compressed run-length"),
                       ("rle_uncompressed", "uncompressed run-length")):
        rows = part[(part["kind"] == kind) & ~part["image_id"].isin(list(picks.values()))]
        if len(rows):
            picks[text] = int(rows.sort_values("decoded_px", ascending=False)["image_id"].iloc[0])
    crowd = part[(part["crowd"] == 1) & ~part["image_id"].isin(list(picks.values()))]
    if len(crowd):
        picks["crowd region"] = int(crowd["image_id"].iloc[0])
    clocks = stats.loc[list(ids), "px_clock"]
    clocks = clocks[clocks > 0].sort_values()
    if len(clocks):
        picks["median clock"] = int(clocks.index[len(clocks) // 2])
        picks["largest clock"] = int(clocks.index[-1])
    return picks


def fig_pairs(corpus: W.Corpus, picks: dict, name: str = "eda_pairs.png"):
    """Image above, decoded label map tinted over it below, one column per picked image."""
    fig, axes = plt.subplots(2, len(picks), figsize=(2.6 * len(picks), 4.6), squeeze=False)
    for col, (text, image_id) in enumerate(picks.items()):
        rgb = W.read_rgb(corpus.source, corpus.images, image_id)
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"#{image_id}: {text}", fontsize=8)
        axes[1, col].imshow(W.blend(rgb, corpus.masks[image_id]))
    for ax in axes.ravel():
        ax.axis("off")
    fig.legend(handles=class_key(), loc="lower center", ncol=len(W.FOREGROUND))
    return _keep(fig, name)


def fig_twins(frames: dict, pairs: pd.DataFrame):
    """The closest hash pairs side by side, to judge by eye whether the threshold separates real duplicates."""
    fig, axes = plt.subplots(2, len(pairs), figsize=(2.3 * len(pairs), 3.8), squeeze=False)
    for col, row in enumerate(pairs.itertuples(index=False)):
        for r, image_id in enumerate(row[:2]):
            axes[r, col].imshow(frames[int(image_id)])
            axes[r, col].set_title(f"#{int(image_id)}" + (f", {int(row[2])} bits apart" if r == 0 else ""), fontsize=8)
            axes[r, col].axis("off")
    return _keep(fig, "eda_closest_pairs.png")


# --------------------------------------------------------------------------- setup
def fig_weights(weights: pd.DataFrame, plan: W.Plan):
    """The three weight vectors on a log axis, with the uncapped inverse shown for scale."""
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    x = np.arange(len(weights))
    ax.plot(x, weights["uncapped inverse"], color="black", ls=":", marker="x", label="inverse share, no cap")
    for k, arm in enumerate(plan.arms):
        ax.bar(x + (k - 1) * 0.26, weights[arm], 0.26, color=ARM_INK[arm], label=W.ARM_NAMES[arm])
    ax.axhline(plan.weight_cap, color=ARM_INK["capped"], lw=1, ls="--")
    ax.set_xticks(x, weights.index)
    ax.set(yscale="log", ylabel="loss weight (background = 1)", title="Class weights computed from training pixels")
    ax.legend(fontsize=8)
    return _keep(fig, "class_weights.png")


def fig_crops(stream: W.CropStream, count: int):
    """The first training crops exactly as the network receives them, with their labels tinted on top."""
    fig, axes = plt.subplots(1, count, figsize=(2.1 * count, 2.3))
    mean, std = np.asarray(W.PIXEL_MEAN), np.asarray(W.PIXEL_STD)
    for ticket, ax in enumerate(axes):
        image, target = stream[ticket]
        rgb = np.clip((image.permute(1, 2, 0).numpy() * std + mean) * 255, 0, 255).astype(np.uint8)
        ax.imshow(W.blend(rgb, target.numpy()))
        ax.set_title(f"ticket {ticket}", fontsize=8)
        ax.axis("off")
    fig.legend(handles=class_key(), loc="lower center", ncol=len(W.FOREGROUND), fontsize=8)
    return _keep(fig, "training_crops.png")


# --------------------------------------------------------------------------- training
def fig_curves(history: pd.DataFrame, plan: W.Plan):
    """Seed mean (line) and seed range (band) per arm for the loss and three validation scores."""
    panels = (("loss", "Training loss (own weighted objective)"), ("guarded", "Validation guarded fg mIoU (selection score)"),
              ("fg3", "Validation mean IoU of person, car, chair"), ("recall_clock", "Validation clock recall"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.0))
    for ax, (column, title) in zip(axes, panels):
        for arm in plan.arms:
            wide = history[history["arm"] == arm].pivot(index="epoch", columns="seed", values=column)
            ax.plot(wide.index, wide.mean(axis=1), color=ARM_INK[arm], label=W.ARM_NAMES[arm])
            ax.fill_between(wide.index, wide.min(axis=1), wide.max(axis=1), color=ARM_INK[arm], alpha=0.18)
        ax.set(title=title, xlabel="epoch")
    axes[0].legend(fontsize=8)
    return _keep(fig, "curves.png")


# --------------------------------------------------------------------------- test
def _mean_sd(values: pd.Series, n_seeds: int) -> str:
    """Seed mean and sample SD in percent; says so when fewer seeds than planned have a defined value."""
    defined = values.dropna()
    if defined.empty:
        return "n/a"
    spread = f"{100 * defined.std():.1f}" if len(defined) > 1 else "n/a"
    note = "" if len(defined) == n_seeds else f" ({len(defined)} of {n_seeds} seeds)"
    return f"{100 * defined.mean():.1f} (SD {spread}){note}"


def summary_table(runs: pd.DataFrame, plan: W.Plan) -> pd.DataFrame:
    """Class by arm table of seed mean and sample SD (percent), with predicted over true pixels."""
    rows = {}
    for name in [*W.FOREGROUND, "fg4", "fg3"]:
        for arm in plan.arms:
            part = runs[(runs["class"] == name) & (runs["arm"] == arm)]
            row = {metric: _mean_sd(part[metric], len(plan.seeds)) for metric in ("iou", "dice", "precision", "recall")}
            row["predicted / true px"] = f"{part['pred_px'].sum() / part['true_px'].sum():.2f}"
            rows[(name, W.ARM_NAMES[arm])] = row
    return pd.DataFrame(rows).T.rename_axis(["class", "weighting"])


def fig_tradeoff(runs: pd.DataFrame, plan: W.Plan):
    """Recall against precision per class: small markers are runs, large hollow markers seed means."""
    fig, axes = plt.subplots(1, len(W.FOREGROUND), figsize=(3.1 * len(W.FOREGROUND), 3.3), sharex=True, sharey=True)
    for ax, name in zip(axes, W.FOREGROUND):
        silent = []
        for arm in plan.arms:
            part = runs[(runs["class"] == name) & (runs["arm"] == arm)]
            seen = part.dropna(subset=["precision", "recall"])
            ax.scatter(100 * seen["recall"], 100 * seen["precision"], s=18, color=ARM_INK[arm], marker=ARM_MARK[arm], alpha=0.7)
            if len(seen):
                ax.scatter(100 * seen["recall"].mean(), 100 * seen["precision"].mean(), s=130, facecolors="none",
                           edgecolors=ARM_INK[arm], marker=ARM_MARK[arm], linewidths=1.6, label=W.ARM_NAMES[arm])
            if len(seen) < len(part):
                silent.append(f"{W.ARM_NAMES[arm]}: {len(part) - len(seen)} of {len(part)} runs never predict {name}")
        ax.set_title(name + ("\n" + "; ".join(silent) if silent else ""), fontsize=8 if silent else 10)
        ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="recall (%)")
    axes[0].set_ylabel("precision (%)")
    axes[0].legend(fontsize=7, loc="lower left")
    return _keep(fig, "precision_recall.png")


def fig_intervals(boot: pd.DataFrame, metric: str = "iou"):
    """Difference to the control per class with its paired bootstrap interval."""
    part = boot[boot["metric"] == metric]
    names = list(dict.fromkeys(part["class"]))
    contrasts = list(dict.fromkeys(part["contrast"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for k, contrast in enumerate(contrasts):
        rows = part[part["contrast"] == contrast].set_index("class").loc[names]
        y = np.arange(len(names)) + (k - (len(contrasts) - 1) / 2) * 0.28
        ink = ARM_INK[contrast.split()[0]]
        ax.errorbar(rows["difference pp"], y, xerr=[rows["difference pp"] - rows["ci low pp"], rows["ci high pp"] - rows["difference pp"]],
                    fmt=ARM_MARK[contrast.split()[0]], color=ink, capsize=3, label=contrast)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set(xlabel=f"test {metric} difference (percentage points)", title="Arm minus control, 95% paired image bootstrap")
    ax.legend(fontsize=8)
    return _keep(fig, f"bootstrap_{metric}.png")


def fig_confusions(tables: dict):
    """Row-normalised confusion matrices: each row shows where the pixels of a true class went."""
    fig, axes = plt.subplots(1, len(tables), figsize=(4.3 * len(tables), 3.8), squeeze=False)
    for ax, (title, counts) in zip(axes[0], tables.items()):
        share = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap="Greens", vmin=0, vmax=1)
        for r in range(W.N_LABELS):
            for c in range(W.N_LABELS):
                ax.text(c, r, f"{100 * share[r, c]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if share[r, c] > 0.6 else "black")
        ax.set_xticks(range(W.N_LABELS), W.LABELS, rotation=30)
        ax.set_yticks(range(W.N_LABELS), W.LABELS)
        ax.set(title=title, xlabel="predicted", ylabel="true")
        ax.grid(False)
    return _keep(fig, "confusion.png")


def fig_gallery(corpus: W.Corpus, models: dict, captions: dict, device, name: str = "gallery.png"):
    """Image, reference labels and each model's prediction for the captioned test images."""
    columns = ["image", "reference", *models]
    fig, axes = plt.subplots(len(captions), len(columns), figsize=(2.7 * len(columns), 2.1 * len(captions)), squeeze=False)
    for r, (image_id, text) in enumerate(captions.items()):
        rgb = W.read_rgb(corpus.source, corpus.images, image_id)
        truth = corpus.masks[image_id]
        shown = [rgb, W.blend(rgb, truth)]
        shown += [W.blend(rgb, W.forward_labels(m, corpus.frames[image_id], truth.shape, device).cpu().numpy()) for m in models.values()]
        for c, picture in enumerate(shown):
            axes[r, c].imshow(picture)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(columns[c], fontsize=9)
        axes[r, 0].text(0.01, 0.99, f"#{image_id} {text}", transform=axes[r, 0].transAxes, va="top", fontsize=7,
                        bbox={"facecolor": "white", "alpha": 0.8, "pad": 1.5, "edgecolor": "none"})
    fig.legend(handles=class_key(), loc="lower center", ncol=len(W.FOREGROUND), fontsize=8)
    return _keep(fig, name)


def fig_gemini(paths: list, label_maps: list, per_row: int = 5):
    """Each generated image above its predicted overlay."""
    blocks = int(np.ceil(len(paths) / per_row))
    fig, axes = plt.subplots(2 * blocks, per_row, figsize=(2.6 * per_row, 3.6 * blocks), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (path, labels) in enumerate(zip(paths, label_maps)):
        small = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        small.thumbnail((640, 640))
        rgb = np.asarray(small)
        fitted = np.asarray(Image.fromarray(labels).resize(small.size, Image.Resampling.NEAREST))
        axes[2 * (k // per_row), k % per_row].imshow(rgb)
        axes[2 * (k // per_row), k % per_row].set_title(path.name, fontsize=8)
        axes[2 * (k // per_row) + 1, k % per_row].imshow(W.blend(rgb, fitted))
    fig.legend(handles=class_key(), loc="lower center", ncol=len(W.FOREGROUND), fontsize=8)
    return _keep(fig, "gemini_predictions.png")
