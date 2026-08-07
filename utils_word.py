import argparse
import json
import logging
import os
import sys
import random
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from medpy.metric.binary import dc, hd95
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy import ndimage

COLOR_MAP = [
    [0, 0, 0],
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
    [0, 255, 255],
    [255, 255, 255],
    [127, 255, 0],
    [128, 0, 128],
    [255, 0, 255],
    [255, 165, 0],
    [160, 32, 240],
    [205, 92, 92],
    [0, 206, 209],
    [255, 105, 180],
    [0, 255, 128],
    [70, 130, 180],
    [30, 144, 255],
]

ORGAN_NAMES = [
    "Background",
    "Liver",
    "Spleen",
    "Kidney (L)",
    "Kidney (R)",
    "Stomach",
    "Gallbladder",
    "Esophagus",
    "Pancreas",
    "Duodenum",
    "Colon",
    "Intestine",
    "Adrenal",
    "Rectum",
    "Bladder",
    "Head of Femur (L)",
    "Head of Femur (R)",
]

def set_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = (input_tensor == i).unsqueeze(1)
            tensor_list.append(temp_prob)
        return torch.cat(tensor_list, dim=1).float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = 1 - (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        return loss

    def forward(self, inputs, target, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)

        target_one_hot = self._one_hot_encoder(target)

        assert inputs.size() == target_one_hot.size(), \
            f"predict {inputs.size()} & target {target_one_hot.size()} shape do not match"

        loss = 0.0
        for i in range(self.n_classes):
            loss += self._dice_loss(inputs[:, i], target_one_hot[:, i])

        return loss / self.n_classes

def load_model_weights(net, model_path, strict=False):

    checkpoint = torch.load(model_path, map_location="cpu")

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif "model" in checkpoint:
        checkpoint = checkpoint["model"]

    new_checkpoint = {}
    for k, v in checkpoint.items():
        if k.startswith("module."):
            k = k[7:]
        new_checkpoint[k] = v

    model_dict = net.state_dict()

    pretrained_dict = {}

    for k, v in new_checkpoint.items():
        if k in model_dict:
            if v.shape == model_dict[k].shape:
                pretrained_dict[k] = v
            else:
                print("Skip size mismatch:", k,
                      v.shape,
                      model_dict[k].shape)
        else:
            print("Skip missing key:", k)

    model_dict.update(pretrained_dict)

    net.load_state_dict(model_dict)

    print(
        f"Loaded {len(pretrained_dict)}/{len(model_dict)} parameters"
    )


def preprocess_slice_for_eval(image_2d: np.ndarray, target_size: int):
    h, w = image_2d.shape
    image_2d = image_2d.astype(np.float32)

    scale_h = target_size / h
    scale_w = target_size / w

    resized = ndimage.zoom(
        image_2d,
        (scale_h, scale_w),
        order=1,
        mode='reflect'
    )

    return resized, (h, w)


def postprocess_pred_to_original(pred_2d: np.ndarray, orig_hw):
    h, w = orig_hw

    restored = ndimage.zoom(
        pred_2d,
        (h / pred_2d.shape[0], w / pred_2d.shape[1]),
        order=0,
        prefilter=False
    )

    return restored.astype(np.int64)


def save_overlay_visualization(volume, label_vol, pred_vol, out_dir, case_name, num_classes):
    os.makedirs(out_dir, exist_ok=True)

    cmap_vis = ListedColormap(
        ['black'] + [
            f'#{int(r):02x}{int(g):02x}{int(b):02x}'
            for r, g, b in COLOR_MAP[1:min(num_classes, len(COLOR_MAP))]
        ]
    )

    depth = volume.shape[0]
    slice_ids = sorted(set([depth // 3, depth // 2, (2 * depth) // 3]))

    for sid in slice_ids:
        img = volume[sid]
        gt = label_vol[sid]
        pred = pred_vol[sid]

        img_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img_norm = (img_norm * 255).astype(np.uint8)

        gt_masked = np.ma.masked_where(gt == 0, gt)
        pred_masked = np.ma.masked_where(pred == 0, pred)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(img_norm, cmap='gray', interpolation='nearest')
        axes[0].set_title(f'Input: {case_name} slice{sid:03d}')
        axes[0].axis('off')

        axes[1].imshow(img_norm, cmap='gray', interpolation='nearest')
        axes[1].imshow(
            gt_masked,
            cmap=cmap_vis,
            alpha=0.45,
            vmin=0,
            vmax=num_classes - 1,
            interpolation='nearest'
        )
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')

        axes[2].imshow(img_norm, cmap='gray', interpolation='nearest')
        axes[2].imshow(
            pred_masked,
            cmap=cmap_vis,
            alpha=0.45,
            vmin=0,
            vmax=num_classes - 1,
            interpolation='nearest'
        )
        axes[2].set_title('Prediction')
        axes[2].axis('off')

        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, f"{case_name}_slice{sid:03d}.png"),
            dpi=150,
            bbox_inches='tight',
            pad_inches=0
        )
        plt.close(fig)


def collect_cases_from_npy(root_dir: str, prefix: str):
    npy_files = sorted([
        f for f in os.listdir(root_dir)
        if f.endswith(".npy") and f.startswith(prefix)
    ])

    if len(npy_files) == 0:
        raise ValueError(f"No {prefix}*.npy files found in: {root_dir}")

    grouped = defaultdict(list)

    for fname in npy_files:
        if "_slice" not in fname:
            continue

        case_key = fname.split("_slice")[0]
        grouped[case_key].append(os.path.join(root_dir, fname))

    def slice_id(path: str):
        base = os.path.basename(path)
        sid = base.split("_slice")[-1].replace(".npy", "")
        return int(sid)

    for k in grouped:
        grouped[k] = sorted(grouped[k], key=slice_id)

    return dict(grouped)


def calculate_metric_percase_max_group(pred, gt, voxelspacing=None):
    pred = (pred > 0).astype(np.bool_)
    gt = (gt > 0).astype(np.bool_)

    if not pred.any() and not gt.any():
        return None, None

    elif not pred.any() or not gt.any():
        return 0, 0

    else:
        dice = dc(pred, gt)

        try:
            hd = hd95(pred, gt, voxelspacing=voxelspacing)
        except Exception as e:
            print(f"⚠️ HD95 计算失败: {e}")
            hd = 0.0

        return dice, hd

def evaluate_case_3d(model, case_name, slice_paths, img_size, num_classes, vis_out_dir=None, voxelspacing=None):
    images = []
    labels = []
    preds = []

    for sp in slice_paths:
        data = np.load(sp, allow_pickle=True).item()

        image = data["image"].astype(np.float32)
        label = data["label"].astype(np.int64)

        if image.ndim == 3:
            image = image.squeeze(-1)

        if label.ndim == 3:
            label = label.squeeze(-1)

        images.append(image)
        labels.append(label)

        proc_img, orig_hw = preprocess_slice_for_eval(image, img_size)
        input_tensor = torch.from_numpy(proc_img).unsqueeze(0).unsqueeze(0).cuda()

        with torch.no_grad():
            output = model(input_tensor)
            pred_224 = torch.argmax(
                torch.softmax(output, dim=1),
                dim=1
            ).squeeze(0).cpu().numpy()

        pred_orig = postprocess_pred_to_original(pred_224, orig_hw)
        preds.append(pred_orig)

    volume = np.stack(images, axis=0)
    label_vol = np.stack(labels, axis=0)
    pred_vol = np.stack(preds, axis=0)

    if vis_out_dir is not None:
        save_overlay_visualization(
            volume,
            label_vol,
            pred_vol,
            vis_out_dir,
            case_name,
            num_classes
        )

    dice_list = []
    hd95_list = []
    organ_id_list = []

    for d in range(label_vol.shape[0]):
        for cls in range(1, num_classes):

            gt_cls = (label_vol[d] == cls)
            pred_cls = (pred_vol[d] == cls)

            dice, hd = calculate_metric_percase_max_group(
                pred=pred_cls,
                gt=gt_cls,
                voxelspacing=voxelspacing
            )

            if dice is None and hd is None:
                continue

            dice_list.append(dice)
            hd95_list.append(hd)
            organ_id_list.append(cls)

    return (
        np.array(dice_list, dtype=np.float32),
        np.array(hd95_list, dtype=np.float32),
        np.array(organ_id_list, dtype=np.int64)
    )


def inference_word_3d(args, model, root_dir, split_prefix, test_save_path=None):
    model.eval()

    case_dict = collect_cases_from_npy(root_dir, split_prefix)
    print(f"Found {len(case_dict)} cases for prefix '{split_prefix}' in {root_dir}")

    dice_list = []
    hd_list = []

    organ_metrics = {
        i: {'dice': [], 'hd': []}
        for i in range(1, args.num_classes)
    }

    for case_name, slice_paths in tqdm(case_dict.items(), desc=f"2D {split_prefix} Evaluation"):

        dice_arr, hd_arr, organ_id_arr = evaluate_case_3d(
            model=model,
            case_name=case_name,
            slice_paths=slice_paths,
            img_size=args.img_size,
            num_classes=args.num_classes,
            vis_out_dir=test_save_path,
            voxelspacing=None
        )

        if len(dice_arr) == 0:
            print(f"{case_name}: No valid slice-organ pairs, skipped.")
            continue

        for dice, hd, organ_idx in zip(dice_arr, hd_arr, organ_id_arr):

            organ_idx = int(organ_idx)

            if not (np.isnan(dice) or np.isinf(dice)):
                organ_metrics[organ_idx]['dice'].append(float(dice))

            if not (np.isnan(hd) or np.isinf(hd)):
                organ_metrics[organ_idx]['hd'].append(float(hd))

        valid_dice = dice_arr[~np.isnan(dice_arr)]
        valid_hd = hd_arr[~np.isnan(hd_arr)]

        case_mean_dice = np.mean(valid_dice) if len(valid_dice) > 0 else np.nan
        case_mean_hd = np.mean(valid_hd) if len(valid_hd) > 0 else np.nan

        if not np.isnan(case_mean_dice):
            dice_list.append(case_mean_dice)

        if not np.isnan(case_mean_hd):
            hd_list.append(case_mean_hd)

        print(
            f"{case_name}: Mean Dice = {case_mean_dice:.4f}, "
            f"Mean HD95 = {case_mean_hd:.4f}"
        )

    overall_mean_dice = np.mean(dice_list) if dice_list else 0.0
    overall_mean_hd = np.mean(hd_list) if hd_list else 0.0

    mean_dices_per_organ = []
    mean_hd_per_organ = []

    print("\n" + "=" * 60)
    print(f"2D Slice-level Evaluation Results ({split_prefix})")
    print("=" * 60)
    print(f"Overall Mean Dice: {overall_mean_dice:.4f}")
    print(f"Overall Mean HD95: {overall_mean_hd:.4f}")

    print(f"\n{'Organ':<22} {'Dice':<10} {'HD95':<10}")
    print("-" * 46)

    for organ_id in range(1, args.num_classes):
        dice_vals = organ_metrics[organ_id]['dice']
        hd_vals = organ_metrics[organ_id]['hd']

        mean_dice = np.mean(dice_vals) if dice_vals else 0.0
        mean_hd = np.mean(hd_vals) if hd_vals else 0.0

        mean_dices_per_organ.append(mean_dice)
        mean_hd_per_organ.append(mean_hd)

        organ_name = ORGAN_NAMES[organ_id] if organ_id < len(ORGAN_NAMES) else f"Class_{organ_id}"

        print(f"{organ_name:<22} {mean_dice:<10.4f} {mean_hd:<10.4f}")

    return overall_mean_dice, overall_mean_hd, mean_dices_per_organ, mean_hd_per_organ

def plot_result_word(dice_list, hd_list, snapshot_path, args):
    result_dict = {
        'mean_dice': dice_list,
        'mean_hd95': hd_list
    }

    df = pd.DataFrame(result_dict)

    plt.figure(figsize=(10, 6))
    plt.plot(df['mean_dice'], label='Mean Dice')
    plt.plot(df['mean_hd95'], label='Mean HD95')
    plt.title('Training Metrics')
    plt.legend()

    plt.savefig(os.path.join(snapshot_path, f'{args.model_name}_metrics.png'))
    plt.close()

    df.to_csv(
        os.path.join(snapshot_path, f'{args.model_name}_results.csv'),
        sep='\t',
        index=False
    )


def convert_to_python_type(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, list):
        return [convert_to_python_type(i) for i in obj]
    else:
        return obj


def save_detailed_results(epoch, mean_dice, mean_hd, organ_dices, organ_hds, save_path):
    os.makedirs(save_path, exist_ok=True)

    results = {
        'epoch': str(epoch),
        'overall_mean_dice': float(mean_dice),
        'overall_mean_hd95': float(mean_hd),
        'organ_dices': convert_to_python_type(organ_dices),
        'organ_hd95s': convert_to_python_type(organ_hds),
        'timestamp': datetime.now().isoformat()
    }

    results_file = os.path.join(save_path, f'results_epoch_{epoch}.json')

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"详细结果已保存到: {results_file}")
