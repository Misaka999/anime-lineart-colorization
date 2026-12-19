import argparse
import math
import os
import shutil
import torch
import torch.utils.data as data
from glob import glob
from os import path as osp
from pathlib import Path
from skimage import io, measure
from torchvision.utils import save_image

from paint.closing import assign_bridge_labels, closing_bridges
from paint.colorlabel import ColorLabel
from paint.lineart import LineArt, trappedball_fill
from paint.utils import dump_json, np_2_labelpng, process_gt, read_line_2_np, read_seg_2_np, recolorize_seg, colorize_label_image


def extract_seg_from_color(color_img_path, line_path, seg_save_path):
    color_label = ColorLabel()
    color_label.extract_label_map(color_img_path, seg_save_path, line_path, extract_seg=True)


def label_line_art(line, closing_size=None):
    """Label the original line art, optionally using temporary barriers across gaps"""
    bridges = None
    if closing_size is not None:
        bridges = closing_bridges(line, closing_size)
        line = line.copy()
        line[bridges] = [0, 0, 0, 255]
    lineart = LineArt(line)
    lineart.label_color_line()
    labels = lineart.label_img
    if bridges is not None:
        assign_bridge_labels(labels, bridges)
    return labels


def extract_seg_from_line(line_path, seg_save_path, save_color_seg=False, color_save_path=None, closing_size=None):
    labels = label_line_art(read_line_2_np(line_path), closing_size)
    seg = np_2_labelpng(labels)
    io.imsave(seg_save_path, seg, check_contrast=False)
    if save_color_seg:
        color_seg = recolorize_seg(torch.from_numpy(labels)[None])
        save_image(color_seg, color_save_path)


def extract_color_dict(gt_path, seg_path):
    gt = io.imread(gt_path)
    seg = read_seg_2_np(seg_path)
    gt = process_gt(gt, seg)
    color_dict = {}
    props = measure.regionprops(seg)
    for i in range(1, seg.max() + 1):
        pos = props[i - 1].coords[0]
        index_color = gt[pos[0], pos[1], :]
        color_dict[str(i)] = index_color.tolist()
    save_path = seg_path.replace(".png", ".json")
    dump_json(color_dict, save_path)


def generate_seg(path, seg_type="default", radius=4, save_color_seg=False, multi_clip=False, closing_size=3):
    if seg_type == "trappedball":
        save_color_seg = True

    if not multi_clip:
        clip_list = [path]
    else:
        clip_list = [osp.join(path, clip) for clip in os.listdir(path)]

    for clip_path in clip_list:
        gt_folder = osp.join(clip_path, "gt")
        gt_backup_folder = osp.join(clip_path, "gt_backup")
        line_folder = osp.join(clip_path, "line")
        seg_folder = osp.join(clip_path, "seg")
        seg_color_folder = osp.join(clip_path, "seg_color")

        gt_names = [osp.splitext(gt)[0] for gt in os.listdir(gt_folder)]
        os.makedirs(seg_folder, exist_ok=True)
        if save_color_seg:
            os.makedirs(seg_color_folder, exist_ok=True)
        
        if os.path.exists(gt_backup_folder):
            # Restore the backup gt
            shutil.rmtree(gt_folder)
            shutil.copytree(gt_backup_folder, gt_folder) 
        else:
            # Back up the gt
            shutil.copytree(gt_folder, gt_backup_folder)

        for line_path in sorted(glob(osp.join(line_folder, "*.png"))):
            name = osp.split(line_path)[-1][:-4]
            seg_path = osp.join(seg_folder, name + ".png")
            seg_color_path = osp.join(seg_color_folder, name + ".png")

            if seg_type in ("default", "closing"):
                kernel_size = closing_size if seg_type == "closing" else None
                extract_seg_from_line(line_path, seg_path, save_color_seg, seg_color_path, kernel_size)
            elif seg_type == "trappedball":
                trappedball_fill(line_path, seg_color_path, radius, contour=True)
                extract_seg_from_color(seg_color_path, line_path, seg_path)

            if name in gt_names:
                gt_path = osp.join(gt_folder, name + ".png")
                extract_color_dict(gt_path, seg_path)
                colorize_label_image(seg_path, seg_path.replace(".png", ".json"), gt_path)

            print(f"{seg_path} created.")


def load_params(model_path):
    full_model = torch.load(model_path, map_location="cpu")
    if "params_ema" in full_model:
        return full_model["params_ema"]
    elif "params" in full_model:
        return full_model["params"]
    else:
        return full_model


def align_fallback_dataset(primary, backup, multi_clip):
    def index_pairs(dataset):
        pairs = {}
        for frame in dataset.data_list:
            clip = Path(frame["line"]).parent.parent.name if multi_clip else ""
            if clip in pairs or frame["gt_ref"] is None:
                raise ValueError("Region fallback expects one target with a colored reference per clip")
            pairs[clip] = frame
        return pairs

    primary_pairs, backup_pairs = index_pairs(primary), index_pairs(backup)
    if not primary_pairs or primary_pairs.keys() != backup_pairs.keys():
        raise ValueError("Primary and backup inputs must have the same target clips")

    for clip, target in primary_pairs.items():
        backup_target = backup_pairs[clip]
        if any(Path(target[key]).read_bytes() != Path(backup_target[key]).read_bytes()
               for key in ("line", "seg")):
            raise ValueError(f"Primary and backup target line art and segmentation must match: {target['line']}")
    backup.data_list = [backup_pairs[clip] for clip in primary_pairs]


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="dataset/test/laughing_girl", help="path to your anime clip folder or folder containing multiple clips.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="inference device (auto prefers CUDA when available)")
    parser.add_argument("--checkpoint", type=Path, help="override the BasicPBC checkpoint path")
    parser.add_argument("--mode", choices=["forward", "nearest"], default="forward", help="")
    parser.add_argument("--seg_type", choices=["default", "trappedball", "closing"], default="default")
    parser.add_argument("--closing-size", type=int, choices=(3, 5), default=3,
                        help="odd square closing kernel width for --seg_type closing")
    parser.add_argument("--skip_seg", action="store_true", help="used when `seg` already exists.")
    parser.add_argument("--radius", type=int, default=4, help="used together with `--seg_type trappedball`. Increase the value if unclosed pixels' high.")
    parser.add_argument("--save_color_seg", action="store_true", help="add this arg to show colorized segment results. It's a must when `trappedball` chosen.")
    parser.add_argument("--use_light_model", action="store_true", help="add this to use light-weighted model on low memory GPU.")
    parser.add_argument("--multi_clip", action="store_true", help="used for multi-clip inference. Set `path` to a folder where each sub-folder is a single clip.")
    parser.add_argument("--keep_line", action="store_true", help="used for keeping the original line in the final output.")
    parser.add_argument("--raft_res", type=int, default=320, help="change the resolution for the optical flow estimation. If the performance is bad on your case, you can change this to 640 to have a try.")
    parser.add_argument("--palette_seed", type=int, help="reset the palette RNG per reference frame for paired experiments")
    parser.add_argument("--fallback_path", help="backup-reference inputs with the same targets as --path")
    parser.add_argument("--fallback_min_score", type=float, default=0.50, help="minimum opaque vote to fill a region")
    parser.add_argument("--fallback_min_margin", type=float, default=0.10, help="minimum gap above the next competing vote")
    parser.add_argument("--fallback_flow_cycle_px", type=float,
                        help="also repair opaque regions with a forward-backward flow error above this many RAFT pixels")
    parser.add_argument("--fallback_flow_min_bad_fraction", type=float, default=0.50,
                        help="minimum fraction of inconsistent pixels in an opaque region")

    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    ckpt_path = args.checkpoint or Path("ckpt/basicpbc_light.pth" if args.use_light_model else "ckpt/basicpbc.pth")
    if not ckpt_path.is_file():
        parser.error(f"Checkpoint not found: {ckpt_path}")
    if args.palette_seed is not None and not 0 <= args.palette_seed < 2**32:
        parser.error("--palette_seed must be between 0 and 4294967295")
    if args.fallback_path and args.mode != "forward":
        parser.error("--fallback_path requires --mode forward for independent reference-target pairs")
    if not (0 < args.fallback_min_score <= 1 and 0 < args.fallback_min_margin <= 1):
        parser.error("Fallback thresholds must be greater than 0 and at most 1")
    if args.fallback_flow_cycle_px is not None:
        if not args.fallback_path or args.use_light_model:
            parser.error("--fallback_flow_cycle_px requires --fallback_path and the full BasicPBC model")
        if not math.isfinite(args.fallback_flow_cycle_px) or args.fallback_flow_cycle_px <= 0:
            parser.error("--fallback_flow_cycle_px must be finite and positive")
        if not 0 < args.fallback_flow_min_bad_fraction <= 1:
            parser.error("--fallback_flow_min_bad_fraction must be greater than 0 and at most 1")

    # Segmentation and diagnostic figures do not need the model or OpenCLIP.
    from basicsr.archs.basicpbc_arch import BasicPBC
    from basicsr.archs.basicpbc_light_arch import BasicPBC_light
    from basicsr.data.pbc_inference_dataset import PaintBucketInferenceDataset
    from basicsr.models.pbc_model import ModelInference

    path = args.path
    mode = args.mode
    seg_type = args.seg_type
    skip_seg = args.skip_seg
    radius = args.radius
    save_color_seg = args.save_color_seg
    use_light_model = args.use_light_model
    multi_clip = args.multi_clip
    raft_resolution= args.raft_res
    keep_line= args.keep_line

    if not skip_seg:
        generate_seg(path, seg_type, radius, save_color_seg, multi_clip, args.closing_size)
        if args.fallback_path:
            generate_seg(args.fallback_path, seg_type, radius, save_color_seg, multi_clip, args.closing_size)

    palette_seed = args.palette_seed
    if args.fallback_path and palette_seed is None:
        palette_seed = 42
    opt = {"root": path, "multi_clip": multi_clip, "mode": mode, "palette_seed": palette_seed}
    dataset = PaintBucketInferenceDataset(opt)
    dataloader = data.DataLoader(dataset, batch_size=1)
    if args.fallback_path:
        backup = PaintBucketInferenceDataset({**opt, "root": args.fallback_path})
        try:
            align_fallback_dataset(dataset, backup, multi_clip)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        backup_loader = data.DataLoader(backup, batch_size=1)

    if use_light_model:
        model = BasicPBC_light(
            descriptor_dim=128,
            keypoint_encoder=[32, 64, 128],
            GNN_layer_num=6,
            token_scale_list=[1, 3],
            token_crop_size=64,
            use_clip=True,
        )
    else:
        model = BasicPBC(
            ch_in=6,
            descriptor_dim=128,
            keypoint_encoder=[32, 64, 128],
            GNN_layer_num=9,
            use_clip=True,
            encoder_resolution=(640, 640),
            raft_resolution=(raft_resolution, raft_resolution),
            clip_resolution=(320, 320),
        )

    model.load_state_dict(load_params(ckpt_path))
    model = model.to(device).eval()

    model_inference = ModelInference(model, dataloader)
    if args.fallback_path:
        model_inference.inference_region_fallback(backup_loader, path, args.fallback_min_score,
                                                  args.fallback_min_margin, keep_line,
                                                  flow_cycle_px=args.fallback_flow_cycle_px,
                                                  min_bad_fraction=args.fallback_flow_min_bad_fraction)
    else:
        model_inference.inference_multi_gt(path, keep_line)
