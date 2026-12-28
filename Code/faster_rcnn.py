"""Faster R-CNN (torchvision) for 03_finetune (PRD 3.8): training that resumes after a disconnect, detection, and the
same scoring as YOLO and RT-DETR (Ultralytics DetMetrics). torch and pandas are imported inside the functions, so the
tests run without them."""
import io
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from autolabel import iou

THRESHOLDS = np.linspace(0.5, 0.95, 10)  # the IoU levels of mAP50-95


def to_xyxy(text, width, height):
    """YOLO label text (class xc yc w h, 0-1) -> (class ids, boxes x0 y0 x1 y1 in pixels)."""
    rows = np.array([line.split() for line in text.splitlines() if line.strip()], np.float32).reshape(-1, 5)
    centre, size = rows[:, 1:3], rows[:, 3:]
    scale = np.array([width, height, width, height], np.float32)
    return rows[:, 0].astype(np.int64), np.concatenate([centre - size / 2, centre + size / 2], 1) * scale


def label_file(image):
    """.../images/... -> .../labels/....txt, the rule Ultralytics uses."""
    parts = list(Path(image).parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def match(pred_classes, pred_boxes, true_classes, true_boxes):
    """Detections ordered by confidence, highest first -> (detections, 10) bool: is it a hit at IoU 0.50 ... 0.95.
    Each level is matched on its own and an object is taken once per level, the rule Ultralytics uses."""
    hit = np.zeros((len(pred_classes), len(THRESHOLDS)), bool)
    taken = np.zeros((len(true_classes), len(THRESHOLDS)), bool)
    if not len(true_classes):
        return hit
    levels = np.arange(len(THRESHOLDS))
    for n, (cls, box) in enumerate(zip(pred_classes, pred_boxes)):
        overlap = np.array([iou(true, box) if c == cls else 0.0 for c, true in zip(true_classes, true_boxes)])
        free = np.where(taken, 0.0, overlap[:, None])
        best = free.argmax(0)
        hit[n] = free[best, levels] >= THRESHOLDS
        taken[best, levels] |= hit[n]
    return hit


def score(images, names, plot_dir=None):
    """images: [(name, (confidence, class, boxes), (true class, true boxes))] -> the `box` metrics model.val() returns.
    With plot_dir, also writes BoxPR_curve.png and the other curves there."""
    from ultralytics.utils.metrics import DetMetrics

    metrics = DetMetrics(names=dict(enumerate(names)))
    for name, (conf, cls, boxes), (true_cls, true_boxes) in images:
        order = np.argsort(-conf, kind="stable")
        conf, cls, boxes = conf[order], cls[order], boxes[order]
        metrics.update_stats({"tp": match(cls, boxes, true_cls, true_boxes), "conf": conf, "pred_cls": cls,
                              "target_cls": true_cls, "target_img": np.unique(true_cls), "im_name": name})
    metrics.process(save_dir=Path(plot_dir or "."), plot=plot_dir is not None)
    return metrics.box


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model(name, classes, imgsz):
    """A torchvision detector with COCO weights and a new last layer for our classes."""
    from torchvision.models import detection

    model = getattr(detection, name)(weights="DEFAULT", min_size=imgsz, max_size=imgsz,
                                     box_score_thresh=0.001, box_detections_per_img=300)  # as Ultralytics val()
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = detection.faster_rcnn.FastRCNNPredictor(features, classes + 1)  # 0 is background
    return model


def freeze_batchnorm(model):
    """A batch of 4 photos is too small to update the BatchNorm averages."""
    import torch

    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()
            layer.requires_grad_(False)


def read_image(path):
    import torch

    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"))
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255


def load(paths):
    """A training batch: images and targets, with class + 1 because 0 is background."""
    import torch

    images, targets = [], []
    for path in paths:
        images.append(read_image(path))
        height, width = images[-1].shape[1:]
        classes, boxes = to_xyxy(label_file(path).read_text(), width, height)
        targets.append({"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(classes + 1)})
    return images, targets


def images_in(data_yaml, split):
    data = json.loads(Path(data_yaml).read_text())  # the notebook writes each fold's data.yaml as JSON
    return sorted((Path(data["path"]) / data[split]).iterdir())


def predict(model, paths):
    """-> per photo: path, (height, width), confidence, class (0-based), boxes in pixels"""
    import torch

    model.eval()
    for path in paths:
        image = read_image(path)
        with torch.inference_mode():
            out = model([image.to(device())])[0]
        yield path, tuple(image.shape[1:]), out["scores"].cpu(), out["labels"].cpu() - 1, out["boxes"].cpu()


def evaluate(model, paths, names, plot_dir=None):
    images = [(str(path), (conf.numpy(), cls.numpy(), boxes.numpy()), to_xyxy(label_file(path).read_text(), w, h))
              for path, (h, w), conf, cls, boxes in predict(model, paths)]
    return score(images, names, plot_dir)


def save(checkpoint, path):
    """Overwrite the file in place, as Ultralytics does with its checkpoints."""
    import torch

    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    Path(path).write_bytes(buffer.getvalue())


def train(data_yaml, run_dir, model_name, names, epochs, patience, imgsz, batch, seed, lr, momentum, weight_decay,
          workers=2):
    """Train on one fold and keep the epoch with the best validation mAP50-95 in run_dir/weights/best.pt.
    Stops after `patience` epochs without improvement. last.pt is written every epoch, so a rerun continues."""
    import pandas as pd
    import torch

    torch.manual_seed(seed)
    dev = device()
    run_dir = Path(run_dir)
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    last, best = run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt"
    state = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    if state and state["optimizer"] is None:  # it had finished, only the "done" mark was lost
        return str(best)
    model = build_model(model_name, len(names), imgsz).to(dev)
    freeze_batchnorm(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=momentum,
                                weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    epoch, best_epoch, best_score, history = 0, 0, 0.0, []
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, best_epoch, best_score, history = (state[k] for k in ("epoch", "best_epoch", "best_score", "history"))
        print("resuming after epoch", epoch)
    shuffle = torch.Generator()
    loader = torch.utils.data.DataLoader(images_in(data_yaml, "train"), batch_size=batch, shuffle=True,
                                         generator=shuffle, num_workers=workers, collate_fn=load)
    val = images_in(data_yaml, "val")
    while epoch < epochs and epoch - best_epoch < patience:
        epoch += 1
        started = time.time()
        shuffle.manual_seed(seed + epoch)  # the same order again after a resume
        model.train()
        freeze_batchnorm(model)
        # the first epoch starts with a small learning rate, as in torchvision's references/detection/engine.py
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, 0.001, total_iters=max(1, min(1000, len(loader) - 1))) if epoch == 1 else None
        total = 0.0
        for images, targets in loader:
            images = [image.to(dev) for image in images]
            targets = [{k: v.to(dev) for k, v in target.items()} for target in targets]
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise SystemExit(f"Training stopped: the loss is {loss.item()} at epoch {epoch}.")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if warmup:
                warmup.step()
            total += loss.item()
        metrics = evaluate(model, val, names)
        if metrics.map > best_score or best_score == 0:
            best_epoch, best_score = epoch, float(metrics.map)
            save({"model": model.state_dict(), "model_name": model_name, "names": list(names), "imgsz": imgsz}, best)
        history.append({"epoch": epoch, "train/loss": total / len(loader),
                        "metrics/precision(B)": float(metrics.mp), "metrics/recall(B)": float(metrics.mr),
                        "metrics/mAP50(B)": float(metrics.map50), "metrics/mAP50-95(B)": float(metrics.map)})
        pd.DataFrame(history).to_csv(run_dir / "results.csv", index=False)
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
              "epoch": epoch, "best_epoch": best_epoch, "best_score": best_score, "history": history}, last)
        print(f"epoch {epoch}/{epochs}: loss {total / len(loader):.3f}, val mAP50 {metrics.map50:.3f}, "
              f"mAP50-95 {metrics.map:.3f} (best: epoch {best_epoch}), {time.time() - started:.0f} s")
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["model"])
    evaluate(model, val, names, plot_dir=run_dir)  # the curves Ultralytics draws after training
    save({"optimizer": None, "epoch": epoch}, last)  # finished; drops the large resume state
    return str(best)


class Detector:
    """A trained Faster R-CNN with the two Ultralytics calls the notebook makes (val, predict)."""

    def __init__(self, weights):
        import torch

        state = torch.load(weights, map_location="cpu", weights_only=False)
        self.names = state["names"]
        self.model = build_model(state["model_name"], len(self.names), state["imgsz"])
        self.model.load_state_dict(state["model"])
        self.model.to(device())

    def val(self, data, split, **_):
        return SimpleNamespace(box=evaluate(self.model, images_in(data, split), self.names))

    def predict(self, images, conf, **_):
        for path, shape, scores, classes, boxes in predict(self.model, images):
            keep = scores > conf
            found = SimpleNamespace(conf=scores[keep], cls=classes[keep], xyxy=boxes[keep])
            yield SimpleNamespace(path=str(path), orig_shape=shape, boxes=found)


def check_scoring(yolo_weights, data_yaml, names, imgsz, dev):
    """Is score() the same as Ultralytics? Run val() of a trained YOLO on the test photos, keep the detections it made
    and score them again. -> (their mAP50, mAP50-95), (ours)"""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    images = []

    class Recorder(DetectionValidator):
        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            h, w = batch["img"].shape[2:]
            for pred, path in zip(preds, batch["im_file"]):
                found = tuple(pred[k].float().cpu().numpy() for k in ("conf", "cls", "bboxes"))
                images.append((path, found, to_xyxy(label_file(path).read_text(), w, h)))

    # rect=False: no extra border, so the boxes are in the photo's own pixels
    theirs = YOLO(yolo_weights).val(validator=Recorder, data=data_yaml, split="test", imgsz=imgsz, device=dev,
                                    rect=False, plots=False, verbose=False).box
    ours = score(images, names)
    return (theirs.map50, theirs.map), (ours.map50, ours.map)
