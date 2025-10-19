import os
import json
import yaml
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import gradio as gr

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# Global model lazy-load variables (mimic RCNN style)
MODEL = None
CATEGORIES = None


def load_categories(data_yaml_path='data.yaml', model=None):
    """Load category names from a data.yaml (YOLO format) or from a loaded YOLO model.

    Returns a list of category names (index 0 corresponds to class 0).
    """
    # Try data.yaml first
    if os.path.exists(data_yaml_path):
        try:
            with open(data_yaml_path, 'r', encoding='utf-8') as f:
                d = yaml.safe_load(f)
            names = d.get('names')
            if isinstance(names, dict):
                # dict mapping idx->name
                max_idx = max(int(k) for k in names.keys())
                out = [names.get(str(i), names.get(i, f'class_{i}')) for i in range(max_idx + 1)]
                return out
            if isinstance(names, list):
                return names
        except Exception:
            pass

    # Fall back to model names if model provided
    if model is not None:
        try:
            # ultralytics YOLO model stores names in model.model.names or model.names
            names_attr = None
            if hasattr(model, 'model') and hasattr(model.model, 'names'):
                names_attr = model.model.names
            elif hasattr(model, 'names'):
                names_attr = model.names
            if isinstance(names_attr, dict):
                max_idx = max(int(k) for k in names_attr.keys())
                out = [names_attr.get(i, names_attr.get(str(i), f'class_{i}')) for i in range(max_idx + 1)]
                return out
            if isinstance(names_attr, (list, tuple)):
                return list(names_attr)
        except Exception:
            pass

    # Default fallback
    return ['object']


def load_model(checkpoint_path='runs/detect/train7/weights/best.pt', data_yaml='data.yaml'):
    """Load a YOLO model and return (model, categories).
    This mimics the RCNN loader style: preloads model and category names.
    """
    global MODEL, CATEGORIES
    if MODEL is not None:
        return MODEL, CATEGORIES

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Model checkpoint not found: {checkpoint_path}')

    model = YOLO(checkpoint_path)
    categories = load_categories(data_yaml, model=model)

    MODEL = model
    CATEGORIES = categories
    return MODEL, CATEGORIES


def draw_boxes(image_rgb, boxes, labels, scores, category_names, score_thr=0.5):
    out = image_rgb.copy()
    for box, cls, score in zip(boxes, labels, scores):
        if score < score_thr:
            continue
        x1, y1, x2, y2 = [int(x) for x in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        class_name = category_names[int(cls)] if 0 <= int(cls) < len(category_names) else str(int(cls))
        text = f"{class_name}: {float(score):.2f}"
        ((text_w, text_h), _) = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - text_h - 6), (x1 + text_w + 6, y1), (0, 255, 0), -1)
        cv2.putText(out, text, (x1 + 3, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out


def censor_image(image_rgb, boxes, scores, threshold=0.5, blur_ksize=(51, 51)):
    censored = image_rgb.copy()
    for box, score in zip(boxes, scores):
        if score < threshold:
            continue
        x1, y1, x2, y2 = [int(x) for x in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(censored.shape[1], x2), min(censored.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = censored[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        try:
            blurred = cv2.GaussianBlur(roi, blur_ksize, 0)
            censored[y1:y2, x1:x2] = blurred
        except Exception:
            # fallback: pixelate
            small = cv2.resize(roi, (max(1, (x2-x1)//10), max(1, (y2-y1)//10)), interpolation=cv2.INTER_LINEAR)
            censored[y1:y2, x1:x2] = cv2.resize(small, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
    return censored


# Global placeholders (will be set on first call)
MODEL = None
CATEGORIES = None


def process_pil_image(pil_img, score_thresh=0.5, checkpoint_path='runs/detect/train7/weights/best.pt'):
    """Gradio handler: takes a PIL image and returns (annotated, censored) images as numpy arrays (RGB)."""
    global MODEL, CATEGORIES
    if MODEL is None:
        MODEL, CATEGORIES = load_model(checkpoint_path)

    # Convert PIL to RGB numpy
    image_rgb = np.array(pil_img.convert('RGB'))

    # Run YOLO prediction
    # The ultralytics YOLO object accepts image arrays or paths
    results = MODEL(image_rgb, conf=score_thresh)
    if len(results) == 0:
        # nothing detected
        return image_rgb, image_rgb

    res = results[0]
    boxes = []
    scores = []
    classes = []
    try:
        # Prefer vectorized access
        xyxy = res.boxes.xyxy.cpu().numpy() if hasattr(res.boxes, 'xyxy') else np.asarray(res.boxes.xyxy)
        confs = res.boxes.conf.cpu().numpy() if hasattr(res.boxes, 'conf') else np.asarray(res.boxes.conf)
        clss = res.boxes.cls.cpu().numpy() if hasattr(res.boxes, 'cls') else np.asarray(res.boxes.cls)
        boxes = xyxy.tolist() if xyxy is not None else []
        scores = confs.tolist() if confs is not None else []
        classes = clss.tolist() if clss is not None else []
    except Exception:
        # fallback iterate
        for b in getattr(res, 'boxes', []):
            try:
                xy = b.xyxy[0]
                conf = float(b.conf[0]) if hasattr(b, 'conf') else float(b.conf)
                cls = int(b.cls[0]) if hasattr(b, 'cls') else int(b.cls)
                boxes.append([float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3])])
                scores.append(conf)
                classes.append(cls)
            except Exception:
                continue

    annotated = draw_boxes(image_rgb, boxes, classes, scores, CATEGORIES or ['object'], score_thr=score_thresh)
    censored = censor_image(image_rgb, boxes, scores, threshold=score_thresh)

    return annotated, censored


def main():
    try:
        import gradio as gr
    except Exception:
        print('Gradio not installed. Install with: pip install gradio')
        return

    # Preload model so first request isn't too slow
    try:
        load_model()
    except Exception as e:
        print('Warning: could not preload model:', e)

    iface = gr.Interface(
        fn=lambda img, thr: process_pil_image(img, float(thr)),
        inputs=[gr.Image(type='pil', label='Input Image'), gr.Slider(0.0, 1.0, value=0.5, label='Score threshold')],
        outputs=[gr.Image(type='numpy', label='Detections (annotated)'), gr.Image(type='numpy', label='Censored')],
        title='YOLO Harmful Object Detection',
        description='Upload an image and the YOLO model will display detections and a censored version.',
        allow_flagging='never'
    )

    iface.launch(server_name='0.0.0.0',server_port=7861, share=False)


if __name__ == '__main__':
    main()
