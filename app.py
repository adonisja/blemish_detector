# app.py
import gradio as gr
from PIL import Image
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

# Model from Hugging Face Hub (starter). It's a segmentation model producing masks.
HF_MODEL = "jonathandinu/face-parsing"  # SegFormer-based face parsing model

# Load processor + model
processor = AutoImageProcessor.from_pretrained(HF_MODEL)
model = AutoModelForSemanticSegmentation.from_pretrained(HF_MODEL)

def detect_blemishes(pil_img: Image.Image) -> Image.Image:
    # Convert image to RGB and prepare
    img = pil_img.convert("RGB")
    inputs = processor(img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        # outputs.logits shape: (1, num_labels, H, W)
        # jonathandinu/face-parsing model labels: 1=skin, 17=neck
        logits = outputs.logits
        # If model has >1 label, pick the most likely label per pixel:
        preds = logits.argmax(dim=1)[0].cpu().numpy()  # shape HxW (labels)
        # Build mask where label == 1 (skin) or 17 (neck)
        face_mask = ((preds == 1) | (preds == 17)).astype(np.uint8)

    # Resize mask to original image size (processor may have resized internally)
    mask = Image.fromarray((face_mask * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)
    mask_np = np.array(mask) // 255  # 0/1 mask same size as img

    img_np = np.array(img).astype(np.uint8)
    # Convert image to grayscale intensity for simple blemish detection
    gray = img_np.mean(axis=2)

    # Mean intensity of skin pixels (avoid divide by zero)
    skin_pixels = gray[mask_np == 1]
    if skin_pixels.size == 0:
        return img  # no face detected; return original

    mean_skin = skin_pixels.mean()

    # Heuristic: darker-than-average skin patches (tweak factor if too sensitive)
    threshold = mean_skin * 0.75
    blemish_mask = (gray < threshold) & (mask_np == 1)

    # Create overlay: mark blemishes in semi-transparent red
    overlay = img_np.copy()
    overlay[blemish_mask] = [255, 0, 0]  # red marks

    # Blend original & overlay for semi-transparent effect
    alpha = 0.6
    blended = (img_np * (1 - alpha) + overlay * alpha).astype(np.uint8)

    return Image.fromarray(blended)

title = "Simple Facial Blemish Detector"
description = "Upload a clear face photo. The app highlights potential darker patches on the skin (simple heuristic demo). Not a medical tool."

demo = gr.Interface(
    fn=detect_blemishes,
    inputs=gr.Image(type="pil", label="Upload face image"),
    outputs=gr.Image(type="pil", label="Detected blemishes"),
    title=title,
    description=description,
    allow_flagging="never"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
