import io
import sys
import torch
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, UploadFile, File, Form
from PIL import Image
import base64
import joblib

# =========================================================
# IMPORT MODULE
# =========================================================

sys.path.append(r"D:\Tài liệu đồ án\Project")

from moduel import extract_features_from_array

from models.unet import UNet
from models.unetplusplus import UNetPlusPlus
from models.unetattention import EffB5AttentionUNet
from models.resunet import ResUNet

# =========================================================
# FASTAPI
# =========================================================

app = FastAPI()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# LOAD SEGMENTATION MODELS
# =========================================================

def load_model(model_class, weight_path):
    model = model_class()

    model.load_state_dict(
        torch.load(weight_path, map_location=DEVICE),
        strict=False
    )

    model.to(DEVICE)
    model.eval()

    return model


models = {
    "unet": load_model(
        UNet,
        "weights/unet_kvasir_best1.pth"
    ),

    "unet++": load_model(
        UNetPlusPlus,
        "weights/UNetPP3_best.pth"
    ),

    "att_unet": load_model(
        EffB5AttentionUNet,
        "weights/AttentionUNet3_kvasir_best.pth"
    ),

    "resunet": load_model(
        ResUNet,
        "weights/ResUNet_kvasir_best.pth"
    ),
}

# =========================================================
# LOAD KMEANS + SCALER
# =========================================================

SCALER_PATH = r"D:\Tài liệu đồ án\Project\K-means\morphological_scaler.joblib"

KMEANS_PATH = r"D:\Tài liệu đồ án\Project\K-means\morphological_kmeans_k3.joblib"

scaler = joblib.load(SCALER_PATH)

kmeans_model = joblib.load(KMEANS_PATH)

# =========================================================
# CLUSTER NAMES
# =========================================================

CLUSTER_NAMES = {
    0: "Cụm 0: Polyp hình khối tròn, đường biên nhẵn",
    1: "Cụm 1: Polyp dáng thuôn dài / biên gồ ghề",
    2: "Cụm 2: Đa tổn thương / Multi-lesion"
}

# =========================================================
# TRANSFORM
# =========================================================

transform = A.Compose([
    A.Resize(
        256,
        256,
        interpolation=cv2.INTER_LINEAR,
        mask_interpolation=cv2.INTER_NEAREST
    ),

    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),

    ToTensorV2(),
])

# =========================================================
# API
# =========================================================

@app.post("/predict/")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form(...)
):

    try:

        # =================================================
        # CHECK MODEL
        # =================================================

        if model_name not in models:
            return {
                "error": "Invalid model name"
            }

        # =================================================
        # READ IMAGE
        # =================================================

        contents = await file.read()

        image_pil = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        w, h = image_pil.size

        original = np.array(image_pil)

        # =================================================
        # SEGMENTATION
        # =================================================

        transformed = transform(image=original)

        img_tensor = transformed["image"].unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            output = models[model_name](img_tensor)

            if isinstance(output, (list, tuple)):
                output = output[-1]

            pred = torch.sigmoid(output)

            pred_bin = (pred > 0.5).float()

        # =================================================
        # MASK PROCESSING
        # =================================================

        mask = pred_bin.squeeze().cpu().numpy().astype(np.float32)

        mask = cv2.resize(
            mask,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        mask_bin = (mask > 0.5).astype(np.uint8)

        # =================================================
        # REMOVE SMALL OBJECTS
        # =================================================

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_bin,
            connectivity=8
        )

        min_size = int((w * h) / (256 * 256) * 100)

        mask_clean = np.zeros_like(mask_bin)

        for i in range(1, num_labels):

            if stats[i, cv2.CC_STAT_AREA] >= min_size:
                mask_clean[labels == i] = 1

        mask_bin = mask_clean

        # =================================================
        # FEATURE EXTRACTION
        # =================================================

        raw_features = extract_features_from_array(
            mask_bin,
            image_name=file.filename
        )

        # =================================================
        # TOTAL OBJECTS
        # =================================================

        total_objects = len(raw_features)

        # =================================================
        # GLOBAL CLUSTER
        # =================================================

        if total_objects >= 2:

            global_cluster_id = 2

            global_cluster_name = CLUSTER_NAMES[2]

        else:

            global_cluster_id = None

            global_cluster_name = "Single lesion"

        # =================================================
        # OVERLAY IMAGE
        # =================================================

        overlay_bgr = cv2.cvtColor(
            original.copy(),
            cv2.COLOR_RGB2BGR
        )

        # =================================================
        # RED MASK OVERLAY
        # =================================================

        mask_color = np.array(
            [0, 0, 255],
            dtype=np.float32
        )

        alpha = 0.4

        mask_indices = (mask_bin == 1)

        if np.any(mask_indices):

            overlay_f = overlay_bgr.astype(np.float32)

            overlay_f[mask_indices] = (
                (1 - alpha) * overlay_f[mask_indices]
                + alpha * mask_color
            )

            overlay_bgr = overlay_f.astype(np.uint8)

        # =================================================
        # FEATURES LIST
        # =================================================

        features_list = []

        # =================================================
        # LOOP EACH POLYP
        # =================================================

        for idx, feat in enumerate(raw_features):

            # =============================================
            # INPUT VECTOR
            # =============================================

            input_vector = np.array([[
                feat["circularity"],
                feat["eccentricity"],
                feat["solidity"],
                feat["aspect_ratio"],
                feat["extent"],
                feat["area_ratio"],
                feat["normalized_area"]
            ]])

            # =============================================
            # SCALE FEATURES
            # =============================================

            scaled_vector = scaler.transform(input_vector)

            # =============================================
            # LOCAL KMEANS PREDICTION
            # =============================================

            local_cluster_id = int(
                kmeans_model.predict(scaled_vector)[0]
            )

            # =============================================
            # LOCAL ONLY ALLOW 0 / 1
            # =============================================

            if local_cluster_id == 2:
                local_cluster_id = 1

            local_cluster_name = CLUSTER_NAMES.get(
                local_cluster_id,
                f"Cụm không xác định ({local_cluster_id})"
            )

            # =============================================
            # GLOBAL CLUSTER
            # =============================================

            feat["global_cluster_id"] = (
                global_cluster_id
                if global_cluster_id is not None
                else local_cluster_id
            )

            feat["global_cluster_name"] = (
                global_cluster_name
                if global_cluster_id is not None
                else local_cluster_name
            )

            # =============================================
            # LOCAL CLUSTER
            # =============================================

            feat["local_cluster_id"] = local_cluster_id

            feat["local_cluster_name"] = local_cluster_name

            # backward compatibility
            feat["cluster_id"] = feat["global_cluster_id"]

            feat["cluster_name"] = feat["global_cluster_name"]

            features_list.append(feat)

            # =============================================
            # DRAW CENTER POINT
            # =============================================

            cx = feat["centroid_x"]
            cy = feat["centroid_y"]

            cv2.circle(
                overlay_bgr,
                (cx, cy),
                radius=6,
                color=(255, 255, 255),
                thickness=-1
            )

            # =============================================
            # COLOR BY LOCAL CLUSTER
            # =============================================

            if local_cluster_id == 0:

                dot_color = (0, 255, 0)

            else:

                dot_color = (255, 0, 0)

            cv2.circle(
                overlay_bgr,
                (cx, cy),
                radius=4,
                color=dot_color,
                thickness=-1
            )

            # =============================================
            # PUT POLYP INDEX
            # =============================================

            cv2.putText(
                overlay_bgr,
                f"{idx + 1}",
                (cx + 8, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # =============================================
            # PUT LOCAL LABEL
            # =============================================

            cv2.putText(
                overlay_bgr,
                f"L{local_cluster_id}",
                (cx + 8, cy + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

        # =================================================
        # ENCODE MASK
        # =================================================

        mask_vis = (mask_bin * 255).astype(np.uint8)

        _, mask_png = cv2.imencode(".png", mask_vis)

        _, overlay_png = cv2.imencode(".png", overlay_bgr)

        # =================================================
        # RESPONSE
        # =================================================

        return {

            # Images
            "mask": base64.b64encode(
                mask_png
            ).decode("utf-8"),

            "overlay": base64.b64encode(
                overlay_png
            ).decode("utf-8"),

            # Statistics
            "total_objects": total_objects,

            # Global cluster
            "global_cluster_id": global_cluster_id,

            "global_cluster_name": global_cluster_name,

            # Individual polyps
            "features": features_list
        }

    except Exception as e:

        return {
            "error": str(e)
        }