import os
import cv2
import numpy as np
from skimage.measure import label, regionprops

def extract_features_from_array(mask_array, image_name="live_query.png"):
    """
    Trích xuất 7 đặc trưng hình thái trực tiếp từ mảng numpy mask nhị phân (0 và 1 hoặc 0 và 255)
    """
    # Chuẩn hóa về dạng nhị phân 0 và 1
    mask_bin = (mask_array > 0.5).astype(np.uint8)

    # Gán nhãn các vùng liên thông
    labeled = label(mask_bin)
    regions = regionprops(labeled)

    if len(regions) == 0:
        return []

    all_features = []
    total_mask_area = np.sum(mask_bin == 1) + 1e-6
    total_objects_in_img = len(regions)
    h, w = mask_bin.shape[:2]

    for idx, region in enumerate(regions, start=1):
        area = region.area
        perimeter = region.perimeter

        if perimeter == 0:
            continue

        solidity = region.solidity
        eccentricity = region.eccentricity

        minr, minc, maxr, maxc = region.bbox
        obj_height = maxr - minr
        obj_width = maxc - minc

        aspect_ratio = obj_width / (obj_height + 1e-6)
        circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-6)
        extent = region.extent

        area_ratio = area / total_mask_area
        normalized_area = area / (w * h)

        centroid_y, centroid_x = region.centroid

        features = {
            "image_name": image_name,
            "object_id": idx,
            "total_objects": total_objects_in_img,
            "centroid_x": int(centroid_x),
            "centroid_y": int(centroid_y),
            "circularity": float(circularity),
            "eccentricity": float(eccentricity),
            "solidity": float(solidity),
            "aspect_ratio": float(aspect_ratio),
            "extent": float(extent),
            "area_ratio": float(area_ratio),
            "normalized_area": float(normalized_area)
        }
        all_features.append(features)

    return all_features

# Giữ nguyên hàm imread_unicode và extract_single_mask_features cũ của mày để tránh lỗi test hệ thống
def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img

def extract_single_mask_features(mask_path):
    mask = imread_unicode(mask_path)
    if mask is None:
        raise ValueError(f"Không đọc được file mask tại đường dẫn: {mask_path}")
    return extract_features_from_array(mask, os.path.basename(mask_path))