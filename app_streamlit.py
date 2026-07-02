import streamlit as st
import requests
from PIL import Image
import io
import base64
import pandas as pd

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Hệ thống Chẩn đoán Hình thái Polyp Đại Trực Tràng",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
    <style>

    .main-title { 
        font-size: 34px !important; 
        font-weight: 800; 
        background: linear-gradient(45deg, #1E3A8A, #3B82F6, #0D9488);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center; 
        padding: 15px 0px; 
        margin-bottom: 20px;
        border-bottom: 3px solid #3B82F6;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }

    h3 {
        color: #1E293B !important;
        font-weight: 700 !important;
        border-left: 5px solid #0D9488;
        padding-left: 10px;
    }

    .card-0 { 
        border-left: 6px solid #2563EB !important; 
        background-color: #EFF6FF !important; 
        color: #1E40AF !important;
        padding: 14px; 
        margin: 10px 0px; 
        border-radius: 8px;
        font-size: 15px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    .card-1 { 
        border-left: 6px solid #D97706 !important; 
        background-color: #FEF3C7 !important; 
        color: #92400E !important;
        padding: 14px; 
        margin: 10px 0px; 
        border-radius: 8px;
        font-size: 15px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    .card-2 { 
        border-left: 6px solid #DC2626 !important; 
        background-color: #FEE2E2 !important; 
        color: #991B1B !important;
        padding: 14px; 
        margin: 10px 0px; 
        border-radius: 8px;
        font-size: 15px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    .card-text {
        font-weight: 700 !important;
        font-size: 16px !important;
    }

    </style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="main-title">🩺 ĐỒ ÁN TỐT NGHIỆP: PIPELINE PHÂN ĐOẠN VÀ NHẬN DIỆN HÌNH THÁI POLYPS</div>',
    unsafe_allow_html=True
)

st.write("")

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Thiết lập Mô hình")

    model_name = st.selectbox(
        "Chọn mô hình phân đoạn (Deep Learning):",
        ["unet", "unet++", "att_unet", "resunet"],
        index=1
    )

    st.markdown("---")

    st.markdown(
        "**Phân loại học máy:** K-Means Clustering ($K=3$)"
    )

# =========================================================
# FILE UPLOADER
# =========================================================

uploaded_file = st.file_uploader(
    "Chọn ảnh nội soi cần phân tích...",
    type=["jpg", "png", "jpeg"]
)

# =========================================================
# MAIN PROCESS
# =========================================================

if uploaded_file:

    img_org = Image.open(uploaded_file)

    c1, c2 = st.columns([1, 2])

    # =====================================================
    # LEFT PANEL
    # =====================================================

    with c1:

        st.subheader("📷 Ảnh nội soi đầu vào")

        st.image(
            img_org,
            use_container_width=True
        )

        run_btn = st.button(
            "🔎 Khởi chạy phân tích hệ thống",
            type="primary",
            use_container_width=True
        )

    # =====================================================
    # RIGHT PANEL
    # =====================================================

    with c2:

        if run_btn:

            with st.spinner(
                "Hệ thống đang xử lý phân đoạn và trích xuất đặc trưng..."
            ):

                # =============================================
                # CALL API
                # =============================================

                res = requests.post(
                    "http://127.0.0.1:8000/predict/",

                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    },

                    data={
                        "model_name": model_name
                    }
                ).json()

                # =============================================
                # ERROR CHECK
                # =============================================

                if "error" in res:

                    st.error(res["error"])

                    st.stop()

                # =============================================
                # DECODE IMAGES
                # =============================================

                mask_img = Image.open(
                    io.BytesIO(
                        base64.b64decode(res["mask"])
                    )
                )

                overlay_img = Image.open(
                    io.BytesIO(
                        base64.b64decode(res["overlay"])
                    )
                )

                # =============================================
                # SHOW RESULT IMAGES
                # =============================================

                st.subheader("🔮 Kết quả mô hình")

                res_col1, res_col2 = st.columns(2)

                with res_col1:

                    st.image(
                        mask_img,
                        caption="Mặt nạ phân đoạn (Mask)",
                        use_container_width=True
                    )

                with res_col2:

                    st.image(
                        overlay_img,
                        caption="Ảnh phủ đè tâm tổn thương",
                        use_container_width=True
                    )

                # =============================================
                # SUMMARY
                # =============================================

                st.subheader(
                    "📊 Kết luận phân loại hình thái tự động"
                )

                st.metric(
                    label="Số lượng ổ tổn thương phát hiện",
                    value=f"{res['total_objects']} đốm"
                )

                # =============================================
                # GLOBAL DIAGNOSIS
                # =============================================

                if res["global_cluster_id"] == 2:

                    st.error(
                        f"⚠️ Kết luận tổng thể: {res['global_cluster_name']}"
                    )

                else:

                    st.success(
                        "✅ Ảnh nội soi thuộc dạng đơn tổn thương"
                    )

                # =============================================
                # FEATURES TABLE
                # =============================================

                if res["features"]:

                    df = pd.DataFrame(res["features"])

                    # =========================================
                    # COLUMN MAPPING
                    # =========================================

                    columns_mapping = {

                        "object_id": "ID",

                        "centroid_x": "Tâm X",

                        "centroid_y": "Tâm Y",

                        "circularity": "Circularity",

                        "eccentricity": "Eccentricity",

                        "solidity": "Solidity",

                        "aspect_ratio": "Aspect Ratio",

                        "extent": "Extent",

                        "area_ratio": "Area Ratio",

                        "normalized_area": "Norm Area",

                        "local_cluster_id": "Cụm cục bộ",

                        "global_cluster_id": "Cụm tổng thể"
                    }

                    # =========================================
                    # FILTER AVAILABLE COLUMNS
                    # =========================================

                    available_cols = [

                        col for col in columns_mapping.keys()

                        if col in df.columns
                    ]

                    # =========================================
                    # BUILD VIEW TABLE
                    # =========================================

                    df_view = df[available_cols].rename(
                        columns={
                            col: columns_mapping[col]
                            for col in available_cols
                        }
                    )

                    # =========================================
                    # SHOW TABLE
                    # =========================================

                    st.dataframe(

                        df_view.style.format({

                            "Circularity": "{:.4f}",

                            "Eccentricity": "{:.4f}",

                            "Solidity": "{:.4f}",

                            "Aspect Ratio": "{:.4f}",

                            "Extent": "{:.4f}",

                            "Area Ratio": "{:.4f}",

                            "Norm Area": "{:.4f}"

                        }),

                        use_container_width=True,

                        hide_index=True
                    )

                    # =========================================
                    # MEDICAL DIAGNOSIS CARDS
                    # =========================================

                    st.markdown(
                        "### 📝 Chẩn đoán hình thái lâm sàng cơ bản:"
                    )

                    for feat in res["features"]:

                        c_id = feat["object_id"]

                        cluster_type = feat["local_cluster_id"]

                        c_name = feat["local_cluster_name"]

                        # =====================================
                        # CARD STYLE
                        # =====================================

                        card_style = f"card-{cluster_type}"

                        # =====================================
                        # CARD RENDER
                        # =====================================

                        st.markdown(

                            f'''
                            <div class="{card_style}">
                                📌 <span class="card-text">
                                Vật thể {c_id}:
                                </span>
                                {c_name}
                            </div>
                            ''',

                            unsafe_allow_html=True
                        )

                else:

                    st.info(
                        "Không phát hiện đặc trưng hình thái do ảnh trống."
                    )