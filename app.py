import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import zipfile
import os
import torch
from colorizers import siggraph17, preprocess_img, postprocess_tens

st.set_page_config(page_title="AI Fotórestaurátor & CEWE Előkészítő", layout="wide")

# --- JELSZÓVÉDELEM ---
def check_password():
    def password_entered():
        if st.session_state["password"] == st.secrets["APP_PASSWORD"]:
            st.session_state["password_correct"] = True
            del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False

    if st.session_state.get("password_correct", False):
        return True

    st.title("🔒 Privát Családi Fotórestaurátor")
    st.text_input("Kérlek, add meg a jelszót a belépéshez:", type="password", on_change=password_entered, key="password")
    
    if "password_correct" in st.session_state and not st.session_state["password_correct"]:
        st.error("😕 Hibás jelszó! Próbáld újra.")
    return False

if not check_password():
    st.stop()

# --- MODELL BETÖLTÉSE (SIGGRAPH17 - TERMÉSZETES BŐRTÓNUSOK) ---
@st.cache_resource
def load_model():
    model = siggraph17(pretrained=True).eval()
    return model

def sharpen_and_denoise(pil_img, sharpness_factor, contrast_factor):
    img_np = np.array(pil_img)
    denoised = cv2.bilateralFilter(img_np, d=5, sigmaColor=35, sigmaSpace=35)
    gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
    unsharp = cv2.addWeighted(denoised, 1.0 + (sharpness_factor - 1.0) * 0.8, gaussian, -(sharpness_factor - 1.0) * 0.8, 0)
    res_pil = Image.fromarray(unsharp)
    if contrast_factor != 1.0:
        res_pil = ImageEnhance.Contrast(res_pil).enhance(contrast_factor)
    return res_pil

def colorize_image(pil_img, model, saturation_boost=1.15):
    img_np = np.array(pil_img.convert("RGB"))
    tens_l_orig, tens_l_rs = preprocess_img(img_np, HW=(256, 256))
    with torch.no_grad():
        out_ab = model(tens_l_rs).cpu()
    out_img = postprocess_tens(tens_l_orig, out_ab)
    res_pil = Image.fromarray((out_img * 255).astype("uint8"))
    if saturation_boost != 1.0:
        res_pil = ImageEnhance.Color(res_pil).enhance(saturation_boost)
    return res_pil
def prepare_for_cewe(pil_img, paper_size):
    sizes = {
        "Eredeti arány megtartása (300 DPI)": None,
        "10x15 cm (1205 x 1795 px)": (1205, 1795),
        "13x18 cm (1500 x 2102 px)": (1500, 2102),
        "15x20 cm (1795 x 2398 px)": (1795, 2398),
        "20x30 cm / A4 (2398 x 3543 px)": (2398, 3543),
    }
    target = sizes[paper_size]
    if target is None:
        return pil_img

    w, h = pil_img.size
    target_w, target_h = (target[0], target[1]) if w < h else (target[1], target[0])

    pil_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    offset = ((target_w - pil_img.width) // 2, (target_h - pil_img.height) // 2)
    canvas.paste(pil_img, offset)
    return canvas

st.title("🖼️ Régi Fotó Színező, Élesítő & CEWE Nyomtatás Előkészítő")
st.markdown("Tölts fel régi fekete-fehér tablóképeket! A program kiélesíti a részleteket, kiszínezi a fotót, és **300 DPI-s, vágásbiztos CEWE fotópapír-méretre** alakítja.")

with st.sidebar:
    st.header("⚙️ Beállítások")
    do_colorize = st.checkbox("AI Színezés bekapcsolása", value=True)
    saturation = st.slider("Színek élénksége", 0.8, 1.6, 1.15, 0.05)
    sharpness = st.slider("Arcok élesítése (Unsharp Mask)", 1.0, 2.5, 1.5, 0.1)
    contrast = st.slider("Kontraszt javítása", 0.8, 1.5, 1.1, 0.05)
    
    st.divider()
    st.subheader("🖨️ CEWE (DM / Rossmann) Méret")
    cewe_format = st.selectbox(
        "Válassz fotópapír méretet:",
        [
            "10x15 cm (1205 x 1795 px)",
            "13x18 cm (1500 x 2102 px)",
            "15x20 cm (1795 x 2398 px)",
            "20x30 cm / A4 (2398 x 3543 px)",
            "Eredeti arány megtartása (300 DPI)"
        ]
    )
    st.info("💡 **Tipp:** A program vékony fehér kerettel illeszti a képet a papírméretre, így a DM/Rossmann automata biztosan nem vágja le senki fejét vagy nevét!")

uploaded_files = st.file_uploader(
    "Húzd ide a lefotózott képeket (egyszerre többet is választhatsz)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True
)

if uploaded_files:
    model = load_model() if do_colorize else None
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        for idx, file in enumerate(uploaded_files):
            orig_img = Image.open(file).convert("RGB")
            processed = sharpen_and_denoise(orig_img, sharpness, contrast)
            
            if do_colorize:
                processed = colorize_image(processed, model, saturation)
                processed = ImageEnhance.Sharpness(processed).enhance(1.15)
            
            final_img = prepare_for_cewe(processed, cewe_format)
            
            st.subheader(f"📷 {file.name}")
            col1, col2 = st.columns(2)
            with col1:
                st.image(orig_img, caption="Eredeti fotó", use_container_width=True)
            with col2:
                st.image(final_img, caption="Kész (Színezett, élesített, CEWE-kész)", use_container_width=True)
            
            img_bytes = io.BytesIO()
            final_img.save(img_bytes, format="JPEG", quality=95, dpi=(300, 300))
            clean_name = f"CEWE_{os.path.splitext(file.name)[0]}.jpg"
            
            st.download_button(
                label=f"⬇️ Letöltés egyesével ({clean_name})",
                data=img_bytes.getvalue(),
                file_name=clean_name,
                mime="image/jpeg",
                key=f"dl_{idx}"
            )
            
            zf.writestr(clean_name, img_bytes.getvalue())
            st.divider()

    if len(uploaded_files) > 1:
        st.success(f"Minden ({len(uploaded_files)} db) kép elkészült 300 DPI-s CEWE nyomtatási minőségben!")
        st.download_button(
            label="📦 Összes kész fotó letöltése egyben (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="CEWE_kesz_tablokep_csomag.zip",
            mime="application/zip",
            type="primary"
        )
