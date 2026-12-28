import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import zipfile
import os

st.set_page_config(page_title="Fotójavító & CEWE Nyomtatás Előkészítő", layout="wide")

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

    st.title("🔒 Privát Családi Fotóelőkészítő")
    st.text_input("Kérlek, add meg a jelszót a belépéshez:", type="password", on_change=password_entered, key="password")
    
    if "password_correct" in st.session_state and not st.session_state["password_correct"]:
        st.error("😕 Hibás jelszó! Próbáld újra.")
    return False

if not check_password():
    st.stop()

# --- KÉPFELDOLGOZÓ FÜGGVÉNYEK ---
def enhance_photo(pil_img, sharpness_factor, contrast_factor, detail_boost, make_bw):
    img_np = np.array(pil_img.convert("RGB"))
    
    # Finom zajszűrés a régi papírszemcsék ellen
    denoised = cv2.bilateralFilter(img_np, d=5, sigmaColor=30, sigmaSpace=30)
    
    # CLAHE adaptív részletkiemelés
    if detail_boost > 0:
        lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=detail_boost, tileGridSize=(8, 8))
        l = clahe.apply(l)
        denoised = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    # Élesítés (Unsharp Mask)
    if sharpness_factor > 1.0:
        gaussian = cv2.GaussianBlur(denoised, (0, 0), 1.5)
        denoised = cv2.addWeighted(denoised, 1.0 + (sharpness_factor - 1.0) * 0.9, gaussian, -(sharpness_factor - 1.0) * 0.9, 0)
    
    res_pil = Image.fromarray(denoised)
    
    if contrast_factor != 1.0:
        res_pil = ImageEnhance.Contrast(res_pil).enhance(contrast_factor)
        
    if make_bw:
        res_pil = res_pil.convert("L").convert("RGB")
        
    return res_pil

def prepare_for_cewe(pil_img, paper_size, add_border):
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

    if add_border:
        # 3% vékony fehér keret, hogy a CEWE gép ne vágja le a széleket
        inner_w = int(target_w * 0.94)
        inner_h = int(target_h * 0.94)
        pil_img.thumbnail((inner_w, inner_h), Image.Resampling.LANCZOS)
    else:
        pil_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    offset = ((target_w - pil_img.width) // 2, (target_h - pil_img.height) // 2)
    canvas.paste(pil_img, offset)
    return canvas

# --- FELHASZNÁLÓI FELÜLET ---
st.title("🖼️ Régi Fotó Élesítő & CEWE Nyomtatás Előkészítő")
st.markdown("Tölts fel régi fekete-fehér vagy már kiszínezett fotókat! A program kiélesíti a részleteket, és **300 DPI-s, vágásbiztos CEWE fotópapír-méretre** alakítja őket.")

with st.sidebar:
    st.header("⚙️ Képjavítás")
    sharpness = st.slider("Élesítés (arcokhoz)", 1.0, 2.5, 1.4, 0.1)
    detail_boost = st.slider("Részletkiemelés (CLAHE)", 0.0, 3.0, 1.5, 0.5)
    contrast = st.slider("Kontraszt", 0.8, 1.4, 1.05, 0.05)
    make_bw = st.checkbox("Tiszta fekete-fehérre alakítás (sárgulás ellen)", value=False)
    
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
    add_border = st.checkbox("Vágásbiztos fehér szegély hozzáadása", value=True)

uploaded_files = st.file_uploader(
    "Húzd ide a képeket (egyszerre akár 20-30 db-ot is választhatsz)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True
)

if uploaded_files:
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        for idx, file in enumerate(uploaded_files):
            orig_img = Image.open(file).convert("RGB")
            processed = enhance_photo(orig_img, sharpness, contrast, detail_boost, make_bw)
            final_img = prepare_for_cewe(processed, cewe_format, add_border)
            
            st.subheader(f"📷 {file.name}")
            col1, col2 = st.columns(2)
            with col1:
                st.image(orig_img, caption="Eredeti fotó", width="stretch")
            with col2:
                st.image(final_img, caption="Kész (Élesített, CEWE-kész)", width="stretch")
            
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
            file_name="CEWE_kesz_fotok.zip",
            mime="application/zip",
            type="primary"
        )
