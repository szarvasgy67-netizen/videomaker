import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import zipfile
import os
import requests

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

# --- AI MODELL LETÖLTÉSE ÉS BETÖLTÉSE ---
def download_file(url, dest_path):
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, stream=True, timeout=60)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

@st.cache_resource
def load_colorizer_model():
    os.makedirs("models", exist_ok=True)
    prototxt_path = "models/colorization_deploy_v2.prototxt"
    model_path = "models/colorization_release_v2.caffemodel"
    pts_path = "models/pts_in_hull.npy"

    files_to_download = [
        (
            prototxt_path,
            [
                "https://githubusercontent.com",
                "https://githubusercontent.com"
            ]
        ),
        (
            pts_path,
            [
                "https://githubusercontent.com",
                "https://githubusercontent.com"
            ]
        ),
        (
            model_path,
            [
                "https://dropbox.com",
                "https://huggingface.co"
            ]
        )
    ]

    for path, url_list in files_to_download:
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            with st.spinner(f"AI modell letöltése ({os.path.basename(path)})... Ez csak az első indításkor történik meg."):
                success = False
                for url in url_list:
                    try:
                        download_file(url, path)
                        if os.path.exists(path) and os.path.getsize(path) > 1000:
                            success = True
                            break
                    except Exception:
                        continue
                if not success:
                    st.error(f"Nem sikerült letölteni a következő fájlt: {os.path.basename(path)}")
                    st.stop()

    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    pts = np.load(pts_path)
    
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
    
    return net

# --- KÉPFELDOLGOZÓ FÜGGVÉNYEK ---
def sharpen_and_denoise(pil_img, sharpness_factor, contrast_factor):
    img_np = np.array(pil_img)
    denoised = cv2.bilateralFilter(img_np, d=5, sigmaColor=35, sigmaSpace=35)
    
    gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
    unsharp = cv2.addWeighted(denoised, 1.0 + (sharpness_factor - 1.0) * 0.8, gaussian, -(sharpness_factor - 1.0) * 0.8, 0)
    
    res_pil = Image.fromarray(unsharp)
    if contrast_factor != 1.0:
        res_pil = ImageEnhance.Contrast(res_pil).enhance(contrast_factor)
    return res_pil

def colorize_image(pil_img, net, saturation_boost=1.15):
    img_rgb = np.array(pil_img.convert("RGB"))
    scaled = img_rgb.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_RGB2LAB)

    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab = cv2.resize(ab, (img_rgb.shape[1], img_rgb.shape[0]))

    L_orig = cv2.split(lab)[0]
    colorized = np.concatenate((L_orig[:, :, np.newaxis], ab), axis=2)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2RGB)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")

    res_pil = Image.fromarray(colorized)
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

# --- FŐ ALKALMAZÁS ---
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
    net = load_colorizer_model() if do_colorize else None
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        for idx, file in enumerate(uploaded_files):
            orig_img = Image.open(file).convert("RGB")
            
            processed = sharpen_and_denoise(orig_img, sharpness, contrast)
            
            if do_colorize:
                processed = colorize_image(processed, net, saturation)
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
