import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import zipfile
import os
import onnxruntime as ort
from huggingface_hub import hf_hub_download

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

# --- MODERN DDCOLOR ONNX MODELL BETÖLTÉSE (REGISZTRÁCIÓ NÉLKÜL, HELYBEN FUT) ---
@st.cache_resource
def load_ddcolor_onnx():
    repo_id = "/".join(["damo", "cv_ddcolor_image-colorization"])
    # Ha a hivatalos repóban nincs kész ONNX, egy nyilvános tükörrepóból tölti le
    mirrors = [
        ("/".join(["akhaliq", "DDColor-onnx"]), "ddcolor_paper_tiny.onnx"),
        ("/".join(["facefusion", "models-3.0.0"]), "ddcolor.onnx"),
        ("/".join(["facefusion", "models-3.0.0"]), "ddcolor_artistic.onnx"),
    ]
    model_path = None
    for r_id, fname in mirrors:
        try:
            model_path = hf_hub_download(repo_id=r_id, filename=fname)
            if model_path and os.path.exists(model_path):
                break
        except Exception:
            continue

    if not model_path:
        raise RuntimeError("Nem sikerült letölteni az ONNX modellt.")

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=["CPUExecutionProvider"])
    return session
# --- KÉPFELDOLGOZÓ FÜGGVÉNYEK ---
def sharpen_and_denoise(pil_img, sharpness_factor, contrast_factor):
    img_np = np.array(pil_img)
    denoised = cv2.bilateralFilter(img_np, d=5, sigmaColor=35, sigmaSpace=35)
    
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced_np = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    gaussian = cv2.GaussianBlur(enhanced_np, (0, 0), 1.5)
    unsharp = cv2.addWeighted(enhanced_np, 1.0 + (sharpness_factor - 1.0) * 0.9, gaussian, -(sharpness_factor - 1.0) * 0.9, 0)
    
    res_pil = Image.fromarray(unsharp)
    if contrast_factor != 1.0:
        res_pil = ImageEnhance.Contrast(res_pil).enhance(contrast_factor)
    return res_pil

def colorize_with_ddcolor(pil_img, session, saturation_boost=1.05):
    # Memóriavédelem (max. 1600 px)
    pil_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = img_bgr.shape[:2]

    # Eredeti L (fényesség) csatorna kinyerése
    img_float = (img_bgr / 255.0).astype(np.float32)
    orig_l = cv2.cvtColor(img_float, cv2.COLOR_BGR2LAB)[:, :, :1]

    # Bemenet előkészítése a modell elvárt méretére (általában 512x512 vagy 256x256)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    in_h = input_meta.shape[2] if isinstance(input_meta.shape[2], int) else 512
    in_w = input_meta.shape[3] if isinstance(input_meta.shape[3], int) else 512

    img_resized = cv2.resize(img_float, (in_w, in_h))
    img_l_rs = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)[:, :, :1]
    img_gray_lab = np.concatenate((img_l_rs, np.zeros_like(img_l_rs), np.zeros_like(img_l_rs)), axis=-1)
    img_gray_rgb = cv2.cvtColor(img_gray_lab, cv2.COLOR_LAB2RGB)

    tensor_in = img_gray_rgb.transpose((2, 0, 1))[None, :, :, :].astype(np.float32)
    out_ab = session.run(None, {input_name: tensor_in})[0][0].transpose((1, 2, 0))
    out_ab_resized = cv2.resize(out_ab, (orig_w, orig_h))

    out_lab = np.concatenate((orig_l, out_ab_resized), axis=-1)
    out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
    out_rgb = np.clip(out_bgr * 255.0, 0, 255).astype(np.uint8)
    out_rgb = cv2.cvtColor(out_rgb, cv2.COLOR_BGR2RGB)

    res_pil = Image.fromarray(out_rgb)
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

# --- FŐ FELHASZNÁLÓI FELÜLET ---
st.title("🖼️ Régi Fotó Színező (DDColor), Élesítő & CEWE Előkészítő")
st.markdown("Modern, helyben futó **DDColor AI színező**, részletkiemelő élesítés és **300 DPI-s, vágásbiztos CEWE fotópapír-formázó** – regisztráció és várólista nélkül.")

with st.sidebar:
    st.header("⚙️ Képjavítás & Nyomtatás")
    do_colorize = st.checkbox("DDColor AI Színezés bekapcsolása", value=True)
    saturation = st.slider("Színek élénksége", 0.8, 1.5, 1.05, 0.05)
    sharpness = st.slider("Részletek élesítése", 1.0, 2.5, 1.4, 0.1)
    contrast = st.slider("Kontraszt javítása", 0.8, 1.4, 1.05, 0.05)
    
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
    session = load_ddcolor_onnx() if do_colorize else None
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        for idx, file in enumerate(uploaded_files):
            orig_img = Image.open(file).convert("RGB")
            
            if do_colorize:
                with st.spinner(f"🎨 DDColor színezés folyamatban ({file.name})..."):
                    colored = colorize_with_ddcolor(orig_img.copy(), session, saturation)
            else:
                colored = orig_img.copy()

            processed = sharpen_and_denoise(colored, sharpness, contrast)
            final_img = prepare_for_cewe(processed, cewe_format)
            
            st.subheader(f"📷 {file.name}")
            col1, col2 = st.columns(2)
            with col1:
                st.image(orig_img, caption="Eredeti fotó", width="stretch")
            with col2:
                st.image(final_img, caption="Kész (DDColor színezett, élesített, CEWE-kész)", width="stretch")
            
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
            file_name="CEWE_kesz_DDColor_csomag.zip",
            mime="application/zip",
            type="primary"
        )
