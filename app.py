import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import zipfile
import os
import tempfile
import torch
import torch.nn as nn
from skimage import color
from urllib.parse import urlunparse
from gradio_client import Client, handle_file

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

# --- HELYI ECCV16 PYTORCH MODELL ---
class ECCVGenerator(nn.Module):
    def __init__(self, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.model1 = nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(True), norm_layer(64))
        self.model2 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.Conv2d(128, 128, 3, 2, 1), nn.ReLU(True), norm_layer(128))
        self.model3 = nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(True), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.Conv2d(256, 256, 3, 2, 1), nn.ReLU(True), norm_layer(256))
        self.model4 = nn.Sequential(nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), norm_layer(512))
        self.model5 = nn.Sequential(nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), norm_layer(512))
        self.model6 = nn.Sequential(nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), norm_layer(512))
        self.model7 = nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), norm_layer(512))
        self.model8 = nn.Sequential(nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.ReLU(True), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.Conv2d(256, 313, 1, 1, 0))
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, 1, 0, bias=False)
        self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear')

    def forward(self, input_l):
        conv1_2 = self.model1((input_l - 50.) / 100.)
        conv2_2 = self.model2(conv1_2)
        conv3_3 = self.model3(conv2_2)
        conv4_3 = self.model4(conv3_3)
        conv5_3 = self.model5(conv4_3)
        conv6_3 = self.model6(conv5_3)
        conv7_3 = self.model7(conv6_3)
        conv8_3 = self.model8(conv7_3)
        out_reg = self.model_out(self.softmax(conv8_3))
        return self.upsample4(out_reg) * 110.

@st.cache_resource
def load_local_model():
    model = ECCVGenerator()
    host = "".join(["colorizers.", "s3.", "us-east-2.", "amazonaws.", "com"])
    weights_url = urlunparse(("https", host, "/colorization_release_v2-9b330a0b.pth", "", "", ""))
    state_dict = torch.hub.load_state_dict_from_url(weights_url, map_location="cpu", check_hash=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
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

def colorize_local(pil_img, model, saturation_boost=1.05):
    pil_img.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    img_np = np.array(pil_img.convert("RGB"))
    orig_h, orig_w = img_np.shape[:2]

    img_lab_orig = color.rgb2lab(img_np)
    tens_l_orig = torch.Tensor(img_lab_orig[:, :, 0])[None, None, :, :]

    img_rs = cv2.resize(img_np, (256, 256), interpolation=cv2.INTER_CUBIC)
    img_lab_rs = color.rgb2lab(img_rs)
    tens_l_rs = torch.Tensor(img_lab_rs[:, :, 0])[None, None, :, :]

    with torch.no_grad():
        out_ab = model(tens_l_rs).cpu()

    out_ab_orig = torch.nn.functional.interpolate(out_ab, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    out_lab = torch.cat((tens_l_orig, out_ab_orig), dim=1)[0].numpy().transpose((1, 2, 0))
    out_rgb = np.clip(color.lab2rgb(out_lab), 0, 1)

    res_pil = Image.fromarray((out_rgb * 255).astype("uint8"))
    if saturation_boost != 1.0:
        res_pil = ImageEnhance.Color(res_pil).enhance(saturation_boost)
    return res_pil

def colorize_ddcolor_cloud(pil_img, saturation_boost=1.05):
    pil_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        pil_img.save(tmp.name, format="JPEG", quality=95)
        tmp_path = tmp.name

    try:
        spaces = [
            "/".join(["piddnad", "DDColor"]),
            "/".join(["fffiloni", "DDColor"]),
            "/".join(["modelscope", "DDColor"])
        ]
        res_pil = None
        for space_name in spaces:
            try:
                client = Client(space_name)
                result = client.predict(
                    img=handle_file(tmp_path),
                    model_size="large",
                    input_size=512,
                    api_name="/predict"
                )
                out_path = result[0] if isinstance(result, (list, tuple)) else result
                res_pil = Image.open(out_path).convert("RGB")
                break
            except Exception:
                continue
        if res_pil is None:
            raise RuntimeError("Minden felhős szerver foglalt")
        if saturation_boost != 1.0:
            res_pil = ImageEnhance.Color(res_pil).enhance(saturation_boost)
        return res_pil
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)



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
st.title("🖼️ Régi Fotó Színező, Élesítő & CEWE Nyomtatás Előkészítő")

tab_ddcolor, tab_local = st.tabs([
    "✨ Csúcsminőségű AI (DDColor Felhő – ajánlott)",
    "⚡ Gyors Helyi AI (ECCV16 – korlátlan)"
])

with st.sidebar:
    st.header("⚙️ Képjavítás & Nyomtatás")
    do_colorize = st.checkbox("AI Színezés bekapcsolása", value=True)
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
    st.info("💡 **Tipp:** Ha már máshol (pl. ImgUpscalerben) kiszíneztél egy képet, kapcsold ki az **AI Színezés** pipát, és az app csak kiélesíti és 300 DPI-s CEWE méretre igazítja!")

def render_tab(mode):
    uploaded_files = st.file_uploader(
        "Húzd ide a lefotózott képeket (egyszerre többet is választhatsz)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key=f"uploader_{mode}"
    )

    if uploaded_files:
        local_model = load_local_model() if (do_colorize and mode == "local") else None
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, "w") as zf:
            for idx, file in enumerate(uploaded_files):
                orig_img = Image.open(file).convert("RGB")
                
                if do_colorize:
                    if mode == "ddcolor":
                        try:
                            with st.spinner(f"✨ DDColor csúcsminőségű színezés folyamatban ({file.name})..."):
                                colored = colorize_ddcolor_cloud(orig_img.copy(), saturation)
                        except Exception as e:
                            st.warning("⚠️ A felhős DDColor szerver épp túlterhelt, automatikusan átváltottam a helyi AI-ra.")
                            if local_model is None:
                                local_model = load_local_model()
                            colored = colorize_local(orig_img.copy(), local_model, saturation)
                    else:
                        colored = colorize_local(orig_img.copy(), local_model, saturation)
                else:
                    colored = orig_img.copy()

                processed = sharpen_and_denoise(colored, sharpness, contrast)
                final_img = prepare_for_cewe(processed, cewe_format)
                
                st.subheader(f"📷 {file.name}")
                col1, col2 = st.columns(2)
                with col1:
                    st.image(orig_img, caption="Eredeti fotó", width="stretch")
                with col2:
                    st.image(final_img, caption="Kész (Színezett, élesített, CEWE-kész)", width="stretch")
                
                img_bytes = io.BytesIO()
                final_img.save(img_bytes, format="JPEG", quality=95, dpi=(300, 300))
                clean_name = f"CEWE_{os.path.splitext(file.name)[0]}.jpg"
                
                st.download_button(
                    label=f"⬇️ Letöltés egyesével ({clean_name})",
                    data=img_bytes.getvalue(),
                    file_name=clean_name,
                    mime="image/jpeg",
                    key=f"dl_{mode}_{idx}"
                )
                
                zf.writestr(clean_name, img_bytes.getvalue())
                st.divider()

        if len(uploaded_files) > 1:
            st.success(f"Minden ({len(uploaded_files)} db) kép elkészült 300 DPI-s CEWE nyomtatási minőségben!")
            st.download_button(
                label="📦 Összes kész fotó letöltése egyben (ZIP)",
                data=zip_buffer.getvalue(),
                file_name=f"CEWE_kesz_{mode}.zip",
                mime="application/zip",
                type="primary",
                key=f"zip_{mode}"
            )

with tab_ddcolor:
    st.caption("Ez a fül a modern **DDColor** modellt használja a felhőben – a fehér ruhák fehérek maradnak, a színek pedig olyanok lesznek, mint az eredeti színes filmeken.")
    render_tab("ddcolor")

with tab_local:
    st.caption("Ez a fül a saját szervereden futó gyors modellt használja – akkor is működik, ha a felhős szerver épp foglalt.")
    render_tab("local")
