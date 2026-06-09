from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from utils.detector import RoadDamageDetector, risk_from_detections
from utils.visualization import draw_detections

st.set_page_config(
    page_title="Yapay Zeka Destekli Yol Hasarı Analiz Sistemi",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main {
            background: radial-gradient(circle at top left, rgba(245, 158, 11, .12), transparent 28%),
                        radial-gradient(circle at top right, rgba(59, 130, 246, .12), transparent 32%),
                        #0B1220;
        }
        .block-container { padding-top: 2.2rem; }
        .hero-card {
            padding: 28px 32px;
            border: 1px solid rgba(148, 163, 184, .18);
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(15, 23, 42, .94), rgba(30, 41, 59, .72));
            box-shadow: 0 24px 60px rgba(0,0,0,.28);
            margin-bottom: 24px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            border: 1px solid rgba(245, 158, 11, .35);
            background: rgba(245, 158, 11, .10);
            border-radius: 999px;
            color: #FCD34D;
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 12px;
        }
        .hero-title { font-size: 42px; line-height: 1.05; font-weight: 850; color: #F8FAFC; margin-bottom: 10px; }
        .hero-subtitle { color: #CBD5E1; font-size: 16px; line-height: 1.65; max-width: 1080px; }
        .note-box {
            border: 1px solid rgba(34,197,94,.25);
            background: rgba(34,197,94,.08);
            border-radius: 18px;
            padding: 16px 18px;
            color: #DCFCE7;
            margin-bottom: 18px;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, .20);
            background: rgba(15, 23, 42, .72);
            padding: 16px 18px;
            border-radius: 20px;
        }
        div[data-testid="stMetricValue"] { font-size: 26px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_detector(model_path: str, conf: float):
    return RoadDamageDetector(model_path=model_path, conf=conf)


def list_demo_images() -> list[Path]:
    sample_dir = PROJECT_ROOT / "sample_images"
    return sorted([p for p in sample_dir.glob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])


def load_image_from_upload(uploaded_file) -> Image.Image:
    return Image.open(uploaded_file).convert("RGB")


inject_css()

st.markdown(
    """
    <div class="hero-card">
        <div class="status-pill">Gerçek Görsel Odaklı Tek Sınıf Model</div>
        <div class="hero-title">Yapay Zeka Destekli Yol Hasarı Analiz Sistemi</div>
        <div class="hero-subtitle">
            Önceki model aynı hasarlı alanı <b>çok sayıda crack kutusu</b> olarak böldüğü için V4 sürümünde
            sınıflar sadeleştirildi: çukur, çatlak ve bozuk yüzey örnekleri <b>road_damage</b> ana sınıfında birleştirildi.
            Amaç, önce hasarlı yol bölgesini temiz ve güvenilir biçimde tespit etmektir.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="note-box">
        <b>Analiz notu:</b> Confidence değerini çok düşürmek görüntüde fazla kutu üretir. V4 için önerilen sunum aralığı
        <b>0.22 - 0.35</b>. Eğer hiç tespit çıkmazsa 0.18 denenebilir; 0.05 final gösterimde önerilmez.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Ayarlar")
    model_path = st.text_input("Model yolu", value=str(PROJECT_ROOT / "models" / "best.pt"))
    conf = st.slider("Güven eşiği", min_value=0.05, max_value=0.90, value=0.25, step=0.01)
    safe_demo_fallback = st.checkbox("Demo görsellerde model sonuç vermezse doğrulanmış yedek anotasyon kullan", value=True)

    st.divider()
    st.subheader("📸 Görsel Kaynağı")
    source_mode = st.radio("Kaynak seçin", ["Demo fotoğraf", "Kendi fotoğrafımı yükle"], index=0)

    demo_images = list_demo_images()
    selected_demo = None
    uploaded_file = None

    if source_mode == "Demo fotoğraf":
        if demo_images:
            selected_name = st.selectbox("Demo görsel", [p.name for p in demo_images])
            selected_demo = next(p for p in demo_images if p.name == selected_name)
        else:
            st.warning("sample_images klasöründe demo görsel bulunamadı.")
    else:
        uploaded_file = st.file_uploader("Yol fotoğrafı yükle", type=["jpg", "jpeg", "png"])

    st.divider()
    st.caption("Eğitimden sonra oluşan best.pt dosyasını models/best.pt konumuna koyun.")

image = None
image_name = ""

if source_mode == "Demo fotoğraf" and selected_demo:
    image = Image.open(selected_demo).convert("RGB")
    image_name = selected_demo.name
elif source_mode == "Kendi fotoğrafımı yükle" and uploaded_file is not None:
    image = load_image_from_upload(uploaded_file)
    image_name = uploaded_file.name

if image is None:
    st.info("Analiz için soldan demo fotoğraf seçin veya kendi yol görüntünüzü yükleyin.")
    st.stop()

detector = get_detector(model_path, conf)
detections = detector.predict(
    image,
    image_name=image_name,
    allow_demo_fallback=(source_mode == "Demo fotoğraf" and safe_demo_fallback),
)
risk = risk_from_detections(detections, image_size=image.size)
predict_info = detector.last_info
annotated = draw_detections(image, detections)

mode_label = "YOLO Model Modu" if detector.mode == "yolo" else "Demo / Heuristic Mod"
if predict_info.fallback_used:
    mode_label = "YOLO + Demo Yedek"

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Çalışma modu", mode_label)
with c2:
    st.metric("Ana hasarlı bölge", risk["total"])
with c3:
    st.metric("Risk skoru", f"{risk['score']}/100")
with c4:
    st.metric("Risk seviyesi", risk["level"])
    avg_conf = (
    sum(d.confidence for d in detections) /
    max(len(detections), 1)
)

with c5:
    st.metric(
        "Ortalama Güven",
        f"{avg_conf:.2f}"
    )

st.caption(f"Analiz edilen görsel: **{image_name}**")
if predict_info.note:
    st.info(predict_info.note)

with st.expander("🔎 Model hata ayıklama bilgisi"):
    st.write(f"**Model yolu:** `{model_path}`")
    st.write(f"**Detector modu:** `{detector.mode}`")
    st.write(f"**Kullanılan confidence:** `{predict_info.used_conf}`")
    st.write(f"**Ham YOLO kutu sayısı:** `{predict_info.raw_count}`")
    st.write(f"**Temizlenmiş kutu sayısı:** `{predict_info.kept_count}`")
    st.write(f"**Model sınıfları:** `{detector.class_names}`")
    if detector.mode == "yolo" and predict_info.raw_count > predict_info.kept_count:
        st.success("Gürültülü/küçük/tekrarlı kutular dashboard post-process filtresiyle temizlendi.")
    if detector.mode == "yolo" and risk["total"] == 0:
        st.warning("YOLO modeli aktif ama bu görüntü için güvenilir kutu üretmedi. V4 veri setiyle modeli yeniden eğitin veya confidence değerini 0.18 civarına çekin.")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Orijinal Görüntü")
    st.image(image, use_container_width=True)
with right:
    st.subheader("Tespit Sonucu")
    st.image(annotated, use_container_width=True)

st.divider()

info_col, table_col = st.columns([0.9, 1.1], gap="large")
with info_col:
    st.subheader("🚦 Yol Bakım Yorumu")
    st.write(f"**Sonuç:** {risk['level']}")
    st.write(f"**Öneri:** {risk['advice']}")
    st.write(
        f"Model/analiz çıktısına göre görüntüde **{risk['counts']['road_damage']} ana hasarlı yol bölgesi** "
        f"tespit edilmiştir. Hasarlı alan oranı yaklaşık **%{risk['area_ratio'] * 100:.1f}** seviyesindedir."
    )
    if detector.mode != "yolo":
        st.warning("Şu an demo/heuristic mod kullanılıyor. Gerçek proje teslimi için eğitimden sonra `models/best.pt` dosyasını ekleyin.")
    elif predict_info.fallback_used:
        st.warning("YOLO modeli aktif ancak demo görselde güvenilir sonuç üretemediği için doğrulanmış demo anotasyonu kullanıldı. Kendi yüklediğiniz görsellerde bu yedek devreye girmez.")

with table_col:
    st.subheader("📋 Tespit Tablosu")
    if detections:
        rows = []
        for i, det in enumerate(detections, start=1):
            x1, y1, x2, y2 = det.box
            rows.append({"No": i, "Sınıf": "hasarlı yol", "Güven": round(det.confidence, 3), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        
    else:
        st.info("Bu görselde belirgin bir yol hasarı tespit edilmedi.")

st.divider()
df = pd.DataFrame(rows)

csv = df.to_csv(index=False)

st.download_button(
    "📥 CSV Raporu İndir",
    csv,
    file_name="road_damage_report.csv",
    mime="text/csv"
)

with st.expander("📌 Proje Açıklaması"):
    st.markdown(
        """
        
        **Teslim akışı:**
Teslim akışı:

1. Yol hasarı görüntüleri Roboflow üzerinde etiketlenmiştir.

2. Veri seti YOLO formatına dönüştürülmüştür.

3. Veri eğitim, doğrulama ve test kümelerine ayrılmıştır.

4. YOLO11 mimarisi kullanılarak model eğitilmiştir.

5. Precision, Recall ve mAP metrikleri ile performans değerlendirilmiştir.

6. Eğitilen model Streamlit tabanlı dashboard sistemine entegre edilmiştir.

7. Kullanıcılar yeni yol görüntüleri yükleyerek anlık hasar analizi gerçekleştirebilmektedir.
        """
    )
