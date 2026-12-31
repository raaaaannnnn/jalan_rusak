import base64
import glob
import io
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime

import imageio_ffmpeg
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

load_dotenv()

EXAMPLE_DIR = "examples"
MODEL_NAME = "gemini-3.5-flash-lite"
VALID_EXT = (".png", ".jpg", ".jpeg")

CCTV_LIST = {
    "Jl. Gerbang Pemuda C04 - CCTV 02 (Satpol PP)": (
        "https://dki-jkt.balitower.co.id:7028/"
        "502506_JKP_SATPOL-PP_JL.-GERBANG-PEMUDA-C04_CCTV-02/index.fmp4.m3u8"
    ),
    "Jl. Gerbang Pemuda C02 - CCTV 01 (Polda)": (
        "https://dki-jkt.balitower.co.id:7028/"
        "502155_JKP_POLDA_JL.-GERBANG-PEMUDA-C02_CCTV-01/tracks-v1/index.fmp4.m3u8"
    ),
    "JPO Jl. Gatot Subroto 7 - CCTV 01 (Polda)": (
        "https://dki-jkt.balitower.co.id:7028/"
        "502045_JKP_POLDA_JPO-JL.-GATOT-SUBROTO-7_CCTV-01/tracks-v1/index.fmp4.m3u8"
    ),
    "Bandar Lampung - CCTV 119": (
        "https://seribuwajah.bandarlampungkota.go.id/cctv_119/main_stream.m3u8"
    ),
    "Bandar Lampung - CCTV 47": (
        "https://atcsindonesia.com/api/proxy/cctv/lampung/cctv_47/index.m3u8"
    ),
}
DEFAULT_CAMERA_NAME = next(iter(CCTV_LIST))
DEFAULT_STREAM_URL = CCTV_LIST[DEFAULT_CAMERA_NAME]

LABEL_MAP = {
    "normal": "normal",
    "rusak": "rusak",
    "lubang": "berlubang",
    "berlubang": "berlubang",
}

BOX_COLORS = {
    "rusak": (245, 158, 11),      # Oranye
    "berlubang": (220, 38, 38),   # Merah
}

INSTRUKSI_AWAL = """
Kamu adalah inspektor jalan raya berbasis CCTV dengan kemampuan deteksi objek.
Gunakan semua gambar referensi berikut sebagai PATOKAN STANDAR klasifikasi:
""".strip()

INSTRUKSI_AKHIR = """
Bandingkan permukaan jalan pada GAMBAR UJI dengan seluruh gambar referensi di atas.
Abaikan cat/marka jalan berwarna (kuning, putih, hijau, merah, zebra cross), kendaraan, orang, pohon, dan sambungan beton lurus rapi.

- "berlubang": ada lubang, cekungan gelap, atau genangan air di jalan — meski kecil atau jauh di belakang.
- "rusak": ada aspal terkelupas, retak nyata, atau tambalan kasar — meski hanya di tepi lajur atau sebagian kecil jalan.
- "normal": seluruh permukaan jalan mulus dan rata tanpa kerusakan tersebut.

Selain status keseluruhan, kembalikan juga daftar kotak deteksi (bounding box) untuk SETIAP titik kerusakan/lubang yang terlihat pada GAMBAR UJI menggunakan koordinat ternormalisasi [ymin, xmin, ymax, xmax] dalam rentang 0 sampai 1000.
Jika status "normal" (tidak ada kerusakan), isi "detections" dengan array kosong [].

Balas HANYA dalam JSON valid:
{
  "status": "normal|rusak|berlubang",
  "severity": "rendah|sedang|tinggi",
  "confidence": 0.0,
  "description": "penjelasan singkat kondisi/lokasi kerusakan",
  "detections": [
    {
      "label": "rusak|berlubang",
      "box_2d": [ymin, xmin, ymax, xmax],
      "confidence": 0.0
    }
  ]
}
""".strip()


def get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def sort_key_example(filepath):
    name = os.path.splitext(os.path.basename(filepath))[0]
    m = re.search(r"_(\d+)$", name)
    return int(m.group(1)) if m else 1


def pil_to_jpeg_part(img, max_size=512, quality=75):
    copy = img.copy()
    copy.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=quality)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


@st.cache_resource
def load_examples_raw(example_dir):
    def _load(prefix):
        pattern = os.path.join(example_dir, f"{prefix}*")
        files = sorted(
            (
                f for f in glob.glob(pattern)
                if os.path.splitext(f)[1].lower() in VALID_EXT
            ),
            key=sort_key_example,
        )
        items = []
        for f in files:
            img = Image.open(f).convert("RGB")
            items.append((os.path.basename(f), pil_to_jpeg_part(img, max_size=512, quality=75)))
        return items

    return {
        "normal": _load("contoh_normal"),
        "rusak": _load("contoh_rusak"),
        "berlubang": _load("contoh_berlubang"),
    }


@st.cache_resource
def get_genai_client(api_key):
    return genai.Client(api_key=api_key)


def draw_bounding_boxes(img, detections):
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    font = ImageFont.load_default()

    for det in detections or []:
        box = det.get("box_2d")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        raw_label = str(det.get("label", "")).strip().lower()
        label = LABEL_MAP.get(raw_label, raw_label)
        if label not in BOX_COLORS:
            continue

        ymin, xmin, ymax, xmax = box
        y1 = max(0, min(h - 1, int(ymin / 1000 * h)))
        x1 = max(0, min(w - 1, int(xmin / 1000 * w)))
        y2 = max(0, min(h - 1, int(ymax / 1000 * h)))
        x2 = max(0, min(w - 1, int(xmax / 1000 * w)))
        if x2 <= x1 or y2 <= y1:
            continue

        color = BOX_COLORS[label]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        conf = float(det.get("confidence", 0.0))
        tag = f"{label.upper()} {conf * 100:.0f}%" if conf > 0 else label.upper()
        bbox = draw.textbbox((x1, y1), tag, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        ty = y1 - th - 6 if y1 - th - 6 >= 0 else y1

        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color)
        draw.text((x1 + 4, ty + 3), tag, fill=(255, 255, 255), font=font)

    return annotated


def classify_frame(client, examples, img):
    contents = [INSTRUKSI_AWAL]
    for label in ("normal", "rusak", "berlubang"):
        for idx, (_, ex_part) in enumerate(examples[label], 1):
            contents += [f'Contoh kelas "{label}" #{idx}:', ex_part]
    test_part = pil_to_jpeg_part(img, max_size=640, quality=80)
    contents += ["GAMBAR UJI:", test_part, INSTRUKSI_AKHIR]

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    data = json.loads(response.text)
    raw_pred = str(data.get("status", "")).strip().lower()
    data["status"] = LABEL_MAP.get(raw_pred, raw_pred)
    if not isinstance(data.get("detections"), list):
        data["detections"] = []
    return data


class StreamEngine:
    def __init__(self, stream_url):
        self.stream_url = stream_url
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.stream_status = "Menghubungkan ke CCTV..."
        self.running = True
        self.proc = None

        self.reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.reader_thread.start()

    def _build_ffmpeg_cmd(self, extra_flags):
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        header_args = []
        if "seribuwajah.bandarlampungkota.go.id" in self.stream_url:
            header_args = [
                "-headers",
                "Referer: https://seribuwajah.bandarlampungkota.go.id/\r\n"
                "Origin: https://seribuwajah.bandarlampungkota.go.id\r\n",
            ]
        elif "atcsindonesia.com" in self.stream_url:
            header_args = [
                "-headers",
                "Referer: https://atcsindonesia.com/\r\n"
                "Origin: https://atcsindonesia.com\r\n",
            ]

        return [
            ffmpeg_exe,
            "-loglevel", "error",
            "-re",
            "-user_agent", "Mozilla/5.0",
            *header_args,
            "-rw_timeout", "15000000",
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_delay_max", "2",
            "-fflags", "+nobuffer",
            "-flags", "low_delay",
            *extra_flags,
            "-i", self.stream_url,
            "-vf", "fps=20,scale=640:-2",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-q:v", "8",
            "pipe:1",
        ]

    def _read_loop(self):
        flag_variants = [
            ["-allowed_extensions", "ALL", "-extension_picky", "0"],
            ["-allowed_extensions", "ALL"],
        ]
        variant_idx = 0

        while self.running:
            cmd = self._build_ffmpeg_cmd(flag_variants[variant_idx])
            try:
                self.proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=10**6,
                )
                with self.lock:
                    self.stream_status = "Live"

                buf = bytearray()
                while self.running and self.proc.poll() is None:
                    chunk = self.proc.stdout.read(16384)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start == -1:
                            buf.clear()
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end == -1:
                            if start > 0:
                                del buf[:start]
                            break
                        jpg_bytes = bytes(buf[start : end + 2])
                        del buf[: end + 2]
                        with self.lock:
                            self.latest_jpeg = jpg_bytes
                            self.stream_status = "Live"
            except Exception as e:
                with self.lock:
                    self.stream_status = f"Error stream: {e}"
            finally:
                if self.proc:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                    self.proc = None

            if not self.running:
                break
            variant_idx = (variant_idx + 1) % len(flag_variants)
            with self.lock:
                self.stream_status = "Menyambung ulang ke CCTV..."
            time.sleep(2)

    def get_latest(self):
        with self.lock:
            return self.latest_jpeg, self.stream_status


@st.cache_resource
def get_engine(stream_url):
    return StreamEngine(stream_url)


# === INISIALISASI STATE PER PENGUNJUNG ===
if "active_detections" not in st.session_state:
    st.session_state["active_detections"] = []
if "box_expires_at" not in st.session_state:
    st.session_state["box_expires_at"] = 0.0
if "box_camera_url" not in st.session_state:
    st.session_state["box_camera_url"] = ""
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_annotated_jpeg" not in st.session_state:
    st.session_state["last_annotated_jpeg"] = None
if "last_annotated_filename" not in st.session_state:
    st.session_state["last_annotated_filename"] = "deteksi_jalan.jpg"
if "history" not in st.session_state:
    st.session_state["history"] = []
if "gov_reports" not in st.session_state:
    st.session_state["gov_reports"] = []


# === UI STREAMLIT ===
st.set_page_config(page_title="Live CCTV Jalan Rusak", page_icon="🛣️", layout="wide")
st.title("🛣️ Live Monitoring Jalan Raya CCTV (MVP)")

api_key = get_api_key()
if not api_key:
    st.error("GEMINI_API_KEY tidak ditemukan. Tambahkan di `.env` (lokal) atau Streamlit Secrets (cloud).")
    st.stop()

examples = load_examples_raw(EXAMPLE_DIR)
if not all(examples.values()):
    st.error("Folder `examples/` harus berisi minimal 1 gambar untuk masing-masing kelas.")
    st.stop()

client = get_genai_client(api_key)

with st.sidebar:
    st.header("Pilih & Atur CCTV")
    selected_cam = st.selectbox(
        "Pilih Kamera CCTV",
        options=[*CCTV_LIST.keys(), "URL Kustom"],
        index=0,
    )

    if selected_cam == "URL Kustom":
        stream_url = st.text_input("URL Stream CCTV (.m3u8)", value=DEFAULT_STREAM_URL)
        camera_label = "Kamera Kustom"
    else:
        stream_url = CCTV_LIST[selected_cam]
        camera_label = selected_cam

    box_duration = st.slider("Durasi Tampil Kotak (detik)", 2, 30, 5, step=1)

    st.divider()
    st.subheader("Laporkan ke Pemerintah (Dummy)")
    last_res = st.session_state["last_result"]
    default_status = str(last_res.get("status", "belum dideteksi")).upper() if last_res else "BELUM DIDETEKSI"
    default_note = last_res.get("description", "") if last_res else ""

    with st.form("form_lapor_pemerintah", clear_on_submit=True):
        st.caption(f"Kamera: **{camera_label}**")
        st.caption(f"Status terakhir: **{default_status}**")
        keterangan_lapor = st.text_area(
            "Tulis Keterangan Laporan",
            value=default_note,
            placeholder="Contoh: Lubang cukup dalam di lajur kiri dekat persimpangan...",
            height=90,
        )
        submitted = st.form_submit_button("🚨 Kirim Laporan", use_container_width=True)
        if submitted:
            waktu_lapor = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["gov_reports"].insert(0, {
                "waktu_lapor": waktu_lapor,
                "kamera": camera_label,
                "status": default_status,
                "keterangan": keterangan_lapor.strip() or "(tanpa keterangan)",
            })
            st.session_state["gov_reports"] = st.session_state["gov_reports"][:50]
            st.success(f"Laporan dummy terkirim pada {waktu_lapor}.")

    if st.session_state["gov_reports"]:
        with st.expander(f"Lihat Laporan Terkirim ({len(st.session_state['gov_reports'])})"):
            for r in st.session_state["gov_reports"][:5]:
                st.write(f"**{r['waktu_lapor']}** — {r['kamera']} (`{r['status']}`)")
                st.caption(r["keterangan"])

    st.divider()
    if st.button("Hapus Riwayat"):
        st.session_state["history"] = []
        st.session_state["last_result"] = None
        st.session_state["last_annotated_jpeg"] = None
        st.session_state["gov_reports"] = []
        st.rerun()

active_url = stream_url.strip() or DEFAULT_STREAM_URL
engine = get_engine(active_url)

# Bersihkan kotak lama jika user ini pindah kamera
if st.session_state["box_camera_url"] != active_url:
    st.session_state["active_detections"] = []
    st.session_state["box_expires_at"] = 0.0
    st.session_state["box_camera_url"] = active_url

col_vid, col_info = st.columns([1.6, 1])


@st.fragment(run_every=0.12)
def render_live_video():
    raw_jpg, s_status = engine.get_latest()
    if raw_jpg is not None:
        dets = st.session_state["active_detections"]
        expires = st.session_state["box_expires_at"]
        if dets and time.time() < expires:
            img = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
            annotated = draw_bounding_boxes(img, dets)
            buf = io.BytesIO()
            annotated.save(buf, format="JPEG", quality=75)
            display_bytes = buf.getvalue()
        else:
            display_bytes = raw_jpg

        b64 = base64.b64encode(display_bytes).decode("utf-8")
        st.markdown(
            f"""
            <div style="background:#111;border-radius:12px;overflow:hidden;border:1px solid #333;">
                <img src="data:image/jpeg;base64,{b64}" style="width:100%;height:auto;display:block;" />
            </div>
            <div style="font-size:0.85rem;color:#9ca3af;margin-top:6px;text-align:center;">
                {camera_label} • {s_status}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(f"⏳ {s_status}")


with col_vid:
    render_live_video()

with col_info:
    st.subheader("Kontrol Deteksi")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("🔍 Deteksi Sekarang", type="primary", use_container_width=True):
            raw_jpg, _ = engine.get_latest()
            if raw_jpg is None:
                st.error("Frame CCTV belum siap, tunggu sebentar lalu coba lagi.")
            else:
                with st.spinner("Menganalisis frame CCTV..."):
                    try:
                        img = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
                        res = classify_frame(client, examples, img)
                        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
                        dets = res.get("detections", [])

                        annotated_img = draw_bounding_boxes(img, dets) if dets else img
                        buf_save = io.BytesIO()
                        annotated_img.save(buf_save, format="JPEG", quality=90)

                        st.session_state["active_detections"] = dets
                        st.session_state["box_expires_at"] = time.time() + box_duration
                        st.session_state["box_camera_url"] = active_url
                        st.session_state["last_annotated_jpeg"] = buf_save.getvalue()
                        st.session_state["last_annotated_filename"] = f"deteksi_{ts_file}.jpg"
                        st.session_state["last_result"] = {
                            "waktu": ts,
                            "kamera": camera_label,
                            **res,
                        }
                        st.session_state["history"].insert(0, {
                            "waktu": ts,
                            "kamera": camera_label,
                            "status": res.get("status", "-"),
                            "jumlah_kotak": len(dets),
                            "severity": res.get("severity", "-"),
                            "confidence": float(res.get("confidence", 0.0)),
                            "description": res.get("description", ""),
                        })
                        st.session_state["history"] = st.session_state["history"][:50]
                        st.success(f"Selesai ({ts}) — kotak tampil {box_duration} detik.")
                    except Exception as e:
                        st.session_state["last_result"] = {
                            "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "kamera": camera_label,
                            "status": "error",
                            "severity": "-",
                            "confidence": 0.0,
                            "description": f"Error AI: {e}",
                            "detections": [],
                        }
                        st.error(str(e))
    with b2:
        if st.button("🧹 Sembunyikan Kotak", use_container_width=True):
            st.session_state["active_detections"] = []
            st.session_state["box_expires_at"] = 0.0
            st.toast("Kotak disembunyikan.")

    if st.session_state["last_annotated_jpeg"] is not None:
        st.download_button(
            label="💾 Simpan Gambar Deteksi",
            data=st.session_state["last_annotated_jpeg"],
            file_name=st.session_state["last_annotated_filename"],
            mime="image/jpeg",
            use_container_width=True,
        )

    res = st.session_state["last_result"]
    hist = st.session_state["history"]

    if res:
        status_txt = str(res.get("status", "-")).upper()
        st.metric("Status", status_txt)
        m1, m2, m3 = st.columns(3)
        m1.metric("Severity", str(res.get("severity", "-")).capitalize())
        m2.metric("Confidence", f"{float(res.get('confidence', 0.0)) * 100:.1f}%")
        m3.metric("Kotak", len(res.get("detections", [])))
        st.write(f"**Kamera:** {res.get('kamera', '-')}")
        st.write(f"**Waktu:** {res.get('waktu', '-')}")
        st.write(f"**Deskripsi:** {res.get('description', '-')}")
    else:
        st.info("Pilih kamera di sidebar lalu klik **Deteksi Sekarang** untuk mengecek kondisi jalan.")

if hist:
    st.divider()
    st.subheader("Riwayat Deteksi")
    st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)

if st.session_state["gov_reports"]:
    st.divider()
    st.subheader("Riwayat Laporan Pemerintah (Dummy)")
    st.dataframe(pd.DataFrame(st.session_state["gov_reports"]), use_container_width=True, hide_index=True)