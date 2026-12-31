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


class StreamEngine:
    def __init__(self, stream_url, camera_name, examples, api_key):
        self.stream_url = stream_url
        self.camera_name = camera_name
        self.examples = examples
        self.client = genai.Client(api_key=api_key)

        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.stream_status = "Menghubungkan ke CCTV..."

        self.active_detections = []
        self.box_expires_at = 0.0
        self.last_result = None
        self.history = []

        self.box_duration = 5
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

    def _classify(self, img):
        contents = [INSTRUKSI_AWAL]
        for label in ("normal", "rusak", "berlubang"):
            for idx, (_, ex_part) in enumerate(self.examples[label], 1):
                contents += [f'Contoh kelas "{label}" #{idx}:', ex_part]
        test_part = pil_to_jpeg_part(img, max_size=640, quality=80)
        contents += ["GAMBAR UJI:", test_part, INSTRUKSI_AKHIR]

        response = self.client.models.generate_content(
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

    def scan_once(self):
        with self.lock:
            raw_jpg = self.latest_jpeg
            cam_name = self.camera_name

        if raw_jpg is None:
            return False, "Frame CCTV belum siap, tunggu sebentar lalu coba lagi."

        img = Image.open(io.BytesIO(raw_jpg)).convert("RGB")

        try:
            res = self._classify(img)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with self.lock:
                self.active_detections = res.get("detections", [])
                self.box_expires_at = time.time() + self.box_duration
                self.last_result = {"waktu": ts, "kamera": cam_name, **res}
                self.history.insert(0, {
                    "waktu": ts,
                    "kamera": cam_name,
                    "status": res.get("status", "-"),
                    "jumlah_kotak": len(res.get("detections", [])),
                    "severity": res.get("severity", "-"),
                    "confidence": float(res.get("confidence", 0.0)),
                    "description": res.get("description", ""),
                })
                self.history = self.history[:50]
            return True, ts
        except Exception as e:
            err_msg = str(e)
            with self.lock:
                self.last_result = {
                    "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "kamera": cam_name,
                    "status": "error",
                    "severity": "-",
                    "confidence": 0.0,
                    "description": f"Error AI: {err_msg}",
                    "detections": [],
                }
            return False, err_msg

    def clear_boxes(self):
        with self.lock:
            self.active_detections = []
            self.box_expires_at = 0.0

    def get_display_frame(self):
        with self.lock:
            raw_jpg = self.latest_jpeg
            dets = list(self.active_detections)
            expires = self.box_expires_at
            status = self.stream_status

        if raw_jpg is None:
            return None, status

        if dets and time.time() < expires:
            img = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
            annotated = draw_bounding_boxes(img, dets)
            buf = io.BytesIO()
            annotated.save(buf, format="JPEG", quality=75)
            return buf.getvalue(), status

        return raw_jpg, status

    def restart(self, new_url, new_camera_name):
        with self.lock:
            self.stream_url = new_url
            self.camera_name = new_camera_name
            self.latest_jpeg = None
            self.active_detections = []
            self.box_expires_at = 0.0
            self.stream_status = f"Berpindah ke {new_camera_name}..."
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass


@st.cache_resource
def get_engine(stream_url, camera_name, _examples, api_key):
    return StreamEngine(stream_url, camera_name, _examples, api_key)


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
    st.subheader("Referensi Aktif")
    st.write(f"- **normal**: {len(examples['normal'])} gambar")
    st.write(f"- **rusak**: {len(examples['rusak'])} gambar")
    st.write(f"- **berlubang**: {len(examples['berlubang'])} gambar")

    st.divider()
    if st.button("Hapus Riwayat"):
        eng = get_engine(DEFAULT_STREAM_URL, DEFAULT_CAMERA_NAME, examples, api_key)
        with eng.lock:
            eng.history = []
        st.rerun()

engine = get_engine(DEFAULT_STREAM_URL, DEFAULT_CAMERA_NAME, examples, api_key)

if stream_url.strip() and stream_url != engine.stream_url:
    engine.restart(stream_url.strip(), camera_label)
engine.box_duration = box_duration

col_vid, col_info = st.columns([1.6, 1])


@st.fragment(run_every=0.25)
def render_live_video():
    frame, s_status = engine.get_display_frame()
    if frame is not None:
        b64 = base64.b64encode(frame).decode("utf-8")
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
            with st.spinner("Menganalisis frame CCTV..."):
                ok, info = engine.scan_once()
            if ok:
                st.success(f"Selesai ({info}) — kotak tampil {box_duration} detik.")
            else:
                st.error(info)
    with b2:
        if st.button("🧹 Sembunyikan Kotak", use_container_width=True):
            engine.clear_boxes()
            st.toast("Kotak disembunyikan.")

    with engine.lock:
        res = engine.last_result
        hist = list(engine.history)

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