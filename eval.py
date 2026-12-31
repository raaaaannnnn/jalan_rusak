import glob
import json
import os
import re
import time
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

XLSX_PATH = "ground_truth.xlsx"
IMAGE_DIR = "dataset_crop"  # ganti ke "dataset" jika tidak pakai folder crop
EXAMPLE_DIR = "examples"
MODEL_NAME = "gemini-3.5-flash-lite"

VALID_EXT = (".png", ".jpg", ".jpeg")

LABEL_MAP = {
    "normal": "normal",
    "rusak": "rusak",
    "lubang": "berlubang",
    "berlubang": "berlubang",
}

def resolve_image_path(image_dir, fname):
    path = os.path.join(image_dir, fname)
    if os.path.exists(path):
        return path
    base, _ = os.path.splitext(fname)
    for ext in (".png", ".jpg", ".jpeg", ".JPG", ".PNG", ".JPEG"):
        alt = os.path.join(image_dir, base + ext)
        if os.path.exists(alt):
            return alt
    return None

def sort_key_example(filepath):
    name = os.path.splitext(os.path.basename(filepath))[0]
    m = re.search(r"_(\d+)$", name)
    return int(m.group(1)) if m else 1

def load_examples_by_prefix(example_dir, prefix):
    pattern = os.path.join(example_dir, f"{prefix}*")
    files = sorted(
        (
            f for f in glob.glob(pattern)
            if os.path.splitext(f)[1].lower() in VALID_EXT
        ),
        key=sort_key_example,
    )
    return [(os.path.basename(f), Image.open(f)) for f in files]

# Otomatis muat semua contoh berdasarkan awalan nama file secara berurutan
ex_normal_list = load_examples_by_prefix(EXAMPLE_DIR, "contoh_normal")
ex_rusak_list = load_examples_by_prefix(EXAMPLE_DIR, "contoh_rusak")
ex_lubang_list = load_examples_by_prefix(EXAMPLE_DIR, "contoh_berlubang")

if not ex_normal_list or not ex_rusak_list or not ex_lubang_list:
    raise FileNotFoundError(
        "Pastikan folder examples\\ minimal punya 1 file untuk masing-masing: "
        "contoh_normal*, contoh_rusak*, dan contoh_berlubang* (.jpg/.png)"
    )

print("=== CONTOH REFERENSI DIMUAT ===")
print(f"normal    ({len(ex_normal_list)}): {[n for n, _ in ex_normal_list]}")
print(f"rusak     ({len(ex_rusak_list)}): {[n for n, _ in ex_rusak_list]}")
print(f"berlubang ({len(ex_lubang_list)}): {[n for n, _ in ex_lubang_list]}\n")

INSTRUKSI_AWAL = """
Kamu adalah inspektor jalan raya berbasis CCTV.
Gunakan semua gambar referensi berikut sebagai PATOKAN STANDAR klasifikasi:
""".strip()

INSTRUKSI_AKHIR = """
Bandingkan permukaan jalan pada GAMBAR UJI dengan seluruh gambar referensi di atas.
Abaikan cat/marka jalan berwarna (kuning, putih, hijau, merah, zebra cross), kendaraan, dan sambungan beton lurus rapi.

- "berlubang": ada lubang, cekungan gelap, atau genangan air di jalan — meski kecil atau jauh di belakang di balik area aspal yang mengelupas/bertambalan.
- "rusak": ada aspal terkelupas, retak nyata, atau tambalan kasar — meski hanya di tepi lajur atau sebagian kecil jalan.
- "normal": seluruh permukaan jalan mulus dan rata tanpa kerusakan tersebut.

Balas HANYA dalam JSON valid:
{
  "status": "normal|rusak|berlubang",
  "severity": "rendah|sedang|tinggi",
  "confidence": 0.0,
  "description": "penjelasan singkat kondisi/lokasi kerusakan"
}
""".strip()

# Baca Excel, buang baris kosong, dan batasi maksimal 30 data
df = pd.read_excel(XLSX_PATH)
df.columns = df.columns.str.strip()
df = df.dropna(subset=["file_name", "label_asli"])
df["file_name"] = df["file_name"].astype(str).str.strip()
df["label_asli"] = df["label_asli"].astype(str).str.strip()
df = df[(df["file_name"] != "") & (df["label_asli"] != "")].head(30).reset_index(drop=True)

hasil = []

for i, row in df.iterrows():
    fname = row["file_name"]
    raw_label = row["label_asli"].lower()
    label_asli = LABEL_MAP.get(raw_label, raw_label)
    img_path = resolve_image_path(IMAGE_DIR, fname)

    if not img_path:
        print(f"[SKIP] File tidak ditemukan: {fname}")
        continue

    berhasil = False
    for percobaan in range(1, 5):  # maksimal coba ulang 4 kali
        try:
            img = Image.open(img_path)
            contents = [INSTRUKSI_AWAL]

            for idx, (_, ex_img) in enumerate(ex_normal_list, 1):
                contents += [f'Contoh kelas "normal" #{idx}:', ex_img]
            for idx, (_, ex_img) in enumerate(ex_rusak_list, 1):
                contents += [f'Contoh kelas "rusak" #{idx}:', ex_img]
            for idx, (_, ex_img) in enumerate(ex_lubang_list, 1):
                contents += [f'Contoh kelas "berlubang" #{idx}:', ex_img]

            contents += ["GAMBAR UJI:", img, INSTRUKSI_AKHIR]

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
            prediksi = LABEL_MAP.get(raw_pred, raw_pred)
            print(f"[{i+1}/{len(df)}] {os.path.basename(img_path)} | Asli: {label_asli} | Prediksi: {prediksi}")

            hasil.append({
                "file_name": os.path.basename(img_path),
                "label_asli": label_asli,
                "prediksi": prediksi,
                "benar": label_asli == prediksi,
                "severity": data.get("severity", ""),
                "confidence": data.get("confidence", 0.0),
                "description": data.get("description", ""),
            })
            berhasil = True
            break
        except Exception as e:
            err_msg = str(e)
            if "PerDay" in err_msg or "GenerateRequestsPerDay" in err_msg:
                print(f"[STOP] Limit harian habis untuk model {MODEL_NAME}.")
                print(err_msg)
                raise SystemExit
            elif "503" in err_msg or "429" in err_msg:
                tunggu = 10 * percobaan
                print(f"[RETRY {percobaan}/4] {fname} | {err_msg}")
                time.sleep(tunggu)
            else:
                print(f"[ERROR] {fname}: {e}")
                break

    if not berhasil:
        print(f"[GAGAL] {fname} dilewati setelah 4 percobaan.")

    time.sleep(6)

res_df = pd.DataFrame(hasil)
res_df.to_excel("hasil_evaluasi.xlsx", index=False)

if not res_df.empty:
    labels = ["normal", "rusak", "berlubang"]
    acc = accuracy_score(res_df["label_asli"], res_df["prediksi"]) * 100
    print(f"\n=== HASIL EVALUASI (FEW-SHOT) ===")
    print(f"Total gambar diuji : {len(res_df)}")
    print(f"Akurasi            : {acc:.2f}%")
    print("\nConfusion Matrix (baris=asli, kolom=prediksi):")
    print(pd.DataFrame(
        confusion_matrix(res_df["label_asli"], res_df["prediksi"], labels=labels),
        index=labels,
        columns=labels,
    ))
    print("\nClassification Report:")
    print(classification_report(res_df["label_asli"], res_df["prediksi"], labels=labels, zero_division=0))
    print("Detail lengkap tersimpan di hasil_evaluasi.xlsx")