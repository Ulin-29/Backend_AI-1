# ========================= main.py (FULL with kategori) =========================
import os
import io
import cv2
import gc
import time
import fitz
import hashlib
import tempfile
import numpy as np
from typing import List, Tuple, Dict, Any, Union
from concurrent.futures import ThreadPoolExecutor
from fuzzywuzzy import fuzz

# ====== Proyek kamu ======
from Verifikasi_Fuzzy_Fix import VERIFICATION_TEMPLATES
from modules.dl_classifier import predict_page_class  # klasifikasi per-halaman via path gambar

# ====== Optional libs (dibuat aman) ======
EASYOCR_AVAILABLE = True
TORCH_AVAILABLE = True
PIL_AVAILABLE = True
DATABASE_AVAILABLE = True
CACHE_AVAILABLE = True

try:
    import easyocr
except Exception:
    EASYOCR_AVAILABLE = False

try:
    import torch
except Exception:
    TORCH_AVAILABLE = False

try:
    from PIL import Image
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except Exception:
    PIL_AVAILABLE = False

# Opsional DB/cache
try:
    from modules.database_handler import save_verification_run, save_verification_details
    try:
        from modules.database_handler import check_cache, save_to_cache
    except Exception:
        CACHE_AVAILABLE = False
except Exception:
    DATABASE_AVAILABLE = False
    CACHE_AVAILABLE = False


# ===== Alias key tunggal: tambahkan BAUT-1 yang menunjuk ke BAUT =====
if "BAUT" in VERIFICATION_TEMPLATES and "BAUT-1" not in VERIFICATION_TEMPLATES:
    VERIFICATION_TEMPLATES["BAUT-1"] = VERIFICATION_TEMPLATES["BAUT"]

# ===== Normalisasi nama (tidak menambah key baru ke template) =====
ALIAS_MAP = {
    "baut1": "BAUT",
    "baut 1": "BAUT",
    "baut-1": "BAUT",
    "baut": "BAUT",
}
def normalize_doc_type(name: str) -> str:
    """Samakan variasi nama (baut1/baut-1/baut 1) ke BAUT, tanpa menambah key dropdown."""
    if not isinstance(name, str):
        return name
    return ALIAS_MAP.get(name.strip().lower(), name.strip().upper())


# ====== Model global (di-load sekali) ======
_easy_reader = None

def get_file_hash(file_path: str) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def get_easyocr_reader(langs: List[str] = None, force_gpu: Union[bool, None] = None):
    """
    Init EasyOCR Reader sekali (re-use untuk semua halaman).
    force_gpu: True/False/None (None = auto dari torch.cuda.is_available()).
    """
    if not EASYOCR_AVAILABLE:
        raise RuntimeError("EasyOCR tidak tersedia. Install: pip install easyocr torch torchvision")

    global _easy_reader
    if _easy_reader is not None:
        return _easy_reader

    if langs is None:
        langs = ['id', 'en']

    use_gpu = False
    if force_gpu is True:
        use_gpu = True
    elif force_gpu is False:
        use_gpu = False
    else:
        use_gpu = (TORCH_AVAILABLE and torch.cuda.is_available())

    _easy_reader = easyocr.Reader(langs, gpu=use_gpu, verbose=False)
    print(f"✅ EasyOCR initialized | GPU={use_gpu}")
    return _easy_reader


# ====== Preprocess cepat ======
def preprocess_image_fast(image_bgr: np.ndarray, max_width: int = 1000) -> np.ndarray:
    try:
        h, w = image_bgr.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    except Exception:
        return image_bgr


# ====== OCR per gambar ======
def easyocr_extract_text(image_input: Union[str, np.ndarray, "Image.Image"],
                         min_conf: float = 0.7,
                         force_gpu: Union[bool, None] = None) -> str:
    """
    OCR cepat: input path / np.ndarray(BGR) / PIL Image.
    Filter hasil di bawah min_conf.
    """
    reader = get_easyocr_reader(force_gpu=force_gpu)

    # Normalisasi input
    if isinstance(image_input, str) and os.path.exists(image_input):
        img_bgr = cv2.imread(image_input, cv2.IMREAD_COLOR)
    elif isinstance(image_input, np.ndarray):
        img_bgr = image_input
    elif PIL_AVAILABLE and hasattr(image_input, 'convert'):
        img_bgr = cv2.cvtColor(np.array(image_input.convert('RGB')), cv2.COLOR_RGB2BGR)
    else:
        raise ValueError("Tipe image_input tidak dikenali untuk OCR.")

    img_bgr = preprocess_image_fast(img_bgr, max_width=1000)

    results = reader.readtext(img_bgr)  # -> [(bbox, text, conf), ...]
    lines = [t.strip() for (_, t, conf) in results if t and conf is not None and conf >= min_conf]
    return " ".join(lines).strip()


# ====== PDF -> list teks per halaman (FAST) ======
def extract_pdf_fast(pdf_path: str,
                     dpi_fast: int = 96,
                     chunk_size: int = 5,
                     max_workers: int = 2,
                     min_conf: float = 0.7,
                     force_gpu: Union[bool, None] = None) -> Tuple[List[str], List[str]]:
    pages_text: List[str] = []
    page_classes: List[str] = []  # tetap disiapkan bila dipakai modul lain; tidak dipakai di hasil sederhana

    try:
        doc = fitz.open(pdf_path)
        total = len(doc)
        print(f"📄 Total pages: {total} | DPI={dpi_fast} | chunk={chunk_size} | workers={max_workers}")

        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            imgs, temp_paths = [], []

            # Render halaman -> image
            for i in range(start, end):
                page = doc[i]
                pix = page.get_pixmap(dpi=dpi_fast)
                tmp_path = os.path.join(tempfile.gettempdir(), f"fast_page_{i}.jpg")
                pix.save(tmp_path)
                temp_paths.append(tmp_path)

                if PIL_AVAILABLE:
                    try:
                        img_data = pix.tobytes("ppm")
                        pil = Image.open(io.BytesIO(img_data))
                        imgs.append(pil)
                    except Exception:
                        imgs.append(tmp_path)
                else:
                    imgs.append(tmp_path)

            # OCR
            def _ocr_one(x):
                return easyocr_extract_text(x, min_conf=min_conf, force_gpu=force_gpu)

            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                ocr_texts = list(ex.map(_ocr_one, imgs))

            # Klasifikasi halaman (per path) — tetap ada agar kompatibel
            chunk_classes = []
            for p in temp_paths:
                try:
                    c = predict_page_class(p)
                except Exception:
                    c = "UNKNOWN"
                chunk_classes.append(c)
                try:
                    os.remove(p)
                except Exception:
                    pass

            pages_text.extend(ocr_texts)
            page_classes.extend(chunk_classes)

            # Cleanup
            del imgs, temp_paths, ocr_texts, chunk_classes
            gc.collect()

            print(f"✅ Pages {start+1}-{end} processed")

        doc.close()
    except Exception as e:
        print(f"❌ PDF extraction error: {e}")

    return pages_text, page_classes


# ====== Matching pintar (ringan, cukup untuk sederhana) ======
def intelligent_item_matching(item_name: str, pages_text: List[str]) -> bool:
    """
    Kembalikan True jika item tampak ditemukan di salah satu halaman.
    (pakai exact + fuzzy ringan)
    """
    item_lower = item_name.lower()
    tokens = [w for w in item_lower.split() if len(w) > 2]
    priority_terms = tokens[:2] if len(tokens) >= 2 else tokens

    for page_text in pages_text:
        p = page_text.lower()

        # exact cepat
        exact_hits = sum(1 for t in priority_terms if t in p)
        if priority_terms and exact_hits / len(priority_terms) >= 0.5:
            return True

        # fuzzy ringan (cek per baris)
        lines = p.split('\n')
        fuzzy_hits = 0
        for t in priority_terms:
            best = 0
            for ln in lines:
                v = fuzz.partial_ratio(t, ln)
                if v > best:
                    best = v
            if best >= 80:  # ambang cukup ketat agar tidak terlalu sensitif
                fuzzy_hits += 1
        if priority_terms and fuzzy_hits / len(priority_terms) >= 0.5:
            return True

    return False


# ====== Hasil SEDERHANA untuk TEMPLATE (dengan 'kategori') ======
def compare_with_template_fast(pages_text: List[str],
                               page_classes: List[str],
                               doc_type: str) -> List[Dict[str, Any]]:
    """
    Keluaran kompatibel: name, status, keterangan, kategori
    """
    template = VERIFICATION_TEMPLATES.get(doc_type, [])
    results = []

    for item in template:
        name = item.get("name", "ITEM")
        kategori = item.get("kategori", "-")
        found = intelligent_item_matching(name, pages_text)

        if found:
            status = "OK"
            ket = "DITEMUKAN"
        else:
            status = "TIDAK OK"
            ket = "TIDAK DITEMUKAN"

        results.append({
            "name": name,
            "status": status,
            "keterangan": ket,
            "kategori": kategori  # <— penting untuk render_summary
        })

    return results


# ====== Hasil SEDERHANA untuk CHECKLIST manual (dengan 'kategori') ======
def _verify_with_checklist(pages_text: List[str], checklist: List[str]) -> Tuple[List[Dict[str, Any]], float, str]:
    extracted = " ".join(pages_text).casefold()
    results = []
    ok_count = 0

    for item in checklist:
        ok = item.casefold() in extracted
        ok_count += int(ok)
        results.append({
            "name": item,
            "status": "OK" if ok else "TIDAK OK",
            "keterangan": "DITEMUKAN" if ok else "TIDAK DITEMUKAN",
            "kategori": "-"  # <— default agar kompatibel
        })

    total = max(len(results), 1)
    score = round(100 * ok_count / total, 2)
    if score >= 95: level = "SANGAT BAIK"
    elif score >= 85: level = "BAIK"
    elif score >= 70: level = "CUKUP"
    else: level = "PERLU REVIEW"

    return results, score, level


# ====== Pipeline utama (FAST) ======
def process_verification_fast(pdf_path: str,
                              doc_type_or_checklist: Union[str, List[str], Tuple[str]],
                              username: str = "anonymous",
                              dpi: int = 96,
                              chunk_size: int = 5,
                              max_workers: int = 2,
                              min_conf: float = 0.7,
                              force_gpu: Union[bool, None] = None) -> Tuple[List[Dict[str, Any]], float, str]:
    """
    FAST mode untuk verifikasi.
    doc_type_or_checklist: "BAUT"/"BAUT-1"/dst. ATAU list checklist manual.
    """
    if not os.path.exists(pdf_path):
        return [], 0, "ERROR: File tidak ditemukan"

    # Cache check (opsional, hanya untuk template string)
    file_hash = None
    doc_type_cache_key = None
    if CACHE_AVAILABLE and isinstance(doc_type_or_checklist, str):
        try:
            file_hash = get_file_hash(pdf_path)
            doc_type_cache_key = normalize_doc_type(doc_type_or_checklist)
            cached = check_cache(file_hash, doc_type_cache_key)
            if cached:
                print("✅ Cache hit (FAST)")
                # cached harus: (results, score, level) dan results sudah punya 'kategori'
                return cached
        except Exception as e:
            print(f"Cache check error: {e}")

    print(f"🚀 FAST verification | dpi={dpi} | chunk={chunk_size} | workers={max_workers} | min_conf={min_conf}")
    pages_text, page_classes = extract_pdf_fast(
        pdf_path,
        dpi_fast=dpi,
        chunk_size=chunk_size,
        max_workers=max_workers,
        min_conf=min_conf,
        force_gpu=force_gpu
    )
    if not pages_text:
        return [], 0, "ERROR: OCR gagal / tidak ada teks terbaca"

    # Checklist manual
    if isinstance(doc_type_or_checklist, (list, tuple)):
        results, score, level = _verify_with_checklist(pages_text, list(doc_type_or_checklist))
        return results, score, level

    # Template (string)
    doc_type = normalize_doc_type(doc_type_or_checklist)
    if doc_type not in VERIFICATION_TEMPLATES:
        available = ", ".join(sorted(VERIFICATION_TEMPLATES.keys()))
        return [], 0, f"ERROR: Template '{doc_type}' tidak ditemukan. Tersedia: {available}"

    results = compare_with_template_fast(pages_text, page_classes, doc_type)

    ok = sum(1 for r in results if r["status"] == "OK")
    total = len(results) or 1
    score = round(100 * ok / total, 2)

    if score >= 95: level = "SANGAT BAIK"
    elif score >= 85: level = "BAIK"
    elif score >= 70: level = "CUKUP"
    else: level = "PERLU REVIEW"

    # Save DB + Cache (opsional)
    if DATABASE_AVAILABLE:
        try:
            run_id = save_verification_run(os.path.basename(pdf_path), score, level, username)
            if run_id:
                save_verification_details(run_id, results)
                print("💾 Saved to database")
        except Exception as e:
            print(f"DB save error: {e}")

    if CACHE_AVAILABLE and file_hash and doc_type_cache_key:
        try:
            save_to_cache(file_hash, doc_type_cache_key, (results, score, level))
            print("💾 Cached")
        except Exception as e:
            print(f"Cache save error: {e}")

    return results, score, level


# ====== Wrapper kompatibel (dipanggil dari Streamlit) ======
def process_verification(pdf_path: str,
                        second_arg: Union[str, List[str], Tuple[str]],
                        username: str = "anonymous") -> Tuple[List[Dict[str, Any]], float, str]:

    return process_verification_fast(
        pdf_path=pdf_path,
        doc_type_or_checklist=second_arg,
        username=username,
        dpi=96,
        chunk_size=5,
        max_workers=2,
        min_conf=0.7,
        force_gpu=None  # auto GPU
    )


# ====== CLI (opsional) ======
def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description="FAST Document Verification (EasyOCR)")
    p.add_argument("pdf", help="Path ke PDF")
    p.add_argument("doc", help="Doc type (e.g., BAUT / BAUT-1) atau gunakan --list untuk checklist manual")
    p.add_argument("--list", action="store_true", help="Interpret argumen kedua sebagai path file checklist (TXT/CSV)")
    p.add_argument("--quality", action="store_true", help="Mode lebih teliti (dpi 140, workers=3, min_conf 0.6)")
    p.add_argument("--cpu", action="store_true", help="Paksa CPU (abaikan GPU walau tersedia)")
    return p.parse_args()

def _load_checklist_from_file(path: str) -> List[str]:
    items = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            t = line.strip()
            if t:
                items.append(t)
    return items

def _run_cli():
    args = _parse_args()
    pdf_path = args.pdf
    if args.list:
        checklist = _load_checklist_from_file(args.doc)
        doc_or_list = checklist
    else:
        doc_or_list = args.doc

    if args.quality:
        results, score, level = process_verification_fast(
            pdf_path=pdf_path,
            doc_type_or_checklist=doc_or_list,
            dpi=140,
            chunk_size=6,
            max_workers=3,
            min_conf=0.6,
            force_gpu=(False if args.cpu else None)
        )
    else:
        results, score, level = process_verification_fast(
            pdf_path=pdf_path,
            doc_type_or_checklist=doc_or_list,
            dpi=96,
            chunk_size=5,
            max_workers=2,
            min_conf=0.7,
            force_gpu=(False if args.cpu else None)
        )

    print("\n📊 Final Results:")
    print(f"Score: {score:.1f}%")
    print(f"Level: {level}")
    print(f"Items: {len(results)}")
    ok = sum(1 for r in results if r["status"] == "OK")
    notok = sum(1 for r in results if r["status"] == "TIDAK OK")
    print(f"OK: {ok} | TIDAK OK: {notok}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        _run_cli()
    else:
        print("Usage:")
        print("  python main.py dokumen.pdf BAUT")
        print("  python main.py dokumen.pdf BAUT-1")
        print("  python main.py dokumen.pdf checklist.txt --list")
        print("  Tambahan: --quality | --cpu")
# ======================= END OF main.py (FULL with kategori) =======================
