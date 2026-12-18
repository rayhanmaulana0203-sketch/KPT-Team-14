"""
=============================================================================
MODUL INTI: similarity.py
=============================================================================
Tujuan file ini:
1. Membaca isi teks dari file .txt dan .docx.
2. Membersihkan teks menjadi token kata (mendukung stopwords & N-gram).
3. Menghitung skor kemiripan antar pasangan dokumen menggunakan:
   - Jaccard Similarity (berbasis himpunan kata unik)
   - Cosine Similarity (berbasis vektor frekuensi kata)
   - TF-IDF + Cosine Similarity (framework tambahan di luar skenario: scikit-learn)
4. Menjalankan perhitungan semua pasangan dokumen secara PARALEL di banyak
   core CPU menggunakan concurrent.futures.ProcessPoolExecutor (materi KPT).
5. Menyediakan mode Serial sebagai pembanding (benchmark) agar kecepatan
   dan pembuktian multiprocessing (Process ID / PID berbeda) bisa didemokan.

Catatan presentasi (penting untuk Windows & Streamlit Cloud):
- Fungsi worker `_compute_pair` WAJIB diletakkan di level teratas (top-level),
  bukan di dalam fungsi lain atau lambda, karena ProcessPoolExecutor di Windows
  menggunakan metode "spawn" yang membutuhkan serialisasi (pickle).
=============================================================================
"""

import io
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Literal

# =============================================================================
# FRAMEWORK DI LUAR SKENARIO: scikit-learn
# Digunakan untuk TF-IDF Vectorizer dan perhitungan kemiripan berbasis bobot
# kata (kata yang jarang muncul diberi bobot lebih tinggi daripada kata umum).
# Menggunakan import aman (opsional) agar aplikasi tetap jelas pesan errornya
# jika library belum terpasang di lingkungan lokal.
# =============================================================================
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# Tipe metode kemiripan yang didukung aplikasi
SimilarityMethod = Literal["jaccard", "cosine", "tfidf"]

# Daftar stopwords Bahasa Indonesia ringkas untuk menyaring kata penghubung umum
# sehingga skor kemiripan lebih fokus pada kata kunci bermakna.
INDONESIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "dan", "di", "ke", "dari", "yang", "untuk", "pada", "dengan", "atau",
        "ini", "itu", "adalah", "sebagai", "dalam", "tidak", "akan", "juga",
        "oleh", "karena", "dapat", "bisa", "lebih", "sudah", "telah", "saat",
        "ada", "kita", "kami", "saya", "anda", "mereka", "nya", "hal", "bila",
        "jika", "agar", "maka", "seperti", "antara", "serta", "hanya", "masih",
        "harus", "sangat", "tersebut", "lain", "semua", "setiap", "sebuah",
        "suatu", "bahwa", "namun", "tetapi", "tapi", "tanpa", "bagi", "sampai",
        "hingga", "tentang", "melalui", "menjadi", "memiliki", "merupakan",
        "yaitu", "yakni", "pun", "lagi", "saja", "belum", "perlu", "para",
    }
)


def extract_text(filename: str, content: bytes) -> str:
    """
    Mengekstrak teks polos (plain text) dari byte file .txt atau .docx.

    Alur kerja:
    - Jika file .txt: coba decode UTF-8 dahulu, lalu fallback ke latin-1
      agar karakter khusus dari Microsoft Windows tidak menyebabkan crash.
    - Jika file .docx: baca lewat `io.BytesIO` (tanpa perlu menyimpan ke disk),
      lalu gabungkan semua paragraf dan teks dalam tabel.
    """
    lower_name = filename.lower()

    if lower_name.endswith(".txt"):
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="replace")

    if lower_name.endswith(".docx"):
        # Import lazy di dalam fungsi agar worker ProcessPoolExecutor lebih ringan
        # (tidak perlu memuat modul python-docx di setiap proses anak)
        from docx import Document

        doc = Document(io.BytesIO(content))
        parts: list[str] = []

        # Ambil seluruh paragraf yang tidak kosong
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                parts.append(text)

        # Ambil juga teks di dalam tabel (sering ada pada tugas/laporan kuliah)
        for table in doc.tables:
            for row in table.rows:
                row_text = " ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    parts.append(row_text)

        return "\n".join(parts)

    raise ValueError(f"Format file tidak didukung: {filename}")


def tokenize(
    text: str,
    remove_stopwords: bool = False,
    ngram_size: int = 1,
) -> list[str]:
    """
    Mengubah teks mentah menjadi daftar token kata (huruf kecil).

    Parameter:
    - text: isi dokumen.
    - remove_stopwords: jika True, hapus kata penghubung umum Bahasa Indonesia.
    - ngram_size:
        * 1 = unigram (kata tunggal, mis. ["komputasi", "paralel"])
        * 2 = bigram (frasa 2 kata berurutan, mis. ["komputasi paralel", ...])
    """
    # Regex mengambil kata alfanumerik (mengabaikan tanda baca)
    words = re.findall(r"\b\w+\b", text.lower())

    if remove_stopwords:
        words = [w for w in words if w not in INDONESIAN_STOPWORDS]

    if ngram_size == 2:
        if len(words) < 2:
            return words
        return [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]

    return words


def jaccard_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    """
    Menghitung Jaccard Similarity dalam skala 0% sampai 100%.

    Rumus:
        Jaccard(A, B) = |A ∩ B| / |A ∪ B| * 100%

    Kelebihan: sederhana dan mudah dijelaskan saat presentasi.
    Kekurangan: hanya melihat kata unik (frekuensi pengulangan tidak dihitung).
    """
    set_a = set(tokens_a)
    set_b = set(tokens_b)

    if not set_a and not set_b:
        return 0.0

    union = set_a | set_b
    if not union:
        return 0.0

    return (len(set_a & set_b) / len(union)) * 100.0


def cosine_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    """
    Menghitung Cosine Similarity berbasis frekuensi kata (0% - 100%).

    Rumus:
        Cosine(A, B) = (A · B) / (||A|| * ||B||) * 100%

    Kelebihan: mempertimbangkan seberapa sering sebuah kata muncul,
    dan lebih tahan terhadap perbedaan panjang dokumen.
    """
    if not tokens_a or not tokens_b:
        return 0.0

    freq_a = Counter(tokens_a)
    freq_b = Counter(tokens_b)

    # Perkalian titik (dot product) hanya dihitung untuk kata yang muncul di keduanya
    common_words = set(freq_a.keys()) & set(freq_b.keys())
    dot_product = sum(freq_a[w] * freq_b[w] for w in common_words)

    # Panjang vektor (Euclidean norm)
    norm_a = math.sqrt(sum(v * v for v in freq_a.values()))
    norm_b = math.sqrt(sum(v * v for v in freq_b.values()))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return (dot_product / (norm_a * norm_b)) * 100.0


def _compute_tfidf_chunk(
    task: tuple[list[tuple[str, str]], list[tuple[int, int]], bool, int],
) -> tuple[list[tuple[str, str, float]], int]:
    """
    Worker top-level untuk menghitung batch pasangan TF-IDF secara paralel.

    Setiap worker menerima matriks/vektor dokumen yang sudah dibobot TF-IDF
    secara lokal atau memproses potongan pasangan (chunk) dan mengembalikan
    PID prosesnya agar pembagian kerja antar core bisa dibuktikan.
    """
    docs_text, pair_indices, remove_stopwords, ngram_size = task
    pid = os.getpid()

    # Siapkan stopword hanya jika diminta
    stop_words = list(INDONESIAN_STOPWORDS) if remove_stopwords else None
    ngram_range = (1, 1) if ngram_size == 1 else (2, 2)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"\b\w+\b",
        stop_words=stop_words,
        ngram_range=ngram_range,
    )

    names = [name for name, _ in docs_text]
    corpus = [text for _, text in docs_text]

    # Tangani kasus semua dokumen kosong setelah stopword dihapus
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return [(names[i], names[j], 0.0) for i, j in pair_indices], pid

    # linear_kernel pada vektor TF-IDF ternormalisasi L2 = Cosine Similarity
    sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

    chunk_results: list[tuple[str, str, float]] = []
    for i, j in pair_indices:
        score = float(sim_matrix[i, j]) * 100.0
        chunk_results.append((names[i], names[j], round(max(0.0, min(100.0, score)), 2)))

    return chunk_results, pid


def _compute_pair(
    task: tuple[str, list[str], str, list[str], SimilarityMethod],
) -> tuple[str, str, float, int]:
    """
    Fungsi worker top-level yang dieksekusi di proses terpisah (multi-core)
    oleh ProcessPoolExecutor.

    Mengembalikan:
        (nama_file_a, nama_file_b, skor_kemiripan, worker_pid)

    Mengapa mengembalikan `os.getpid()`?
    Agar saat presentasi kita dapat MEMBUKTIKAN bahwa pasangan dokumen
    benar-benar dihitung oleh beberapa proses OS yang berbeda, bukan serial.
    """
    name_a, tokens_a, name_b, tokens_b, method = task

    if method == "cosine":
        score = cosine_similarity(tokens_a, tokens_b)
    else:
        score = jaccard_similarity(tokens_a, tokens_b)

    return name_a, name_b, round(score, 2), os.getpid()


def deduplicate_filenames(documents: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """
    Memastikan setiap nama file bersifat unik.
    Jika ada 2 file dengan nama sama (mis. "tugas.txt"), otomatis diubah menjadi
    "tugas.txt" dan "tugas (2).txt" agar tidak tertimpa di heatmap/tabel.
    """
    counts: dict[str, int] = {}
    result: list[tuple[str, str]] = []

    for name, text in documents:
        if name not in counts:
            counts[name] = 1
            result.append((name, text))
        else:
            counts[name] += 1
            base, ext = os.path.splitext(name)
            result.append((f"{base} ({counts[name]}){ext}", text))

    return result


def compute_all_pairs_detailed(
    documents: list[tuple[str, str]],
    method: SimilarityMethod = "jaccard",
    max_workers: int | None = None,
    remove_stopwords: bool = False,
    ngram_size: int = 1,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """
    Menghitung skor kemiripan seluruh pasangan unik C(n, 2) secara PARALEL
    menggunakan ProcessPoolExecutor.

    Mengembalikan tuple:
    1. results: daftar dict pasangan yang sudah diurutkan dari skor tertinggi.
    2. meta: metadata eksekusi paralel (waktu, jumlah worker, distribusi PID,
       chunksize, dan mode eksekusi).
    """
    clean_docs = deduplicate_filenames(documents)
    start_time = time.perf_counter()

    # Jika pengguna memilih TF-IDF (framework scikit-learn)
    if method == "tfidf":
        if not SKLEARN_AVAILABLE:
            raise RuntimeError(
                "Library scikit-learn belum terpasang. Jalankan: pip install scikit-learn"
            )

        pair_indices = list(combinations(range(len(clean_docs)), 2))
        if not pair_indices:
            return [], {
                "elapsed": 0.0,
                "workers_requested": max_workers or 1,
                "unique_pids": [],
                "pid_counts": {},
                "chunksize": 1,
                "mode": "parallel",
                "main_pid": os.getpid(),
            }

        worker_count = max(1, max_workers or (os.cpu_count() or 2))
        # Bagi daftar pasangan ke beberapa batch sesuai jumlah worker
        chunk_size = max(1, math.ceil(len(pair_indices) / worker_count))
        chunks = [
            (clean_docs, pair_indices[i : i + chunk_size], remove_stopwords, ngram_size)
            for i in range(0, len(pair_indices), chunk_size)
        ]

        results: list[dict[str, object]] = []
        pid_counter: Counter[int] = Counter()

        # Eksekusi paralel menggunakan ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            for chunk_results, pid in executor.map(_compute_tfidf_chunk, chunks):
                pid_counter[pid] += len(chunk_results)
                for name_a, name_b, score in chunk_results:
                    results.append(
                        {
                            "File 1": name_a,
                            "File 2": name_b,
                            "Kemiripan (%)": score,
                            "Worker PID": pid,
                        }
                    )

        results.sort(key=lambda row: float(row["Kemiripan (%)"]), reverse=True)
        elapsed = time.perf_counter() - start_time
        return results, {
            "elapsed": elapsed,
            "workers_requested": worker_count,
            "unique_pids": sorted(pid_counter.keys()),
            "pid_counts": {str(k): v for k, v in sorted(pid_counter.items())},
            "chunksize": chunk_size,
            "mode": "parallel-tfidf",
            "main_pid": os.getpid(),
        }

    # Metode standar: Jaccard atau Cosine sederhana
    tokenized_docs = [
        (name, tokenize(text, remove_stopwords=remove_stopwords, ngram_size=ngram_size))
        for name, text in clean_docs
    ]

    # Bangkitkan semua kombinasi pasangan unik: n * (n - 1) / 2
    tasks = [
        (name_a, tokens_a, name_b, tokens_b, method)
        for (name_a, tokens_a), (name_b, tokens_b) in combinations(tokenized_docs, 2)
    ]

    if not tasks:
        return [], {
            "elapsed": 0.0,
            "workers_requested": max_workers or 1,
            "unique_pids": [],
            "pid_counts": {},
            "chunksize": 1,
            "mode": "parallel",
            "main_pid": os.getpid(),
        }

    worker_count = max(1, max_workers or (os.cpu_count() or 2))

    # Rumus chunksize menjaga keseimbangan antara overhead IPC (antar proses)
    # dan pemerataan beban kerja ke setiap core CPU.
    chunksize = max(1, len(tasks) // (worker_count * 4))

    results = []
    pid_counter = Counter()

    # Inti KPT: ProcessPoolExecutor membuat pool proses terpisah (bebas GIL Python)
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for name_a, name_b, score, pid in executor.map(
            _compute_pair, tasks, chunksize=chunksize
        ):
            pid_counter[pid] += 1
            results.append(
                {
                    "File 1": name_a,
                    "File 2": name_b,
                    "Kemiripan (%)": score,
                    "Worker PID": pid,
                }
            )

    results.sort(key=lambda row: float(row["Kemiripan (%)"]), reverse=True)
    elapsed = time.perf_counter() - start_time

    return results, {
        "elapsed": elapsed,
        "workers_requested": worker_count,
        "unique_pids": sorted(pid_counter.keys()),
        "pid_counts": {str(k): v for k, v in sorted(pid_counter.items())},
        "chunksize": chunksize,
        "mode": "parallel",
        "main_pid": os.getpid(),
    }


def compute_all_pairs(
    documents: list[tuple[str, str]],
    method: SimilarityMethod = "jaccard",
    max_workers: int | None = None,
) -> list[dict[str, object]]:
    """
    Wrapper kompatibilitas untuk fungsi lama yang hanya membutuhkan list hasil.
    """
    results, _ = compute_all_pairs_detailed(
        documents=documents,
        method=method,
        max_workers=max_workers,
    )
    return results


def compute_all_pairs_serial(
    documents: list[tuple[str, str]],
    method: SimilarityMethod = "jaccard",
    remove_stopwords: bool = False,
    ngram_size: int = 1,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """
    Menghitung seluruh pasangan secara SERIAL (1 proses saja) untuk kebutuhan
    benchmarking & perbandingan performa terhadap ProcessPoolExecutor.
    """
    clean_docs = deduplicate_filenames(documents)
    start_time = time.perf_counter()
    main_pid = os.getpid()

    if method == "tfidf":
        pair_indices = list(combinations(range(len(clean_docs)), 2))
        chunk_results, pid = _compute_tfidf_chunk(
            (clean_docs, pair_indices, remove_stopwords, ngram_size)
        )
        results = [
            {
                "File 1": a,
                "File 2": b,
                "Kemiripan (%)": s,
                "Worker PID": pid,
            }
            for a, b, s in chunk_results
        ]
    else:
        tokenized_docs = [
            (name, tokenize(text, remove_stopwords=remove_stopwords, ngram_size=ngram_size))
            for name, text in clean_docs
        ]
        results = []
        for (name_a, tokens_a), (name_b, tokens_b) in combinations(tokenized_docs, 2):
            if method == "cosine":
                score = cosine_similarity(tokens_a, tokens_b)
            else:
                score = jaccard_similarity(tokens_a, tokens_b)
            results.append(
                {
                    "File 1": name_a,
                    "File 2": name_b,
                    "Kemiripan (%)": round(score, 2),
                    "Worker PID": main_pid,
                }
            )

    results.sort(key=lambda row: float(row["Kemiripan (%)"]), reverse=True)
    elapsed = time.perf_counter() - start_time

    return results, {
        "elapsed": elapsed,
        "workers_requested": 1,
        "unique_pids": [main_pid],
        "pid_counts": {str(main_pid): len(results)},
        "chunksize": len(results) or 1,
        "mode": "serial",
        "main_pid": main_pid,
    }


def benchmark_serial_vs_parallel(
    documents: list[tuple[str, str]],
    method: SimilarityMethod = "jaccard",
    max_workers: int = 4,
    remove_stopwords: bool = False,
    ngram_size: int = 1,
) -> dict[str, object]:
    """
    Menjalankan benchmark nyata antara eksekusi Serial (1 proses) dan Paralel
    (ProcessPoolExecutor dengan N worker).

    Catatan presentasi:
    Untuk jumlah dokumen kecil (mis. < 15 file), overhead pembuatan proses baru
    di Windows kadang membuat waktu paralel sedikit lebih lama daripada serial.
    Hal ini justru fenomena penting dalam Komputasi Paralel & Terdistribusi
    (Amdahl's Law & IPC overhead).
    """
    _, serial_meta = compute_all_pairs_serial(
        documents=documents,
        method=method,
        remove_stopwords=remove_stopwords,
        ngram_size=ngram_size,
    )
    _, parallel_meta = compute_all_pairs_detailed(
        documents=documents,
        method=method,
        max_workers=max_workers,
        remove_stopwords=remove_stopwords,
        ngram_size=ngram_size,
    )

    serial_time = float(serial_meta["elapsed"])
    parallel_time = float(parallel_meta["elapsed"])
    speedup = serial_time / parallel_time if parallel_time > 0 else 0.0

    return {
        "serial_time": serial_time,
        "parallel_time": parallel_time,
        "speedup": speedup,
        "workers": max_workers,
        "serial_pids": serial_meta["unique_pids"],
        "parallel_pids": parallel_meta["unique_pids"],
        "total_pairs": len(documents) * (len(documents) - 1) // 2,
    }


def compare_pair_detail(
    name_a: str,
    text_a: str,
    name_b: str,
    text_b: str,
    remove_stopwords: bool = False,
    ngram_size: int = 1,
) -> dict[str, object]:
    """
    Menganalisis satu pasangan dokumen secara mendalam untuk tab Detail Pasangan:
    - Menghitung ketiga skor sekaligus: Jaccard, Cosine, dan TF-IDF (jika ada).
    - Mengambil daftar token kata/frasa yang sama (irisan) beserta frekuensinya.
    """
    tokens_a = tokenize(text_a, remove_stopwords=remove_stopwords, ngram_size=ngram_size)
    tokens_b = tokenize(text_b, remove_stopwords=remove_stopwords, ngram_size=ngram_size)

    jaccard = round(jaccard_similarity(tokens_a, tokens_b), 2)
    cosine = round(cosine_similarity(tokens_a, tokens_b), 2)

    tfidf_score: float | None = None
    if SKLEARN_AVAILABLE:
        pair_res, _ = _compute_tfidf_chunk(
            ([(name_a, text_a), (name_b, text_b)], [(0, 1)], remove_stopwords, ngram_size)
        )
        if pair_res:
            tfidf_score = pair_res[0][2]

    freq_a = Counter(tokens_a)
    freq_b = Counter(tokens_b)
    shared = sorted(
        set(freq_a.keys()) & set(freq_b.keys()),
        key=lambda w: freq_a[w] + freq_b[w],
        reverse=True,
    )

    shared_rows = [
        {
            "Kata / Frasa": word,
            f"Di {name_a}": freq_a[word],
            f"Di {name_b}": freq_b[word],
            "Total Muncul": freq_a[word] + freq_b[word],
        }
        for word in shared
    ]

    return {
        "jaccard": jaccard,
        "cosine": cosine,
        "tfidf": tfidf_score,
        "shared_count": len(shared),
        "unique_a": len(set(tokens_a)),
        "unique_b": len(set(tokens_b)),
        "shared_rows": shared_rows,
    }
