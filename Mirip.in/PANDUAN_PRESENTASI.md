# Panduan Presentasi Mirip.in

Dokumen ini merangkum poin-poin penting dari setiap file kode agar mudah dijelaskan saat presentasi mata kuliah Komputasi Paralel dan Terdistribusi (KPT).

## 1. Alur Singkat Demo (2–3 Menit)

1. Buka aplikasi **Mirip.in**.
2. Pilih **Gunakan 12 dokumen demo** (atau unggah 10–30 file `.txt`/`.docx` asli).
3. Tunjukkan pilihan metode: **Jaccard**, **Cosine**, dan **TF-IDF Cosine (`scikit-learn`)** sebagai framework tambahan di luar skenario.
4. Klik **Periksa Kemiripan**.
5. Tunjukkan **Tabel Pasangan** (skor tertinggi + kolom `Worker PID`).
6. Tunjukkan tab **Grafik & Matriks** (Top 10 bar chart + heatmap).
7. Tunjukkan tab **Detail Pasangan** (pilih pasangan teratas, lihat perbandingan 3 skor & kata yang sama).
8. Tunjukkan tab **Bukti Paralel & Benchmark**:
   - Jelaskan bahwa **Worker PID** berbeda-beda dan berbeda dari **Main PID** Streamlit → bukti nyata multiprocessing berjalan paralel di banyak core.
   - Klik **Jalankan Benchmark Serial vs Paralel** untuk membandingkan waktu nyata.

## 2. Penjelasan Per File Kode

### `similarity.py` (Mesin Utama & Multiprocessing)
- `extract_text()`: membaca byte file `.txt` (UTF-8 dengan fallback `latin-1`) dan `.docx` (paragraf + tabel via `python-docx` di memori `io.BytesIO`).
- `tokenize()`: mengubah teks ke huruf kecil, mengambil kata dengan regex, opsional hapus `INDONESIAN_STOPWORDS`, opsional bentuk **bigram (2-gram)**.
- `jaccard_similarity()`: menghitung irisan kata unik dibagi gabungan kata unik (`|A ∩ B| / |A ∪ B| * 100%`).
- `cosine_similarity()`: menghitung kemiripan sudut vektor frekuensi kata (`(A · B) / (||A|| * ||B||) * 100%`).
- `_compute_tfidf_chunk()`: menggunakan **`scikit-learn` (`TfidfVectorizer` + `linear_kernel`)** sebagai framework tambahan di luar skenario. Kata yang jarang muncul diberi bobot lebih tinggi.
- `_compute_pair()`: fungsi **top-level** (wajib di Windows karena metode `spawn` butuh `pickle`) yang dijalankan oleh setiap proses worker dan mengembalikan `(file_a, file_b, score, os.getpid())`.
- `compute_all_pairs_detailed()`: inti KPT — membangkitkan semua kombinasi unik `C(n, 2)` lalu membaginya ke banyak proses OS menggunakan `ProcessPoolExecutor(max_workers=worker_count)` dengan `chunksize`.
- `compute_all_pairs_serial()` & `benchmark_serial_vs_parallel()`: membandingkan eksekusi 1 proses vs multi-proses.

### `sample_data.py` (Data Demo)
- Berisi 12 dokumen teks realistis (`C(12,2) = 66` pasangan) yang sengaja memiliki 3 kelompok: sangat mirip/parafrase, mirip sedang, dan unik.

### `app.py` (Antarmuka Streamlit)
- `st.session_state`: menyimpan hasil agar filter tabel, pencarian, dan geser ambang batas (`threshold`) tidak memicu ulang `ProcessPoolExecutor`.
- `analysis_key`: kunci validasi cache; jika metode, jumlah worker, file, stopwords, atau N-gram berubah, hasil lama otomatis di-reset.
- Guard `if __name__ == "__main__":`: wajib di Windows agar proses anak dari `ProcessPoolExecutor` tidak ikut menjalankan ulang `main()`.

## 3. Antisipasi Pertanyaan Dosen (Q&A)

**Q: Kenapa pakai `ProcessPoolExecutor`, bukan `ThreadPoolExecutor`?**
> Karena perbandingan teks adalah beban **CPU-bound**. Di Python, thread dibatasi oleh **GIL (Global Interpreter Lock)** sehingga tidak benar-benar paralel di banyak core CPU. `ProcessPoolExecutor` membuat proses OS terpisah dengan interpreter & memori masing-masing sehingga bebas dari GIL.

**Q: Kenapa saat file sedikit, waktu paralel bisa sedikit lebih lambat dari serial?**
> Karena **overhead pembuatan proses baru (spawn) dan komunikasi antar proses (IPC / pickling)**. Ini sesuai dengan konsep **Amdahl's Law**. Semakin banyak dokumen/pasangan (atau semakin besar teks), semakin besar keuntungan paralelnya.

**Q: Kenapa ada tambahan `scikit-learn` TF-IDF?**
> Untuk memperkaya analisis di luar skenario dasar (Jaccard/Cosine sederhana). TF-IDF memberi bobot rendah pada kata umum yang muncul di hampir semua tugas dan bobot tinggi pada kata kunci spesifik, sehingga indikasi kemiripan lebih akurat.

**Q: Bagaimana membuktikan aplikasi ini benar-benar paralel dan bukan serial/dummy?**
> Setiap fungsi worker memanggil `os.getpid()` dan mengembalikan PID proses OS yang mengeksekusinya. Di tab **Bukti paralel & benchmark** terlihat beberapa PID berbeda yang memproses pasangan dokumen secara terpisah dari Main PID Streamlit.
