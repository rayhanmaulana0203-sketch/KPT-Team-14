# Mirip.in — Web Cek Kemiripan Teks Tugas (Multiprocessing)

Aplikasi web untuk memeriksa kemiripan teks antar dokumen tugas (`.txt` / `.docx`) secara paralel menggunakan `concurrent.futures.ProcessPoolExecutor` di banyak core CPU.

## Stack & Framework

- **Streamlit** — Antarmuka web upload file, pengaturan analisis, filter, dan grafik interaktif.
- **concurrent.futures.ProcessPoolExecutor** — Komputasi paralel skor kemiripan seluruh pasangan dokumen di banyak proses OS (bebas GIL Python).
- **Jaccard & Cosine Similarity** — Algoritma kemiripan kata sederhana sesuai skenario.
- **scikit-learn (`TfidfVectorizer` + `linear_kernel`)** *(framework tambahan di luar skenario)* — Perhitungan kemiripan berbasis pembobotan TF-IDF.
- **Altair & Pandas** — Grafik batang, heatmap matriks kemiripan, distribusi beban PID worker, benchmark, serta ekspor CSV/JSON/Markdown.

## Fitur Utama

1. **Upload 10–30 file `.txt`/`.docx`** (minimal 2 file valid) atau gunakan **12 Dokumen Demo** sekali klik untuk presentasi.
2. **Pilihan Metode**: Jaccard (kata unik), Cosine (frekuensi kata), dan TF-IDF Cosine (`scikit-learn`).
3. **Filter Stopwords Bahasa Indonesia & N-gram** (1-gram kata tunggal / 2-gram frasa dua kata).
4. **Tabel Pasangan Interaktif**: Pencarian nama file, filter status (Tinggi/Aman), progress bar persentase, dan kolom **Worker PID**.
5. **Visualisasi Lengkap**: Bar chart 10 pasangan tertinggi & Heatmap matriks kemiripan.
6. **Detail Pasangan**: Inspeksi 1 pasangan dengan perbandingan 3 skor sekaligus (Jaccard, Cosine, TF-IDF) + daftar kata/frasa yang sama.
7. **Bukti Multiprocessing & Benchmark**: Grafik distribusi pasangan per OS Process ID (PID) dan benchmark langsung **Serial vs Paralel**.
8. **Ekspor Laporan**: Unduh hasil dalam format CSV, JSON, dan Markdown (`.md`).

## Struktur File

- `app.py` — Antarmuka web Streamlit, manajemen `st.session_state`, visualisasi Altair, dan ekspor laporan.
- `similarity.py` — Ekstraksi teks `.txt`/`.docx`, tokenisasi, stopwords, N-gram, Jaccard, Cosine, TF-IDF (`scikit-learn`), `ProcessPoolExecutor`, benchmark serial vs paralel, dan analisis detail pasangan.
- `sample_data.py` — Generator 12 dokumen demo realistis untuk presentasi.
- `requirements.txt` — Daftar dependensi Python untuk lokal & Streamlit Community Cloud.
- `PANDUAN_PRESENTASI.md` — Ringkasan poin penjelasan kode & tanya jawab dosen saat presentasi.
- `.streamlit/config.toml` — Tema visual aplikasi.

## Cara Menjalankan di Lokal

1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```

2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

3. Buka browser sesuai URL yang tampil (biasanya `http://localhost:8501`), unggah file `.txt`/`.docx` atau pilih **Gunakan 12 dokumen demo**, lalu klik **Periksa Kemiripan**.

## Cara Deploy ke Streamlit Community Cloud

1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login menggunakan GitHub.
2. Klik **New app** / **Create app**.
3. Isi konfigurasi berikut:
   - **Repository**: `rayhanmaulana0203-sketch/KPT-Team-14`
   - **Branch**: `main`
   - **Main file path**: `Mirip.in/app.py`
4. Klik **Deploy**.

## Laporan Demo

[Unduh laporan presentasi Mirip.in (PDF)](Laporan_Demo_Mirip_in.pdf)
