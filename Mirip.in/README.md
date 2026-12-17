# Web Cek Kemiripan / Plagiarisme Teks Tugas

Aplikasi web sederhana untuk memeriksa kemiripan teks antar dokumen tugas (`.txt` / `.docx`) secara paralel menggunakan `ProcessPoolExecutor`.

## Stack
- **Streamlit** — Antarmuka web upload file dan tabel hasil
- **concurrent.futures.ProcessPoolExecutor** — Komputasi paralel skor kemiripan semua pasangan dokumen di banyak core CPU
- **Jaccard & Cosine Similarity** — Perhitungan kemiripan kata sederhana

## Cara Menjalankan

1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```

2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

3. Buka browser sesuai URL yang tampil (biasanya `http://localhost:8501`), upload file `.txt`/`.docx`, lalu klik **Periksa Kemiripan**. Jumlah 10–30 file disarankan; aplikasi menerima minimal 2 file valid.

## Laporan demo

[Unduh laporan presentasi Mirip.in (PDF)](Laporan_Demo_Mirip_in.pdf)
