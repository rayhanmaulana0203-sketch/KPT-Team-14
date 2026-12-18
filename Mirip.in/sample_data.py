"""
=============================================================================
MODUL PENDUKUNG: sample_data.py
=============================================================================
Tujuan file ini:
Menyediakan 12 dokumen contoh realistis (tema tugas kuliah Komputasi Paralel
dan Terdistribusi) agar aplikasi bisa langsung didemokan saat presentasi
tanpa harus menyiapkan file .txt/.docx manual terlebih dahulu.

Pola kemiripan yang sengaja dirancang untuk demo:
1. Kelompok A (sangat mirip / indikasi plagiarisme tinggi):
   - tugas_andi_multiprocessing.txt
   - tugas_budi_salinan.txt
   - tugas_citra_parafrase.txt
2. Kelompok B (kemiripan sedang / topik sama):
   - laporan_dina_asyncio.txt
   - laporan_eka_concurrency.txt
3. Kelompok C (kemiripan rendah / topik berbeda):
   - makalah_fajar_basisdata.txt
   - makalah_gita_jaringan.txt
   - catatan_hadi_keamanan.txt
   - essay_indah_uiux.txt
   - ringkasan_joko_devops.txt
   - resume_kiki_ml.txt
   - catatan_lina_cloud.txt

Dengan 12 dokumen, total pasangan unik yang dihitung paralel adalah:
    C(12, 2) = 12 * 11 / 2 = 66 pasangan.
=============================================================================
"""


def get_demo_documents() -> list[tuple[str, str]]:
    """
    Mengembalikan daftar tuple (nama_file, isi_teks) sebanyak 12 dokumen demo.
    Fungsi ini dipakai tombol "Gunakan 12 Dokumen Demo" di app.py.
    """
    return [
        (
            "tugas_andi_multiprocessing.txt",
            (
                "Komputasi paralel menggunakan ProcessPoolExecutor pada Python memungkinkan "
                "eksekusi tugas komputasi berat di banyak core CPU secara bersamaan. "
                "Pendekatan ini mampu melewati batasan Global Interpreter Lock atau GIL "
                "karena setiap worker berjalan sebagai proses sistem operasi yang terpisah "
                "dengan ruang memori sendiri. Pada analisis kemiripan dokumen, setiap pasangan "
                "file dapat dibagi menjadi tugas independen lalu dikerjakan paralel untuk "
                "mempercepat waktu proses total. Parameter max_workers menentukan jumlah proses "
                "maksimal sedangkan chunksize mengurangi overhead komunikasi antar proses."
            ),
        ),
        (
            "tugas_budi_salinan.txt",
            (
                "Komputasi paralel menggunakan ProcessPoolExecutor pada Python memungkinkan "
                "eksekusi tugas komputasi berat di banyak core CPU secara bersamaan. "
                "Pendekatan ini mampu melewati batasan Global Interpreter Lock atau GIL "
                "karena setiap worker berjalan sebagai proses sistem operasi yang terpisah "
                "dengan ruang memori sendiri. Pada pemeriksaan kemiripan dokumen, setiap pasangan "
                "file dibagi menjadi tugas independen lalu dikerjakan paralel untuk mempercepat "
                "waktu proses total. Parameter max_workers mengatur jumlah proses maksimal."
            ),
        ),
        (
            "tugas_citra_parafrase.txt",
            (
                "Pada pemrograman Python, ProcessPoolExecutor digunakan untuk menjalankan "
                "pekerjaan berat secara paralel pada beberapa inti prosesor. Keunggulan utamanya "
                "adalah terbebas dari Global Interpreter Lock sebab tiap worker merupakan proses "
                "terpisah yang memiliki memori independen. Saat memeriksa kemiripan teks tugas, "
                "pasangan dokumen didistribusikan ke worker berbeda dan dihitung menggunakan "
                "metode Jaccard maupun Cosine. Pengaturan chunksize membantu menekan overhead "
                "komunikasi antar proses sehingga kinerja tetap efisien."
            ),
        ),
        (
            "laporan_dina_asyncio.txt",
            (
                "Concurrency berbasis asyncio sangat cocok untuk tugas I/O bound seperti "
                "permintaan jaringan, pembacaan basis data, atau pemanggilan API eksternal. "
                "Berbeda dengan multiprocessing yang memanfaatkan banyak core CPU untuk "
                "tugas CPU bound, asyncio memakai event loop tunggal yang berpindah antar "
                "coroutine ketika menunggu respon. Penggunaan kata kunci async dan await "
                "membuat alur program tetap rapi tanpa harus membuat banyak thread."
            ),
        ),
        (
            "laporan_eka_concurrency.txt",
            (
                "Pemilihan strategi concurrency bergantung pada karakteristik beban kerja. "
                "Untuk tugas I/O bound seperti request HTTP dan operasi file jaringan, "
                "asyncio atau ThreadPoolExecutor memberikan efisiensi tinggi. Sedangkan "
                "untuk tugas CPU bound seperti perhitungan matriks, enkripsi, dan perbandingan "
                "teks berskala besar, ProcessPoolExecutor lebih efektif karena dapat memakai "
                "banyak core CPU sekaligus melewati hambatan GIL."
            ),
        ),
        (
            "makalah_fajar_basisdata.txt",
            (
                "Normalisasi basis data relasional bertujuan mengurangi redundansi data serta "
                "mencegah anomali penyisipan, pembaruan, dan penghapusan. Tahapan normalisasi "
                "dimulai dari bentuk normal pertama hingga ketiga dengan memastikan setiap "
                "atribut non-kunci bergantung penuh pada kunci utama. Selain itu, penggunaan "
                "indeks B-Tree dapat mempercepat kueri pencarian pada tabel berukuran besar "
                "namun menambah sedikit biaya ketika terjadi operasi penulisan."
            ),
        ),
        (
            "makalah_gita_jaringan.txt",
            (
                "Protokol TCP menjamin pengiriman paket data yang andal melalui mekanisme "
                "three-way handshake, nomor urut, dan pengiriman ulang paket hilang. "
                "Sebaliknya, UDP menawarkan latensi rendah tanpa jaminan urutan sehingga "
                "sering digunakan pada streaming video langsung dan gim daring. "
                "Pemilihan protokol transport harus disesuaikan dengan kebutuhan keandalan "
                "dan kecepatan aplikasi jaringan."
            ),
        ),
        (
            "catatan_hadi_keamanan.txt",
            (
                "Keamanan aplikasi web modern membutuhkan penerapan prinsip defense in depth. "
                "Pengembang wajib memvalidasi seluruh input pengguna untuk mencegah serangan "
                "SQL injection serta cross-site scripting. Kata sandi tidak boleh disimpan "
                "dalam teks biasa melainkan di-hash menggunakan algoritma lambat seperti "
                "bcrypt atau Argon2 dengan tambahan salt unik pada setiap akun."
            ),
        ),
        (
            "essay_indah_uiux.txt",
            (
                "Desain antarmuka yang baik mengutamakan kejelasan hierarki visual, kontras "
                "warna yang memenuhi standar aksesibilitas, serta umpan balik langsung ketika "
                "pengguna berinteraksi dengan tombol atau formulir. Pada perangkat seluler, "
                "tata letak responsif mencegah elemen keluar dari layar dan menjaga ukuran "
                "area sentuh tetap nyaman bagi ibu jari."
            ),
        ),
        (
            "ringkasan_joko_devops.txt",
            (
                "Integrasi berkelanjutan dan pengiriman berkelanjutan membantu tim perangkat "
                "lunak merilis pembaruan lebih cepat dengan risiko kesalahan lebih rendah. "
                "Setiap perubahan kode pada repositori memicu pengujian otomatis, pemeriksaan "
                "kualitas, serta pembuatan container Docker agar lingkungan pengembangan dan "
                "produksi tetap konsisten."
            ),
        ),
        (
            "resume_kiki_ml.txt",
            (
                "Pembelajaran mesin terawasi memanfaatkan data berlabel untuk melatih model "
                "klasifikasi dan regresi. Evaluasi kinerja model sebaiknya menggunakan metrik "
                "yang relevan seperti precision, recall, F1-score, atau mean absolute error "
                "serta memisahkan data latih dan data uji untuk menghindari overfitting."
            ),
        ),
        (
            "catatan_lina_cloud.txt",
            (
                "Arsitektur cloud native menggabungkan layanan mikro, orkestrasi container, "
                "dan penskalaan otomatis agar aplikasi tetap tersedia saat beban trafik "
                "meningkat tajam. Observabilitas melalui logging terstruktur, metrik latency, "
                "dan distributed tracing memudahkan tim menemukan akar gangguan secara cepat."
            ),
        ),
    ]
