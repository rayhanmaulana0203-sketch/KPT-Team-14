"""
=============================================================================
APLIKASI UTAMA: app.py (Mirip.in - Cek Kemiripan Teks Tugas)
=============================================================================
Arsitektur & Stack:
1. Streamlit          : Antarmuka web interaktif (upload file, filter, grafik).
2. ProcessPoolExecutor: Komputasi paralel skor kemiripan semua pasangan
                        dokumen di banyak core CPU (materi KPT Pertemuan 2, 5).
3. Jaccard & Cosine   : Algoritma kemiripan kata sederhana sesuai skenario.
4. scikit-learn       : Framework tambahan DI LUAR SKENARIO untuk perhitungan
                        TF-IDF + Cosine Similarity (pembobotan kata penting).
5. Altair & Pandas    : Visualisasi grafik, heatmap, matriks, dan ekspor data.

Alur pengguna:
1. Pilih sumber dokumen: unggah 10-30 file .txt/.docx atau muat 12 dokumen demo.
2. Atur metode (Jaccard / Cosine / TF-IDF), jumlah worker paralel, dan ambang %.
3. Klik "Periksa Kemiripan" -> seluruh pasangan dihitung paralel di banyak core.
4. Tinjau hasil di 5 tab: Tabel, Grafik & Matriks, Detail Pasangan,
   Bukti Paralel & Benchmark, serta Ringkasan Dokumen.

Catatan penting Streamlit:
- Setiap kali pengguna klik tombol/mengubah filter, Streamlit menjalankan ulang
  skrip dari atas ke bawah. Karena itu hasil analisis disimpan di
  `st.session_state` agar tidak menghitung ulang ProcessPoolExecutor saat
  pengguna hanya memfilter tabel atau menggeser batas ambang (%).
=============================================================================
"""

import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from sample_data import get_demo_documents
from similarity import (
    SKLEARN_AVAILABLE,
    benchmark_serial_vs_parallel,
    compare_pair_detail,
    compute_all_pairs_detailed,
    deduplicate_filenames,
    extract_text,
    tokenize,
)


def inject_custom_css() -> None:
    """
    Menyuntikkan CSS ringan untuk merapikan hierarki visual, kartu hero,
    metrik, dan tampilan responsif di layar HP maupun desktop.
    """
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero-card {
            position: relative;
            isolation: isolate;
            overflow: hidden;
            background:
                radial-gradient(circle at 88% 18%, rgba(255,255,255,.15), transparent 25%),
                linear-gradient(120deg, #3730A3 0%, #4F46E5 50%, #0891B2 100%);
            min-height: 230px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding: 2rem 2.75rem;
            border-radius: 20px;
            color: #FFFFFF;
            margin: 0 0 1.25rem 0;
            box-shadow: 0 16px 34px -16px rgba(55, 48, 163, 0.45);
        }
        .hero-card::after {
            content: "";
            position: absolute;
            z-index: -1;
            width: 360px;
            height: 360px;
            top: -175px;
            right: -70px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 50%;
            box-shadow:
                0 0 0 24px rgba(255, 255, 255, 0.04),
                0 0 0 56px rgba(255, 255, 255, 0.035);
        }
        .hero-badge {
            display: inline-block;
            align-self: flex-start;
            background: rgba(255, 255, 255, 0.2);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: clamp(2rem, 4vw, 3.1rem);
            font-weight: 800;
            margin: 0 0 0.5rem 0;
            line-height: 1.1;
            letter-spacing: -0.025em;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            opacity: 0.94;
            margin: 0;
            max-width: 820px;
            line-height: 1.55;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            padding: 0.95rem 1.05rem;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .stButton > button[kind="primary"] {
            width: 100%;
            border-radius: 10px;
            font-weight: 600;
            min-height: 2.9rem;
        }
        @media (max-width: 640px) {
            .hero-card {
                min-height: 190px;
                padding: 1.5rem 1.2rem;
                border-radius: 16px;
            }
            .hero-card::after {
                width: 260px;
                height: 260px;
                right: -190px;
                top: -130px;
            }
            .hero-title {
                font-size: clamp(1.75rem, 8.5vw, 2.3rem);
            }
            .hero-subtitle {
                font-size: 0.92rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_similarity_matrix(df: pd.DataFrame, filenames: list[str]) -> pd.DataFrame:
    """
    Mengubah tabel pasangan (File 1, File 2, Kemiripan) menjadi bentuk matriks
    simetris (long-form) agar bisa digambar sebagai heatmap oleh Altair.
    """
    pair_scores: dict[tuple[str, str], float] = {}
    for _, row in df.iterrows():
        f1 = str(row["File 1"])
        f2 = str(row["File 2"])
        score = float(row["Kemiripan (%)"])
        pair_scores[(f1, f2)] = score
        pair_scores[(f2, f1)] = score

    rows = []
    for f1 in filenames:
        for f2 in filenames:
            # Dokumen terhadap dirinya sendiri selalu 100%
            score = 100.0 if f1 == f2 else pair_scores.get((f1, f2), 0.0)
            rows.append({"File A": f1, "File B": f2, "Kemiripan (%)": score})
    return pd.DataFrame(rows)


def build_markdown_report(
    df: pd.DataFrame,
    method_label: str,
    meta: dict[str, object],
    threshold: int,
    total_docs: int,
) -> str:
    """
    Membuat ringkasan laporan dalam format Markdown untuk diunduh pengguna.
    """
    high_df = df[df["Kemiripan (%)"] >= threshold]
    lines = [
        "# Laporan Pemeriksaan Kemiripan Dokumen (Mirip.in)",
        "",
        f"- **Metode**: {method_label}",
        f"- **Total Dokumen**: {total_docs}",
        f"- **Total Pasangan Diperiksa**: {len(df)}",
        f"- **Ambang Kemiripan Tinggi**: {threshold}%",
        f"- **Pasangan di Atas Ambang**: {len(high_df)}",
        f"- **Worker Diminta**: {meta.get('workers_requested')}",
        f"- **Proses Worker Unik (PID)**: {len(meta.get('unique_pids', []))} ({', '.join(str(p) for p in meta.get('unique_pids', []))})",
        f"- **Waktu Komputasi**: {float(meta.get('elapsed', 0.0)):.4f} detik",
        "",
        "## 10 Pasangan dengan Kemiripan Tertinggi",
        "",
        "| File 1 | File 2 | Kemiripan (%) | Status | Worker PID |",
        "| :--- | :--- | ---: | :--- | ---: |",
    ]
    for _, row in df.head(10).iterrows():
        lines.append(
            f"| {row['File 1']} | {row['File 2']} | {float(row['Kemiripan (%)']):.2f}% | "
            f"{row['Status']} | {row['Worker PID']} |"
        )
    return "\n".join(lines)


def main() -> None:
    """
    Titik masuk utama antarmuka Streamlit Mirip.in.
    """
    # Konfigurasi metadata halaman browser (harus menjadi panggilan st.* pertama)
    st.set_page_config(
        page_title="Mirip.in: Cek Kemiripan Teks Tugas",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    # -------------------------------------------------------------------------
    # BAGIAN 1: HEADER / HERO
    # Menjelaskan fungsi aplikasi dan stack KPT secara ringkas.
    # -------------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">KPT • PROCESSPOOLEXECUTOR • JACCARD, COSINE &amp; TF-IDF</div>
            <div class="hero-title">Mirip.in: Temukan dokumen yang paling mirip</div>
            <p class="hero-subtitle">
                Unggah 10 hingga 30 file .txt atau .docx (atau gunakan 12 dokumen demo),
                lalu hitung skor kemiripan seluruh pasangan dokumen secara paralel di banyak core CPU.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Deteksi jumlah core CPU logis yang tersedia di mesin/server
    cpu_count = os.cpu_count() or 2

    # -------------------------------------------------------------------------
    # BAGIAN 2: PENGATURAN ANALISIS
    # Pengguna memilih metode kemiripan, jumlah worker paralel, ambang batas,
    # serta fitur tambahan (stopwords Bahasa Indonesia & N-gram).
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("Pengaturan analisis")

        method_options = ["jaccard", "cosine"]
        if SKLEARN_AVAILABLE:
            method_options.append("tfidf")

        method_labels = {
            "jaccard": "Jaccard (kata unik)",
            "cosine": "Cosine (frekuensi kata)",
            "tfidf": "TF-IDF Cosine (scikit-learn)",
        }

        col_method, col_workers, col_threshold = st.columns(3)
        with col_method:
            method = st.selectbox(
                "Metode perhitungan",
                options=method_options,
                format_func=lambda m: method_labels[m],
                help=(
                    "Jaccard membandingkan himpunan kata unik. Cosine menghitung frekuensi kata. "
                    "TF-IDF (framework scikit-learn) memberi bobot lebih tinggi pada kata jarang."
                ),
            )
        with col_workers:
            max_workers = st.slider(
                "Proses paralel (worker)",
                min_value=1,
                max_value=cpu_count,
                value=cpu_count,
                help=f"Jumlah proses OS paralel di ProcessPoolExecutor. Core terdeteksi: {cpu_count}.",
            )
        with col_threshold:
            threshold = st.slider(
                "Tandai kemiripan mulai dari (%)",
                min_value=0,
                max_value=100,
                value=50,
                help="Pasangan dengan skor >= nilai ini diberi status Tinggi.",
            )

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            remove_stopwords = st.checkbox(
                "Hapus stopwords Bahasa Indonesia",
                value=False,
                help="Menyaring kata umum seperti 'dan', 'di', 'yang', 'untuk' agar skor fokus pada kata kunci.",
            )
        with opt_col2:
            ngram_size = st.radio(
                "Ukuran token (N-gram)",
                options=[1, 2],
                format_func=lambda n: "1-gram (kata tunggal)" if n == 1 else "2-gram (frasa 2 kata)",
                horizontal=True,
                help="2-gram mendeteksi kesamaan frasa berurutan, bukan hanya kata yang berdiri sendiri.",
            )

    # -------------------------------------------------------------------------
    # BAGIAN 3: SUMBER DOKUMEN (Upload File vs Demo 12 Dokumen)
    # -------------------------------------------------------------------------
    st.subheader("Pilih sumber dokumen")
    source_mode = st.radio(
        "Sumber file",
        options=["upload", "demo"],
        format_func=lambda x: (
            "Unggah file .txt / .docx (10-30 disarankan)"
            if x == "upload"
            else "Gunakan 12 dokumen demo (siap presentasi)"
        ),
        horizontal=True,
        label_visibility="collapsed",
    )

    uploaded_files = None
    ready_documents: list[tuple[str, str]] = []
    input_signature: tuple = ()

    with st.container(border=True):
        if source_mode == "upload":
            uploaded_files = st.file_uploader(
                "Pilih file tugas (.txt atau .docx)",
                type=["txt", "docx"],
                accept_multiple_files=True,
                help="Unggah minimal 2 file valid. Untuk skenario tugas, disarankan 10 hingga 30 file.",
            )
            total_selected = len(uploaded_files) if uploaded_files else 0
            total_pairs_preview = total_selected * (total_selected - 1) // 2

            st.progress(min(total_selected / 30, 1.0))
            st.caption(f"{total_selected} dari 30 file rekomendasi dipilih ({total_pairs_preview} pasangan unik)")

            if uploaded_files and total_selected < 2:
                st.warning("Tambahkan minimal 1 file lagi agar dapat dibandingkan.")
            elif uploaded_files and (total_selected < 10 or total_selected > 30):
                st.info(
                    f"{total_selected} file dipilih. Skenario menyarankan 10-30 file, "
                    "tetapi pemeriksaan tetap dapat dilanjutkan dengan minimal 2 file."
                )
            elif uploaded_files:
                st.success(f"{total_selected} file siap diperiksa dalam {total_pairs_preview} pasangan.")

            input_signature = (
                "upload",
                tuple((f.file_id, f.name, f.size) for f in uploaded_files or []),
            )
        else:
            demo_docs = get_demo_documents()
            ready_documents = demo_docs
            total_demo = len(demo_docs)
            total_pairs_demo = total_demo * (total_demo - 1) // 2
            st.success(
                f"{total_demo} dokumen demo siap dianalisis ({total_pairs_demo} pasangan unik). "
                "Termasuk 1 kelompok salinan/parafrase tinggi, 1 kelompok mirip sedang, dan 7 dokumen unik."
            )
            with st.expander("Lihat daftar 12 dokumen demo"):
                st.write(", ".join(name for name, _ in demo_docs))
            input_signature = ("demo", tuple(name for name, _ in demo_docs))

    # Tombol utama sesuai skenario: "Periksa Kemiripan"
    can_run = (source_mode == "demo") or (uploaded_files is not None and len(uploaded_files) >= 2)
    check_clicked = st.button(
        "Periksa Kemiripan",
        type="primary",
        disabled=not can_run,
        help="Menjalankan ProcessPoolExecutor untuk menghitung kemiripan semua pasangan dokumen secara paralel.",
    )

    # Kunci cache hasil analisis di session_state: jika konfigurasi komputasi berubah,
    # hasil lama dibersihkan agar UI tidak menampilkan data yang tidak cocok.
    # Catatan: `threshold` sengaja TIDAK dimasukkan agar pengguna bisa menggeser batas
    # kemiripan secara instan tanpa perlu menghitung ulang multiprocessing.
    analysis_key = (
        input_signature,
        method,
        max_workers,
        remove_stopwords,
        ngram_size,
    )
    if st.session_state.get("analysis_key") != analysis_key:
        st.session_state.pop("analysis", None)
        st.session_state.pop("benchmark", None)

    # -------------------------------------------------------------------------
    # BAGIAN 4: EKSEKUSI PEMBACAAN FILE & KOMPUTASI PARALEL
    # -------------------------------------------------------------------------
    if check_clicked:
        documents: list[tuple[str, str]] = []
        errors: list[str] = []

        with st.spinner("Membaca dan menyiapkan teks dokumen..."):
            if source_mode == "upload" and uploaded_files:
                for f in uploaded_files:
                    try:
                        text = extract_text(f.name, f.getvalue())
                        documents.append((f.name, text))
                    except Exception as exc:
                        errors.append(f"{f.name}: {exc}")
            else:
                documents = list(ready_documents)

        for err in errors:
            st.error(err)

        if len(documents) < 2:
            st.error("Minimal 2 file valid diperlukan untuk melakukan pemeriksaan kemiripan.")
            return

        # Tangani nama file duplikat agar aman di tabel, heatmap, dan detail pasangan
        documents = deduplicate_filenames(documents)

        # Hitung statistik ringkas tiap dokumen
        doc_stats: list[dict[str, object]] = []
        for name, text in documents:
            tokens = tokenize(text, remove_stopwords=remove_stopwords, ngram_size=ngram_size)
            doc_stats.append(
                {
                    "Nama File": name,
                    "Total Token": len(tokens),
                    "Token Unik": len(set(tokens)),
                    "Jumlah Karakter": len(text),
                }
            )

        total_pairs = len(documents) * (len(documents) - 1) // 2
        with st.spinner(
            f"Menghitung {total_pairs} pasangan secara paralel dengan {max_workers} worker..."
        ):
            try:
                results, meta = compute_all_pairs_detailed(
                    documents=documents,
                    method=method,
                    max_workers=max_workers,
                    remove_stopwords=remove_stopwords,
                    ngram_size=ngram_size,
                )
            except Exception as exc:
                st.error(f"Gagal menjalankan perhitungan paralel: {exc}")
                return

        # Simpan seluruh hasil & dokumen ke session_state
        st.session_state["analysis_key"] = analysis_key
        st.session_state["analysis"] = {
            "results": results,
            "meta": meta,
            "documents": documents,
            "doc_stats": doc_stats,
            "filenames": [name for name, _ in documents],
        }

    # -------------------------------------------------------------------------
    # BAGIAN 5: TAMPILAN HASIL ANALISIS
    # -------------------------------------------------------------------------
    analysis = st.session_state.get("analysis")
    if not analysis or st.session_state.get("analysis_key") != analysis_key:
        st.caption("Pilih dokumen lalu klik **Periksa Kemiripan** untuk melihat hasil analisis.")
        return

    meta = analysis["meta"]
    df = pd.DataFrame(analysis["results"])
    df["Status"] = df["Kemiripan (%)"].apply(
        lambda score: "Tinggi" if score >= threshold else "Aman"
    )

    high_count = int((df["Kemiripan (%)"] >= threshold).sum())
    max_sim = float(df["Kemiripan (%)"].max()) if not df.empty else 0.0
    unique_pids = meta.get("unique_pids", [])

    st.divider()
    st.subheader("Hasil pemeriksaan")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Dokumen", len(analysis["filenames"]))
    m2.metric("Pasangan", len(df))
    m3.metric("Skor tertinggi", f"{max_sim:.2f}%")
    m4.metric("Status tinggi", high_count)
    m5.metric("Worker PID unik", len(unique_pids))
    m6.metric("Waktu proses", f"{float(meta['elapsed']):.4f} dtk")

    st.caption(
        f"Metode: {method_labels[method]} | "
        f"Worker diminta: {meta['workers_requested']} | "
        f"Main PID: {meta['main_pid']} | "
        f"Chunksize: {meta['chunksize']}"
    )

    tab_table, tab_charts, tab_detail, tab_parallel, tab_docs = st.tabs(
        [
            "Tabel pasangan",
            "Grafik & matriks",
            "Detail pasangan",
            "Bukti paralel & benchmark",
            "Ringkasan dokumen",
        ]
    )

    # ---- TAB 1: TABEL PASANGAN & EKSPOR ----
    with tab_table:
        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            search_query = st.text_input(
                "Cari nama dokumen",
                placeholder="Ketik sebagian nama file...",
            ).strip()
        with f_col2:
            status_filter = st.selectbox(
                "Filter status",
                options=["Semua", "Tinggi", "Aman"],
            )

        filtered_df = df.copy()
        if search_query:
            match_1 = filtered_df["File 1"].str.contains(search_query, case=False, regex=False)
            match_2 = filtered_df["File 2"].str.contains(search_query, case=False, regex=False)
            filtered_df = filtered_df[match_1 | match_2]
        if status_filter != "Semua":
            filtered_df = filtered_df[filtered_df["Status"] == status_filter]

        if filtered_df.empty:
            st.info("Tidak ada pasangan yang cocok dengan pencarian atau filter ini.")
        else:
            st.dataframe(
                filtered_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Kemiripan (%)": st.column_config.ProgressColumn(
                        "Kemiripan (%)",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100,
                    ),
                },
            )

        # Tombol ekspor multi-format: CSV, JSON, dan Laporan Markdown
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                label="Unduh CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name=f"hasil_kemiripan_{method}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="Unduh JSON",
                data=json.dumps(filtered_df.to_dict(orient="records"), indent=2).encode("utf-8"),
                file_name=f"hasil_kemiripan_{method}.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl3:
            md_report = build_markdown_report(
                df=df,
                method_label=method_labels[method],
                meta=meta,
                threshold=threshold,
                total_docs=len(analysis["filenames"]),
            )
            st.download_button(
                label="Unduh Laporan (.md)",
                data=md_report.encode("utf-8"),
                file_name=f"laporan_kemiripan_{method}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # ---- TAB 2: GRAFIK & MATRIKS ----
    with tab_charts:
        top_n = df.head(10).copy()
        top_n["Pasangan"] = top_n["File 1"] + "  |  " + top_n["File 2"]

        st.subheader("10 pasangan dengan kemiripan tertinggi")
        bar_chart = (
            alt.Chart(top_n)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("Kemiripan (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Pasangan:N", sort="-x", title=""),
                color=alt.condition(
                    alt.datum["Kemiripan (%)"] >= threshold,
                    alt.value("#DC2626"),
                    alt.value("#4F46E5"),
                ),
                tooltip=["File 1", "File 2", "Kemiripan (%)", "Status", "Worker PID"],
            )
            .properties(height=max(240, len(top_n) * 34))
        )
        st.altair_chart(bar_chart, use_container_width=True)

        st.subheader("Matriks kemiripan antar dokumen")
        matrix_df = build_similarity_matrix(df, analysis["filenames"])
        heatmap = (
            alt.Chart(matrix_df)
            .mark_rect()
            .encode(
                x=alt.X("File A:N", title=""),
                y=alt.Y("File B:N", title=""),
                color=alt.Color(
                    "Kemiripan (%):Q",
                    scale=alt.Scale(scheme="blues", domain=[0, 100]),
                ),
                tooltip=["File A", "File B", "Kemiripan (%)"],
            )
            .properties(height=max(320, len(analysis["filenames"]) * 28))
        )
        st.altair_chart(heatmap, use_container_width=True)

    # ---- TAB 3: DETAIL PASANGAN (PERBANDINGAN 3 METODE + KATA SAMA) ----
    with tab_detail:
        st.subheader("Inspeksi mendalam satu pasangan dokumen")
        pair_options = list(range(len(df)))
        selected_idx = st.selectbox(
            "Pilih pasangan file",
            options=pair_options,
            format_func=lambda i: (
                f"{df.iloc[i]['File 1']} vs {df.iloc[i]['File 2']} "
                f"({float(df.iloc[i]['Kemiripan (%)']):.2f}%)"
            ),
        )

        selected_row = df.iloc[selected_idx]
        name_a = str(selected_row["File 1"])
        name_b = str(selected_row["File 2"])
        doc_map = dict(analysis["documents"])

        detail = compare_pair_detail(
            name_a=name_a,
            text_a=doc_map[name_a],
            name_b=name_b,
            text_b=doc_map[name_b],
            remove_stopwords=remove_stopwords,
            ngram_size=ngram_size,
        )

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Skor Jaccard", f"{detail['jaccard']:.2f}%")
        d2.metric("Skor Cosine", f"{detail['cosine']:.2f}%")
        d3.metric(
            "Skor TF-IDF",
            f"{detail['tfidf']:.2f}%" if detail["tfidf"] is not None else "N/A",
        )
        d4.metric("Kata / frasa sama", detail["shared_count"])

        st.caption(
            f"Token unik {name_a}: {detail['unique_a']} | Token unik {name_b}: {detail['unique_b']}"
        )

        if detail["shared_rows"]:
            st.dataframe(
                pd.DataFrame(detail["shared_rows"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Tidak ada kata atau frasa yang sama pada pengaturan token saat ini.")

    # ---- TAB 4: BUKTI MULTIPROCESSING & BENCHMARK SERIAL VS PARALEL ----
    with tab_parallel:
        st.subheader("Bukti eksekusi paralel (ProcessPoolExecutor)")
        st.write(
            "Setiap pasangan dokumen dikirim ke pool proses terpisah. Daftar Process ID (PID) "
            "di bawah ini menunjukkan proses sistem operasi nyata yang mengerjakan perhitungan, "
            f"berbeda dari Main PID proses web Streamlit (`{meta['main_pid']}`)."
        )

        pid_counts = meta.get("pid_counts", {})
        if pid_counts:
            pid_df = pd.DataFrame(
                [
                    {"Worker PID": f"PID {pid}", "Jumlah Pasangan": count}
                    for pid, count in pid_counts.items()
                ]
            )
            pid_chart = (
                alt.Chart(pid_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#0891B2")
                .encode(
                    x=alt.X("Worker PID:N", title="Proses OS (PID)"),
                    y=alt.Y("Jumlah Pasangan:Q", title="Pasangan yang dihitung"),
                    tooltip=["Worker PID", "Jumlah Pasangan"],
                )
                .properties(height=260)
            )
            st.altair_chart(pid_chart, use_container_width=True)
            st.dataframe(pid_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Benchmark: Serial (1 proses) vs Paralel (ProcessPoolExecutor)")
        st.caption(
            "Membandingkan waktu eksekusi langsung pada dokumen yang sedang dimuat. "
            "Untuk jumlah file kecil, waktu paralel kadang lebih lambat karena overhead "
            "pembuatan proses baru (IPC overhead / Amdahl's Law)."
        )

        if st.button("Jalankan Benchmark Serial vs Paralel", type="secondary"):
            with st.spinner("Mengukur waktu eksekusi Serial dan Paralel..."):
                bench = benchmark_serial_vs_parallel(
                    documents=analysis["documents"],
                    method=method,
                    max_workers=max_workers,
                    remove_stopwords=remove_stopwords,
                    ngram_size=ngram_size,
                )
                st.session_state["benchmark"] = bench

        bench = st.session_state.get("benchmark")
        if bench:
            b1, b2, b3 = st.columns(3)
            b1.metric("Waktu Serial (1 proses)", f"{bench['serial_time']:.4f} dtk")
            b2.metric(f"Waktu Paralel ({bench['workers']} worker)", f"{bench['parallel_time']:.4f} dtk")
            b3.metric("Speedup (Serial / Paralel)", f"{bench['speedup']:.2f}x")

            bench_df = pd.DataFrame(
                [
                    {"Mode": "Serial (1 proses)", "Waktu (detik)": bench["serial_time"]},
                    {"Mode": f"Paralel ({bench['workers']} worker)", "Waktu (detik)": bench["parallel_time"]},
                ]
            )
            bench_chart = (
                alt.Chart(bench_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Waktu (detik):Q", title="Waktu Eksekusi (detik)"),
                    y=alt.Y("Mode:N", title=""),
                    color=alt.Color(
                        "Mode:N",
                        scale=alt.Scale(range=["#64748B", "#4F46E5"]),
                        legend=None,
                    ),
                    tooltip=["Mode", "Waktu (detik)"],
                )
                .properties(height=150)
            )
            st.altair_chart(bench_chart, use_container_width=True)

    # ---- TAB 5: RINGKASAN DOKUMEN ----
    with tab_docs:
        st.subheader("Statistik setiap dokumen")
        st.dataframe(
            pd.DataFrame(analysis["doc_stats"]),
            use_container_width=True,
            hide_index=True,
        )


# Guard wajib di Windows agar child process dari ProcessPoolExecutor tidak
# menjalankan ulang `main()` saat modul di-import lewat metode "spawn".
if __name__ == "__main__":
    main()
