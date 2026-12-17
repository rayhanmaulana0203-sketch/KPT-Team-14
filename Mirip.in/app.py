import os
import time

import altair as alt
import pandas as pd
import streamlit as st

from similarity import compute_all_pairs, extract_text, tokenize


def inject_custom_css() -> None:
    """Apply clean modern styling on top of the Streamlit theme."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1440px;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
        }
        .hero-card {
            position: relative;
            isolation: isolate;
            overflow: hidden;
            background:
                radial-gradient(circle at 88% 18%, rgba(255,255,255,.15), transparent 25%),
                linear-gradient(120deg, #3730A3 0%, #4F46E5 50%, #0891B2 100%);
            padding: 2rem 2.25rem;
            border-radius: 20px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 16px 36px -12px rgba(55, 48, 163, 0.4);
        }
        .hero-card::after {
            content: "";
            position: absolute;
            z-index: -1;
            width: 340px;
            height: 340px;
            top: -150px;
            right: -80px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 50%;
            box-shadow:
                0 0 0 24px rgba(255, 255, 255, 0.04),
                0 0 0 56px rgba(255, 255, 255, 0.035);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.2);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: clamp(2rem, 3.2vw, 2.6rem);
            font-weight: 700;
            margin: 0 0 0.55rem 0;
            line-height: 1.2;
            letter-spacing: -0.025em;
        }
        .hero-subtitle {
            font-size: 1rem;
            opacity: 0.92;
            margin: 0;
            max-width: 760px;
            line-height: 1.65;
        }
        @media (max-width: 640px) {
            .hero-card {
                padding: 1.5rem;
                border-radius: 16px;
            }
            .hero-card::after {
                right: -230px;
            }
            .hero-badge {
                font-size: 0.7rem;
            }
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            padding: 1rem 1.15rem;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .stButton > button[kind="primary"] {
            width: 100%;
            border-radius: 10px;
            font-weight: 600;
            min-height: 2.8rem;
        }
        [data-testid="stToolbar"] {
            display: none !important;
        }
        .stAppDeployButton,
        [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_similarity_matrix(df: pd.DataFrame, filenames: list[str]) -> pd.DataFrame:
    """Build a symmetric long-form DataFrame for Altair heatmap visualization."""
    pair_scores: dict[tuple[str, str], float] = {}
    for _, row in df.iterrows():
        f1, f2, score = str(row["File 1"]), str(row["File 2"]), float(row["Kemiripan (%)"])
        pair_scores[(f1, f2)] = score
        pair_scores[(f2, f1)] = score

    rows = []
    for f1 in filenames:
        for f2 in filenames:
            score = 100.0 if f1 == f2 else pair_scores.get((f1, f2), 0.0)
            rows.append({"File A": f1, "File B": f2, "Kemiripan (%)": score})
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(
        page_title="Mirip.in — Cek Kemiripan Teks Tugas",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">ANALISIS TEKS • JACCARD + COSINE</div>
            <div class="hero-title">Temukan dokumen yang paling mirip</div>
            <p class="hero-subtitle">
                Bandingkan dokumen tugas dalam beberapa langkah. Unggah file .txt atau .docx,
                lalu lihat persentase kemiripan kata untuk setiap pasangan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cpu_count = os.cpu_count() or 2

    with st.container(border=True):
        st.subheader("Pengaturan analisis")
        method_col, workers_col, threshold_col = st.columns(3)
        with method_col:
            method = st.selectbox(
                "Metode perhitungan",
                options=["jaccard", "cosine"],
                format_func=lambda m: "Jaccard — kata unik" if m == "jaccard" else "Cosine — frekuensi kata",
                help="Jaccard membandingkan kata unik. Cosine juga mempertimbangkan jumlah kemunculan kata.",
            )
        with workers_col:
            max_workers = st.slider(
                "Proses paralel (worker)",
                min_value=1,
                max_value=cpu_count,
                value=cpu_count,
                help="Jumlah proses CPU yang menghitung pasangan dokumen secara bersamaan.",
            )
        with threshold_col:
            threshold = st.slider(
                "Tandai kemiripan mulai dari (%)",
                min_value=0,
                max_value=100,
                value=50,
                help="Pasangan yang mencapai nilai ini akan diberi status kemiripan tinggi.",
            )
        st.caption("Jaccard cocok untuk melihat irisan kata yang berbeda. Cosine ikut menghitung frekuensi kemunculan kata.")

    step_columns = st.columns(3)
    steps = [
        ("upload_file", "1. Unggah dokumen", "Pilih file .txt atau .docx."),
        ("tune", "2. Atur analisis", "Pilih metode, jumlah proses, dan batas kemiripan."),
        ("fact_check", "3. Tinjau hasil", "Bandingkan skor, lalu unduh tabel."),
    ]
    for column, (icon, title, description) in zip(step_columns, steps):
        with column:
            with st.container(border=True):
                st.markdown(f"#### :material/{icon}: {title}")
                st.caption(description)

    st.subheader("Mulai pemeriksaan")
    st.caption("Minimal 2 file valid. Untuk tugas, 10–30 file disarankan.")
    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "Pilih file tugas",
            type=["txt", "docx"],
            accept_multiple_files=True,
            help="Format yang didukung: TXT dan DOCX. Maksimal ukuran per file mengikuti batas aplikasi.",
        )

        total_files = len(uploaded_files) if uploaded_files else 0
        total_pairs = total_files * (total_files - 1) // 2
        metric_files, metric_pairs, metric_formats = st.columns(3)
        metric_files.metric("Dokumen dipilih", total_files)
        metric_pairs.metric("Pasangan yang dibandingkan", total_pairs)
        metric_formats.metric("Format didukung", "TXT · DOCX")
        st.progress(min(total_files / 30, 1.0))
        st.caption(f"{total_files} dari 30 file rekomendasi dipilih")

    if uploaded_files and total_files < 2:
        st.warning("Tambahkan setidaknya satu file lagi untuk memulai perbandingan.")
    elif uploaded_files and (total_files < 10 or total_files > 30):
        st.info(
            f"{total_files} file dipilih. Jumlah 10–30 file disarankan, "
            "tetapi Anda tetap dapat melanjutkan dengan minimal 2 file."
        )
    elif uploaded_files:
        st.success(f"{total_files} file siap dibandingkan dalam {total_pairs} pasangan.")

    check_clicked = st.button(
        "Bandingkan dokumen",
        type="primary",
        disabled=not uploaded_files or len(uploaded_files) < 2,
        help="Hitung skor untuk setiap pasangan file yang dipilih.",
    )

    analysis_key = (
        tuple((f.file_id, f.name, f.size) for f in uploaded_files or []),
        method,
        max_workers,
    )
    if st.session_state.get("analysis_key") != analysis_key:
        st.session_state.pop("analysis", None)

    if check_clicked and uploaded_files:
        documents: list[tuple[str, str]] = []
        doc_stats: list[dict[str, object]] = []
        errors: list[str] = []

        with st.spinner("Membaca isi dokumen..."):
            for f in uploaded_files:
                try:
                    text = extract_text(f.name, f.getvalue())
                    tokens = tokenize(text)
                    documents.append((f.name, text))
                    doc_stats.append(
                        {
                            "Nama File": f.name,
                            "Total Kata": len(tokens),
                            "Kata Unik": len(set(tokens)),
                        }
                    )
                except Exception as exc:
                    errors.append(f"{f.name}: {exc}")

        for error in errors:
            st.error(error)

        if len(documents) < 2:
            st.error("Minimal 2 file valid diperlukan untuk perbandingan.")
            return

        start_time = time.perf_counter()
        with st.spinner(f"Menghitung {len(documents) * (len(documents) - 1) // 2} pasangan secara paralel..."):
            results = compute_all_pairs(
                documents,
                method=method,
                max_workers=max_workers,
            )
        elapsed = time.perf_counter() - start_time

        st.session_state["analysis_key"] = analysis_key
        st.session_state["analysis"] = {
            "results": results,
            "doc_stats": doc_stats,
            "filenames": [name for name, _ in documents],
            "elapsed": elapsed,
        }

    analysis = st.session_state.get("analysis")
    if analysis and st.session_state.get("analysis_key") == analysis_key:
        df = pd.DataFrame(analysis["results"])
        df["Status"] = df["Kemiripan (%)"].apply(
            lambda score: "⚠️ Tinggi" if score >= threshold else "✅ Aman"
        )

        high_count = int((df["Kemiripan (%)"] >= threshold).sum())
        max_sim = float(df["Kemiripan (%)"].max()) if not df.empty else 0.0
        st.subheader("Hasil pemeriksaan")
        st.caption("Skor tertinggi ditampilkan lebih dahulu. Gunakan pencarian atau filter untuk meninjau pasangan tertentu.")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Dokumen dianalisis", len(analysis["filenames"]))
        col2.metric("Pasangan diperiksa", len(df))
        col3.metric("Skor tertinggi", f"{max_sim:.2f}%")
        col4.metric("Di atas ambang", high_count)
        st.caption(
            f"Metode {method.title()} · {max_workers} worker · selesai dalam {analysis['elapsed']:.3f} detik."
        )

        tab_table, tab_charts, tab_docs = st.tabs(
            ["Tabel pasangan", "Grafik & matriks", "Ringkasan dokumen"]
        )

        with tab_table:
            filter_col1, filter_col2 = st.columns([2, 1])
            with filter_col1:
                search_query = st.text_input(
                    "Cari nama dokumen",
                    placeholder="Ketik nama file...",
                ).strip()
            with filter_col2:
                status_filter = st.selectbox(
                    "Filter status",
                    options=["Semua", "⚠️ Tinggi", "✅ Aman"],
                )

            filtered_df = df.copy()
            if search_query:
                file_1_matches = filtered_df["File 1"].str.contains(
                    search_query, case=False, regex=False
                )
                file_2_matches = filtered_df["File 2"].str.contains(
                    search_query, case=False, regex=False
                )
                filtered_df = filtered_df[file_1_matches | file_2_matches]
            if status_filter != "Semua":
                filtered_df = filtered_df[filtered_df["Status"] == status_filter]

            if filtered_df.empty:
                st.info("Tidak ada pasangan yang cocok dengan pencarian atau filter ini.")
            else:
                st.dataframe(
                    filtered_df,
                    width="stretch",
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

            st.download_button(
                label="Unduh tabel sebagai CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name=f"hasil_kemiripan_{method}.csv",
                mime="text/csv",
            )

        with tab_charts:
            top_n = df.head(10).copy()
            top_n["Pasangan"] = top_n["File 1"] + " ↔ " + top_n["File 2"]

            st.subheader("10 pasangan dengan skor tertinggi")
            bar_chart = (
                alt.Chart(top_n)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Kemiripan (%):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Pasangan:N", sort="-x", title=""),
                    color=alt.condition(
                        alt.datum["Kemiripan (%)"] >= threshold,
                        alt.value("#EF4444"),
                        alt.value("#4F46E5"),
                    ),
                    tooltip=["File 1", "File 2", "Kemiripan (%)", "Status"],
                )
                .properties(height=max(220, len(top_n) * 34))
            )
            st.altair_chart(bar_chart, width="stretch")

            st.subheader("Matriks kemiripan")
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
            st.altair_chart(heatmap, width="stretch")

        with tab_docs:
            st.subheader("Statistik dokumen")
            st.dataframe(
                pd.DataFrame(analysis["doc_stats"]),
                width="stretch",
                hide_index=True,
            )


if __name__ == "__main__":
    main()
