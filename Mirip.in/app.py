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
        .hero-card {
            background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 100%);
            padding: 1.75rem 2rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.25);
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
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            opacity: 0.92;
            margin: 0;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            padding: 1rem 1.15rem;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.4rem;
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
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">⚡ Parallel Processing • ProcessPoolExecutor</div>
            <div class="hero-title">Mirip.in — Cek Kemiripan Teks Tugas</div>
            <p class="hero-subtitle">
                Upload 10–30 file <b>.txt</b> atau <b>.docx</b>, lalu periksa kemiripan kata
                antar seluruh pasangan dokumen secara paralel di banyak core CPU.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cpu_count = os.cpu_count() or 2

    with st.sidebar:
        st.header("⚙️ Pengaturan")
        method = st.selectbox(
            "Metode Kemiripan",
            options=["jaccard", "cosine"],
            format_func=lambda m: "Jaccard Similarity" if m == "jaccard" else "Cosine Similarity",
        )
        max_workers = st.slider(
            "Jumlah Worker (Core CPU)",
            min_value=1,
            max_value=cpu_count,
            value=cpu_count,
        )
        threshold = st.slider(
            "Ambang Batas Kemiripan (%)",
            min_value=0,
            max_value=100,
            value=50,
            help="Pasangan dengan kemiripan >= ambang batas akan ditandai ⚠️ Tinggi.",
        )
        st.divider()
        st.caption(
            "**Tips:**\n"
            "- **Jaccard** cocok untuk melihat irisan kata unik.\n"
            "- **Cosine** mempertimbangkan frekuensi kemunculan kata."
        )

    uploaded_files = st.file_uploader(
        "Upload file tugas (.txt / .docx)",
        type=["txt", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        total_files = len(uploaded_files)
        if total_files < 2:
            st.warning("Upload minimal 2 file untuk membandingkan kemiripan.")
        elif total_files < 10 or total_files > 30:
            st.info(
                f"Terunggah **{total_files} file**. Skenario yang disarankan adalah 10–30 file, "
                "namun Anda tetap dapat melanjutkan pemeriksaan."
            )
        else:
            st.success(f"Terunggah **{total_files} file** — siap diperiksa.")

    check_clicked = st.button(
        "🔍 Periksa Kemiripan",
        type="primary",
        disabled=not uploaded_files or len(uploaded_files) < 2,
    )

    if check_clicked and uploaded_files:
        documents: list[tuple[str, str]] = []
        doc_stats: list[dict[str, object]] = []
        errors: list[str] = []

        with st.spinner("Membaca isi file..."):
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

        if errors:
            for err in errors:
                st.error(err)

        if len(documents) < 2:
            st.error("Minimal 2 file valid diperlukan untuk perbandingan.")
            return

        start_time = time.perf_counter()
        with st.spinner(f"Menghitung kemiripan paralel dengan {max_workers} worker..."):
            results = compute_all_pairs(
                documents,
                method=method,
                max_workers=max_workers,
            )
        elapsed = time.perf_counter() - start_time

        df = pd.DataFrame(results)
        df["Status"] = df["Kemiripan (%)"].apply(
            lambda x: "⚠️ Tinggi" if x >= threshold else "✅ Aman"
        )

        high_count = int((df["Kemiripan (%)"] >= threshold).sum())
        max_sim = float(df["Kemiripan (%)"].max()) if not df.empty else 0.0

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Jumlah File", len(documents))
        col2.metric("Total Pasangan", len(df))
        col3.metric("Kemiripan Tertinggi", f"{max_sim:.2f}%")
        col4.metric("Pasangan ≥ Batas", high_count)
        col5.metric("Waktu Proses", f"{elapsed:.3f} dtk")

        tab_table, tab_charts, tab_docs = st.tabs(
            ["📋 Tabel Pasangan", "📊 Grafik & Matriks", "📄 Ringkasan File"]
        )

        with tab_table:
            filter_col1, filter_col2 = st.columns([2, 1])
            with filter_col1:
                search_query = st.text_input(
                    "Cari nama file",
                    placeholder="Ketik sebagian nama file...",
                ).strip().lower()
            with filter_col2:
                status_filter = st.selectbox(
                    "Filter Status",
                    options=["Semua", "⚠️ Tinggi", "✅ Aman"],
                )

            filtered_df = df.copy()
            if search_query:
                filtered_df = filtered_df[
                    filtered_df["File 1"].str.lower().str.contains(search_query)
                    | filtered_df["File 2"].str.lower().str.contains(search_query)
                ]
            if status_filter != "Semua":
                filtered_df = filtered_df[filtered_df["Status"] == status_filter]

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

            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Unduh Hasil (CSV)",
                data=csv_data,
                file_name=f"hasil_kemiripan_{method}.csv",
                mime="text/csv",
            )

        with tab_charts:
            top_n = df.head(10).copy()
            top_n["Pasangan"] = top_n["File 1"] + " ↔ " + top_n["File 2"]

            st.subheader("Top 10 Pasangan Paling Mirip")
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
            st.altair_chart(bar_chart, use_container_width=True)

            st.subheader("Matriks Kemiripan Antar Dokumen")
            filenames = [name for name, _ in documents]
            matrix_df = build_similarity_matrix(df, filenames)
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
                .properties(height=max(320, len(filenames) * 28))
            )
            st.altair_chart(heatmap, use_container_width=True)

        with tab_docs:
            st.subheader("Statistik Dokumen yang Diunggah")
            st.dataframe(
                pd.DataFrame(doc_stats),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
