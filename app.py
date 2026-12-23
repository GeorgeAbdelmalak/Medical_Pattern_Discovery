import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# ─── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="Medical Pattern Discovery",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.hero-card {
    background: linear-gradient(135deg, #1a1f35 0%, #0d2140 50%, #1a0d35 100%);
    border-radius: 20px; padding: 40px; margin-bottom: 30px;
    border: 1px solid rgba(100,160,255,0.15);
    box-shadow: 0 8px 40px rgba(0,0,0,0.5);
}
.hero-title {
    font-size: 2.8rem; font-weight: 800;
    background: linear-gradient(90deg, #64a0ff, #a855f7, #ec4899);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.hero-sub { color: #94a3b8; font-size: 1.1rem; }
.metric-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border-radius: 16px; padding: 24px 20px;
    border: 1px solid rgba(100,160,255,0.12); text-align: center;
}
.metric-num {
    font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.metric-label { color: #94a3b8; font-size: 0.85rem; margin-top: 4px; }
.rule-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border-radius: 12px; padding: 16px 20px;
    border-left: 4px solid #60a5fa; margin-bottom: 12px;
    border-top: 1px solid rgba(255,255,255,0.05);
}
.rule-disease { color: #a78bfa; font-weight: 700; font-size: 1.05rem; }
.rule-symptoms { color: #94a3b8; font-size: 0.85rem; margin-top: 4px; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 20px;
         font-size: 0.78rem; font-weight: 600; margin-left: 6px; }
.badge-blue   { background: rgba(96,165,250,0.15); color: #60a5fa; }
.badge-purple { background: rgba(167,139,250,0.15); color: #a78bfa; }
.badge-pink   { background: rgba(236,72,153,0.15);  color: #ec4899; }
.section-title {
    font-size: 1.5rem; font-weight: 700; color: #e2e8f0;
    margin: 30px 0 15px; padding-bottom: 8px;
    border-bottom: 2px solid rgba(96,165,250,0.3);
}
.stButton>button {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    color: white; font-weight: 600; border: none;
    border-radius: 10px; padding: 10px 28px;
}
.sidebar-info {
    background: rgba(96,165,250,0.08); border-radius: 10px;
    padding: 12px 15px; margin-top: 15px;
    border: 1px solid rgba(96,165,250,0.15);
    color: #94a3b8; font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)


# ─── Data & Apriori ───────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('Training.csv')
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df.columns = df.columns.str.strip()
    df['prognosis'] = df['prognosis'].str.strip()
    return df


@st.cache_data
def run_apriori(min_support, min_confidence, min_lift):
    df = load_data()
    symptom_cols = [c for c in df.columns if c != 'prognosis']
    total_records = len(df)
    
    # Pre-calculate disease supports for Lift calculation
    disease_supports = (df['prognosis'].value_counts() / total_records).to_dict()

    # Build symptom-only transactions
    transactions = []
    for _, row in df.iterrows():
        items = [col for col in symptom_cols if row[col] == 1]
        if items:
            transactions.append(items)

    te = TransactionEncoder()
    te_arr = te.fit_transform(transactions)
    te_df = pd.DataFrame(te_arr, columns=te.columns_)

    # Use apriori for association rule mining
    frequent_itemsets = apriori(te_df, min_support=min_support, use_colnames=True)
    if frequent_itemsets.empty:
        cols = ['antecedents', 'antecedents_str', 'disease', 'support', 'confidence', 'lift', 'len']
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(columns=cols)
    
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)

    # We use association_rules for symptom-to-symptom patterns
    rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=min_confidence)

    # Map patterns -> diseases
    symptom_matrix = df[symptom_cols].copy()
    prognosis_col  = df['prognosis'].copy()

    def get_disease_stats(antecedents):
        mask = pd.Series([True] * len(df), index=df.index)
        for sym in antecedents:
            if sym in symptom_matrix.columns:
                mask = mask & (symptom_matrix[sym] == 1)
        
        subset = prognosis_col[mask]
        if len(subset) == 0:
            return None, 0.0, 0.0, 0.0
        
        vc = subset.value_counts()
        top_disease = vc.index[0]
        confidence = vc.iloc[0] / len(subset)
        support = vc.iloc[0] / total_records
        lift = confidence / disease_supports.get(top_disease, 1.0)
        
        return top_disease, confidence, support, lift

    rows = []
    seen_antecedents = set()
    
    # Process frequent itemsets to find best disease mappings
    for _, row in frequent_itemsets.iterrows():
        ant = row['itemsets']
        if ant in seen_antecedents: continue
        seen_antecedents.add(ant)
        
        disease, conf, sup, lift = get_disease_stats(ant)
        # Apply BOTH confidence and lift thresholds for medical relevance
        if disease and conf >= min_confidence and lift >= min_lift:
            rows.append({
                'antecedents'     : ant,
                'antecedents_str' : ', '.join(sorted(list(ant))),
                'disease'         : disease,
                'support'         : round(sup, 4),
                'confidence'      : round(conf, 4),
                'lift'            : round(lift, 4),
                'len'             : len(ant)
            })

    s2d = pd.DataFrame(rows)
    
    # Pruning redundant rules
    if not s2d.empty:
        s2d = s2d.sort_values(['len', 'confidence'], ascending=[True, False])
        pruned_rows = []
        for i, row in s2d.iterrows():
            is_redundant = False
            for p_row in pruned_rows:
                if p_row['disease'] == row['disease'] and p_row['antecedents'].issubset(row['antecedents']):
                    if p_row['confidence'] >= row['confidence'] - 0.01:
                        is_redundant = True
                        break
            if not is_redundant:
                pruned_rows.append(row)
        s2d = pd.DataFrame(pruned_rows)

    if s2d.empty:
        s2d = pd.DataFrame(columns=['antecedents', 'antecedents_str', 'disease', 'support', 'confidence', 'lift'])
        
    return frequent_itemsets, rules, s2d


# ─── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Apriori Parameters")
    min_support    = st.slider("Minimum Support",    0.01, 0.3,  0.05, 0.01)
    min_confidence = st.slider("Minimum Confidence", 0.1,  1.0,  0.30, 0.05)
    min_lift       = st.slider("Minimum Lift",       1.0,  10.0, 2.0,  0.5)
    top_n          = st.slider("Top N Rules",        5,    50,   20,   5)

    st.markdown("---")
    st.markdown("## 🔎 Disease Filter")
    df_raw = load_data()
    all_diseases = sorted(df_raw['prognosis'].unique().tolist())
    selected_disease = st.selectbox("Select Disease", ["All"] + all_diseases)

    st.markdown("---")
    run_btn = st.button("🚀 Run Apriori", use_container_width=True)

    st.markdown("""
    <div class='sidebar-info'>
    <b>How it works:</b><br>
    Apriori finds frequent symptom patterns and generates
    diagnostic rules by checking which disease dominates
    each symptom combination.<br><br>
    <b>Metrics:</b><br>
    • <b>Support</b>: Pattern frequency<br>
    • <b>Confidence</b>: Diagnostic accuracy<br>
    • <b>Lift > 1</b>: Positive correlation
    </div>""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────
st.markdown("""
<div class='hero-card'>
  <div class='hero-title'>🏥 Medical Pattern Discovery</div>
  <div class='hero-sub'>
    Discover hidden symptom–disease relationships using the
    <strong>Apriori Association Rule Mining</strong> algorithm.
    Explore frequent symptom patterns, generate diagnostic rules,
    and visualize medical insights interactively.
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Tabs ────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset Overview",
    "⚗️ Apriori Results",
    "📋 Rules Explorer",
    "🔬 Disease Deep Dive",
    "📈 Visualizations"
])


# ══════════════════════════════════════════════════════════
# TAB 1 — Dataset Overview
# ══════════════════════════════════════════════════════════
with tab1:
    df = load_data()
    symptom_cols = [c for c in df.columns if c != 'prognosis']
    symptom_freq = df[symptom_cols].sum().sort_values(ascending=False)
    disease_counts = df['prognosis'].value_counts()

    st.markdown("<div class='section-title'>📂 Dataset Summary</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    for col, num, label in zip(
        [c1, c2, c3, c4],
        [len(df), len(symptom_cols), df['prognosis'].nunique(), int(df[symptom_cols].sum().sum())],
        ["Total Records", "Symptoms", "Diseases", "Total Symptom Occurrences"]
    ):
        col.markdown(f"""<div class='metric-card'>
          <div class='metric-num'>{num:,}</div>
          <div class='metric-label'>{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>📋 Sample Data</div>", unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)

    col_l, col_r = st.columns(2)
    def dark_fig(w=8, h=7):
        fig, ax = plt.subplots(figsize=(w, h))
        fig.patch.set_facecolor('#0f1117')
        ax.set_facecolor('#0f1117')
        ax.tick_params(colors='#94a3b8', labelsize=8)
        ax.spines[:].set_color('#1e293b')
        return fig, ax

    with col_l:
        st.markdown("<div class='section-title'>🦠 Disease Distribution</div>", unsafe_allow_html=True)
        fig, ax = dark_fig()
        colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(disease_counts)))
        ax.barh(disease_counts.index[::-1], disease_counts.values[::-1], color=colors)
        ax.set_xlabel('Count', color='#94a3b8')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with col_r:
        st.markdown("<div class='section-title'>💊 Top 20 Symptoms</div>", unsafe_allow_html=True)
        fig, ax = dark_fig()
        top20 = symptom_freq.head(20)
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, 20))
        ax.barh(top20.index[::-1], top20.values[::-1], color=colors)
        ax.set_xlabel('Frequency', color='#94a3b8')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()


# ══════════════════════════════════════════════════════════
# TAB 2 — Apriori Results
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-title'>⚗️ Apriori Results</div>", unsafe_allow_html=True)

    if run_btn or 'rules_ready' not in st.session_state:
        with st.spinner("🔄 Running Apriori — this takes ~30 seconds..."):
            fi, rules_all, s2d = run_apriori(min_support, min_confidence, min_lift)
            st.session_state.update({'fi': fi, 'rules_all': rules_all, 's2d': s2d, 'rules_ready': True})
        st.success(f"✅ Done! Found {len(rules_all):,} rules and {len(s2d):,} disease-diagnostic rules.")

    if 'rules_ready' in st.session_state:
        fi, rules_all, s2d = st.session_state['fi'], st.session_state['rules_all'], st.session_state['s2d']

        c1, c2, c3, c4 = st.columns(4)
        avg_conf = s2d['confidence'].mean() if not s2d.empty else 0
        for col, (num, label) in zip([c1,c2,c3,c4], [
            (len(fi), "Frequent Itemsets"),
            (len(rules_all), "Total Rules"),
            (len(s2d), "Disease Rules"),
            (f"{avg_conf:.2f}", "Avg Conf (Disease)"),
        ]):
            col.markdown(f"""<div class='metric-card'>
              <div class='metric-num'>{num}</div>
              <div class='metric-label'>{label}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-title'>Frequent Itemsets by Size</div>", unsafe_allow_html=True)
        size_dist = fi['length'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 3))
        fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1e293b')
        palette = ['#60a5fa','#a78bfa','#ec4899','#34d399','#fb923c','#f59e0b','#818cf8']
        ax.bar(size_dist.index.astype(str), size_dist.values,
               color=palette[:len(size_dist)])
        ax.set_xlabel('Itemset Size', color='#94a3b8')
        ax.set_ylabel('Count', color='#94a3b8')
        ax.set_title('Frequent Itemsets by Size', color='#e2e8f0', fontsize=12, fontweight='bold')
        ax.tick_params(colors='#94a3b8')
        ax.spines[:].set_color('#1e293b')
        for i, v in enumerate(size_dist.values):
            ax.text(i, v + 0.5, str(v), ha='center', color='#94a3b8', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

        st.markdown("<div class='section-title'>Rule Metrics Summary</div>", unsafe_allow_html=True)
        st.dataframe(
            rules_all[['support','confidence','lift']].describe().round(4),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════
# TAB 3 — Rules Explorer
# ══════════════════════════════════════════════════════════
with tab3:
    if 'rules_ready' not in st.session_state:
        st.info("⚠️ Click **Run Apriori** in the sidebar first.")
    else:
        s2d = st.session_state['s2d']
        st.markdown("<div class='section-title'>📋 Symptom → Disease Rules</div>", unsafe_allow_html=True)

        filtered = s2d.copy()
        
        # Ensure columns exist to avoid KeyError if s2d was empty
        required_cols = ['disease', 'lift', 'confidence', 'support', 'antecedents_str']
        for col in required_cols:
            if col not in filtered.columns:
                filtered[col] = None

        if selected_disease != "All":
            filtered = filtered[filtered['disease'] == selected_disease]
        
        if not filtered.empty:
            filtered = filtered[filtered['lift'] >= min_lift]
            filtered = filtered.nlargest(top_n, 'confidence')

        if len(filtered) == 0:
            st.warning("No rules match the current filters. Try lowering Support, Confidence, or Lift thresholds.")
        else:
            st.markdown(f"**Showing {len(filtered)} rules** — sorted by Confidence ↓")
            for _, row in filtered.iterrows():
                st.markdown(f"""
                <div class='rule-card'>
                  <div class='rule-disease'>
                    🏷️ {row['disease']}
                    <span class='badge badge-blue'>Sup: {row['support']:.3f}</span>
                    <span class='badge badge-purple'>Conf: {row['confidence']:.3f}</span>
                    <span class='badge badge-pink'>Lift: {row['lift']:.2f}</span>
                  </div>
                  <div class='rule-symptoms'>💊 {row['antecedents_str']}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-title'>⬇️ Export Rules</div>", unsafe_allow_html=True)
        if len(filtered) > 0:
            csv = filtered[['antecedents_str','disease','support','confidence','lift']].to_csv(index=False)
            st.download_button("📥 Download Filtered Rules (CSV)", csv,
                               "filtered_rules.csv", "text/csv", use_container_width=True)


# ══════════════════════════════════════════════════════════
# TAB 4 — Disease Deep Dive
# ══════════════════════════════════════════════════════════
with tab4:
    if 'rules_ready' not in st.session_state:
        st.info("⚠️ Click **Run Apriori** in the sidebar first.")
    else:
        s2d = st.session_state['s2d']
        st.markdown("<div class='section-title'>🔬 Disease Deep Dive</div>", unsafe_allow_html=True)

        if len(s2d) == 0:
            st.warning("No disease rules found. Try lowering the thresholds.")
        else:
            available_diseases = sorted(s2d['disease'].unique())
            disease_choice = st.selectbox("Select a Disease", available_diseases)
            d_rules = s2d[s2d['disease'] == disease_choice].sort_values('confidence', ascending=False)

            c1, c2, c3 = st.columns(3)
            c1.metric("Rules Found", len(d_rules))
            c2.metric("Best Confidence", f"{d_rules['confidence'].max():.3f}" if len(d_rules) else "—")
            c3.metric("Best Lift", f"{d_rules['lift'].max():.2f}" if len(d_rules) else "—")

            st.markdown(f"**Top rules for: {disease_choice}**")
            for _, row in d_rules.head(10).iterrows():
                st.markdown(f"""
                <div class='rule-card'>
                  <div class='rule-symptoms'>💊 {row['antecedents_str']}</div>
                  <div style='margin-top:8px;'>
                    <span class='badge badge-blue'>Support: {row['support']:.3f}</span>
                    <span class='badge badge-purple'>Confidence: {row['confidence']:.3f}</span>
                    <span class='badge badge-pink'>Lift: {row['lift']:.2f}</span>
                  </div>
                </div>""", unsafe_allow_html=True)

            # ── Symptom Checker ──
            st.markdown("<div class='section-title'>🩺 Symptom Checker</div>", unsafe_allow_html=True)
            st.write("Select your symptoms and see if they match any rule for this disease:")
            df_sc = load_data()
            symp_list = sorted([c for c in df_sc.columns if c != 'prognosis'])
            selected_symptoms = st.multiselect("Your Symptoms", symp_list)

            if selected_symptoms:
                sel_set = frozenset(selected_symptoms)
                if 'antecedents' in d_rules.columns:
                    matches = d_rules[d_rules['antecedents'].apply(lambda x: x.issubset(sel_set))]
                else:
                    # Fallback: string matching
                    sel_str = set(selected_symptoms)
                    matches = d_rules[d_rules['antecedents_str'].apply(
                        lambda s: all(sym in sel_str for sym in s.split(', '))
                    )]
                if len(matches) > 0:
                    st.success(f"✅ {len(matches)} matching rule(s) found for **{disease_choice}**!")
                    for _, row in matches.head(5).iterrows():
                        st.markdown(f"- **Matched:** `{row['antecedents_str']}` → Confidence: **{row['confidence']:.1%}**, Lift: **{row['lift']:.2f}**")
                else:
                    st.warning("No matching rules found for selected symptoms.")


# ══════════════════════════════════════════════════════════
# TAB 5 — Visualizations
# ══════════════════════════════════════════════════════════
with tab5:
    if 'rules_ready' not in st.session_state:
        st.info("⚠️ Click **Run Apriori** in the sidebar first.")
    else:
        rules_all = st.session_state['rules_all']
        s2d       = st.session_state['s2d']
        df        = load_data()
        symptom_cols = [c for c in df.columns if c != 'prognosis']
        symptom_freq = df[symptom_cols].sum().sort_values(ascending=False)

        def dk(w=10, h=5):
            fig, ax = plt.subplots(figsize=(w, h))
            fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1e293b')
            ax.tick_params(colors='#94a3b8'); ax.spines[:].set_color('#334155')
            return fig, ax

        # Plot 1: Support vs Confidence
        st.markdown("<div class='section-title'>📍 Support vs Confidence (colored by Lift)</div>", unsafe_allow_html=True)
        fig, ax = dk(10, 5)
        sc = ax.scatter(rules_all['support'], rules_all['confidence'],
                        c=rules_all['lift'], cmap='plasma', alpha=0.45, s=15)
        cb = plt.colorbar(sc, ax=ax); cb.ax.tick_params(colors='#94a3b8')
        cb.set_label('Lift', color='#94a3b8')
        ax.set_xlabel('Support', color='#94a3b8'); ax.set_ylabel('Confidence', color='#94a3b8')
        ax.set_title('Support vs Confidence', color='#e2e8f0', fontsize=13, fontweight='bold')
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("<div class='section-title'>📊 Confidence Distribution (Disease Rules)</div>", unsafe_allow_html=True)
            if not s2d.empty:
                fig, ax = dk(6, 4)
                ax.hist(s2d['confidence'], bins=20, color='#60a5fa', edgecolor='#1e293b', alpha=0.85)
                ax.set_xlabel('Confidence', color='#94a3b8'); ax.set_ylabel('Count', color='#94a3b8')
                ax.set_title('Disease Rule Confidence', color='#e2e8f0', fontsize=12, fontweight='bold')
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            else:
                st.info("No disease rules to show distribution.")

        with col_r:
            st.markdown("<div class='section-title'>🏷️ Disease Rule Counts</div>", unsafe_allow_html=True)
            if not s2d.empty:
                drc = s2d['disease'].value_counts().head(12)
                fig, ax = dk(6, 4)
                colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(drc)))
                ax.barh(drc.index[::-1], drc.values[::-1], color=colors)
                ax.set_xlabel('Rule Count', color='#94a3b8')
                ax.set_title('Rules per Disease', color='#e2e8f0', fontsize=12, fontweight='bold')
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            else:
                st.info("No disease rules to display.")

        # Plot 3: Symptom co-occurrence
        st.markdown("<div class='section-title'>🔗 Symptom Co-occurrence Heatmap</div>", unsafe_allow_html=True)
        top_symp = symptom_freq.head(15).index.tolist()
        _comat   = df[top_symp].T.dot(df[top_symp])
        _arr     = np.array(_comat.values, dtype=float)
        np.fill_diagonal(_arr, 0)
        cooccur  = pd.DataFrame(_arr, index=_comat.index, columns=_comat.columns)
        mask_tri = np.triu(np.ones_like(cooccur, dtype=bool))
        fig, ax  = plt.subplots(figsize=(12, 8))
        fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1e293b')
        sns.heatmap(cooccur, mask=mask_tri, annot=True, fmt='.0f', cmap='Blues',
                    linewidths=0.5, ax=ax, linecolor='#0f1117',
                    cbar_kws={'label': 'Co-occurrence'})
        ax.set_title('Symptom Co-occurrence (Top 15)', color='#e2e8f0', fontsize=13, fontweight='bold')
        ax.tick_params(colors='#94a3b8', labelsize=8)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

        # Plot 4: Avg metrics heatmap
        if len(s2d) > 0:
            st.markdown("<div class='section-title'>📐 Avg Metrics per Disease</div>", unsafe_allow_html=True)
            top_d = s2d['disease'].value_counts().head(12).index.tolist()
            dm = s2d[s2d['disease'].isin(top_d)]\
                .groupby('disease')[['support','confidence','lift']].mean().round(3)
            if len(dm) > 0:
                fig, ax = plt.subplots(figsize=(8, 6))
                fig.patch.set_facecolor('#0f1117')
                sns.heatmap(dm, annot=True, fmt='.3f', cmap='YlOrRd',
                            linewidths=0.5, ax=ax, linecolor='#0f1117')
                ax.set_title('Avg Metrics per Disease', color='#e2e8f0', fontsize=12, fontweight='bold')
                ax.tick_params(colors='#94a3b8', labelsize=9)
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

        st.markdown("""
        <div style='text-align:center;color:#64748b;font-size:0.85rem;padding:20px 0'>
          🏥 Medical Pattern Discovery | Apriori Algorithm | Data Mining Project
        </div>""", unsafe_allow_html=True)
