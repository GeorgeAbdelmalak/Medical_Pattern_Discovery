"""
Medical Pattern Discovery - Apriori Analysis
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

print("=" * 62)
print("  MEDICAL PATTERN DISCOVERY -- APRIORI ANALYSIS")
print("=" * 62)

# ── 1. Load ────────────────────────────────────────────────
print("\n[1/7] Loading dataset...")
df = pd.read_csv('Training.csv')
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df.columns = df.columns.str.strip()
df['prognosis'] = df['prognosis'].str.strip()
symptom_cols = [c for c in df.columns if c != 'prognosis']
print(f"      Records: {len(df):,} | Symptoms: {len(symptom_cols)} | Diseases: {df['prognosis'].nunique()}")

# ── 2. Transactions ────────────────────────────────────────
print("\n[2/7] Building transactions (symptoms only)...")
transactions = []
for _, row in df.iterrows():
    items = [col for col in symptom_cols if row[col] == 1]
    if items:
        transactions.append(items)
print(f"      Total: {len(transactions):,} | Avg length: {np.mean([len(t) for t in transactions]):.2f}")

# ── 3. Encode ─────────────────────────────────────────────
print("\n[3/7] Encoding...")
te = TransactionEncoder()
te_arr = te.fit_transform(transactions)
te_df = pd.DataFrame(te_arr, columns=te.columns_)
print(f"      Matrix: {te_df.shape}")

MIN_SUPPORT    = 0.05
MIN_CONFIDENCE = 0.30
MIN_LIFT       = 2.0

# ── 4. Apriori ────────────────────────────────────────────
print(f"\n[4/7] Running Apriori (support={MIN_SUPPORT})...")
frequent_itemsets = apriori(te_df, min_support=MIN_SUPPORT, use_colnames=True)
frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)
print(f"      Frequent itemsets: {len(frequent_itemsets):,}")
print(frequent_itemsets['length'].value_counts().sort_index().to_string())

# ── 5. Rules ──────────────────────────────────────────────
print(f"\n[5/7] Generating rules (confidence={MIN_CONFIDENCE})...")
rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=MIN_CONFIDENCE)
print(f"      Total rules: {len(rules):,}")

# ── 6. Map Rules -> Diseases ──────────────────────────────
print("\n[6/7] Mapping rules to diseases...")

symptom_matrix = df[symptom_cols].reset_index(drop=True)
prognosis_ser  = df['prognosis'].reset_index(drop=True)
disease_supports = (df['prognosis'].value_counts() / len(df)).to_dict()

def get_disease_stats(antecedents):
    mask = pd.Series([True] * len(df))
    for sym in antecedents:
        if sym in symptom_matrix.columns:
            mask = mask & (symptom_matrix[sym] == 1)
    
    subset = prognosis_ser[mask]
    if len(subset) == 0:
        return None, 0.0, 0.0, 0.0
    
    vc = subset.value_counts()
    top_disease = vc.index[0]
    confidence = vc.iloc[0] / len(subset)
    support = vc.iloc[0] / len(df)
    lift = confidence / disease_supports.get(top_disease, 1.0)
    
    return top_disease, confidence, support, lift

disease_rule_rows = []
seen_antecedents = set()

# Process frequent itemsets (often better diagnostic patterns)
for _, row in frequent_itemsets.iterrows():
    ant_key = row['itemsets']
    if ant_key in seen_antecedents: continue
    seen_antecedents.add(ant_key)
    
    disease, precision, support, lift = get_disease_stats(ant_key)
    # Only keep rules that meet the diagnostic precision AND the lift threshold
    if disease and precision >= MIN_CONFIDENCE and lift >= MIN_LIFT:
        disease_rule_rows.append({
            'antecedents'     : ant_key,
            'antecedents_str' : ', '.join(sorted(list(ant_key))),
            'disease'         : disease,
            'support'         : support,
            'confidence'      : precision,
            'lift'            : round(lift, 4),
            'len'             : len(ant_key)
        })

symptom_to_disease = pd.DataFrame(disease_rule_rows)

# Pruning redundant rules
if not symptom_to_disease.empty:
    symptom_to_disease = symptom_to_disease.sort_values(['len', 'confidence'], ascending=[True, False])
    pruned = []
    for i, row in symptom_to_disease.iterrows():
        is_redundant = False
        for p_row in pruned:
            if p_row['disease'] == row['disease'] and p_row['antecedents'].issubset(row['antecedents']):
                if p_row['confidence'] >= row['confidence'] - 0.01:
                    is_redundant = True
                    break
        if not is_redundant:
            pruned.append(row)
    symptom_to_disease = pd.DataFrame(pruned)

if symptom_to_disease.empty:
    symptom_to_disease = pd.DataFrame(columns=['antecedents_str','disease','support','confidence','lift'])
else:
    # Sort by Lift for the final CSV output
    symptom_to_disease = symptom_to_disease.sort_values('lift', ascending=False)

print(f"      Disease-diagnostic rules: {len(symptom_to_disease):,}")
print(f"      Unique diseases covered:  {symptom_to_disease['disease'].nunique() if not symptom_to_disease.empty else 0}")

# ── 7. Save CSVs & Plots ──────────────────────────────────
print("\n[7/7] Saving outputs...")

symptom_to_disease[['antecedents_str','disease','support','confidence','lift']]\
    .to_csv('apriori_rules.csv', index=False)
print("      apriori_rules.csv saved")

all_save = rules.copy()
all_save['antecedents_str'] = all_save['antecedents'].apply(lambda x: ', '.join(sorted(x)))
all_save['consequents_str'] = all_save['consequents'].apply(lambda x: ', '.join(sorted(x)))
avail = [c for c in ['antecedents_str','consequents_str','support','confidence','lift','leverage','conviction']
         if c in all_save.columns]
all_save[avail].to_csv('all_rules.csv', index=False)
print("      all_rules.csv saved")

# Plots
symptom_freq  = df[symptom_cols].sum().sort_values(ascending=False)
disease_counts = df['prognosis'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
top20 = symptom_freq.head(20)
axes[0].barh(top20.index[::-1], top20.values[::-1],
             color=plt.cm.plasma(np.linspace(0.2, 0.9, 20)))
axes[0].set_title('Top 20 Most Common Symptoms', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Frequency')
axes[1].barh(disease_counts.index[::-1], disease_counts.values[::-1],
             color=plt.cm.viridis(np.linspace(0.2, 0.9, len(disease_counts))))
axes[1].set_title('Disease Distribution', fontsize=13, fontweight='bold')
axes[1].tick_params(axis='y', labelsize=8); axes[1].set_xlabel('Count')
plt.tight_layout()
plt.savefig('symptom_disease_distribution.png', dpi=150, bbox_inches='tight')
plt.close(); print("      symptom_disease_distribution.png saved")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sc = axes[0].scatter(rules['support'], rules['confidence'],
                     c=rules['lift'], cmap='plasma', alpha=0.5, s=20)
plt.colorbar(sc, ax=axes[0], label='Lift')
axes[0].set(xlabel='Support', ylabel='Confidence',
            title='Support vs Confidence (colored by Lift)')
axes[1].hist(rules['lift'], bins=40, color='orchid', edgecolor='white', alpha=0.8)
axes[1].axvline(1.0, color='red', linestyle='--', label='Lift=1')
axes[1].set(xlabel='Lift', ylabel='Count', title='Lift Distribution')
axes[1].legend(); plt.tight_layout()
plt.savefig('support_confidence_lift.png', dpi=150, bbox_inches='tight')
plt.close(); print("      support_confidence_lift.png saved")

if len(symptom_to_disease) > 0:
    top_d = symptom_to_disease['disease'].value_counts().head(12).index.tolist()
    dm = symptom_to_disease[symptom_to_disease['disease'].isin(top_d)]\
        .groupby('disease')[['support','confidence','lift']].mean().round(3)
    if len(dm) > 0:
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(dm, annot=True, fmt='.3f', cmap='YlOrRd', linewidths=0.5, ax=ax)
        ax.set_title('Average Rule Metrics per Disease', fontsize=12, fontweight='bold')
        ax.set_ylabel('')
        plt.tight_layout(); plt.savefig('disease_metrics_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close(); print("      disease_metrics_heatmap.png saved")

top_symp = symptom_freq.head(15).index.tolist()
_comat   = df[top_symp].T.dot(df[top_symp])
_arr     = np.array(_comat.values, dtype=float)  # writable copy
np.fill_diagonal(_arr, 0)
cooccur  = pd.DataFrame(_arr, index=_comat.index, columns=_comat.columns)
fig, ax  = plt.subplots(figsize=(11, 9))
sns.heatmap(cooccur, mask=np.triu(np.ones_like(cooccur, dtype=bool)),
            annot=True, fmt='.0f', cmap='Blues', linewidths=0.5, ax=ax)
ax.set_title('Symptom Co-occurrence (Top 15)', fontsize=12, fontweight='bold')
plt.tight_layout(); plt.savefig('symptom_cooccurrence.png', dpi=150, bbox_inches='tight')
plt.close(); print("      symptom_cooccurrence.png saved")

# ── Summary ──────────────────────────────────────────────
print("\n" + "=" * 62)
print("  SUMMARY")
print("=" * 62)
print(f"  Records          : {len(df):,}")
print(f"  Symptoms         : {len(symptom_cols)}")
print(f"  Diseases         : {df['prognosis'].nunique()}")
print(f"  Min Support      : {MIN_SUPPORT}")
print(f"  Min Confidence   : {MIN_CONFIDENCE}")
print(f"  Frequent Itemsets: {len(frequent_itemsets):,}")
print(f"  Symptom Rules    : {len(rules):,}")
print(f"  Disease Rules    : {len(symptom_to_disease):,}")
print(f"  Diseases Covered : {symptom_to_disease['disease'].nunique()}")
print("=" * 62)

if len(symptom_to_disease) > 0:
    print("\n  TOP 10 RULES (by Confidence):")
    print("-" * 62)
    for i, (_, row) in enumerate(
        symptom_to_disease.nlargest(10, 'confidence').iterrows(), 1
    ):
        print(f"\n  {i:2}. Disease  : {row['disease']}")
        print(f"      Symptoms : {row['antecedents_str'][:70]}")
        print(f"      Sup={row['support']:.3f} | Conf={row['confidence']:.3f} | Lift={row['lift']:.2f}")

print("\nDone! Start the app with:  streamlit run app.py\n")
