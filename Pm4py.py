import pandas as pd
import numpy as np
import pm4py
import os
import sys
import matplotlib.pyplot as plt

# Import specifici per la valutazione delle performance
from pm4py.algo.evaluation.replay_fitness import algorithm as fitness_evaluator
from pm4py.algo.evaluation.precision import algorithm as precision_evaluator
from pm4py.algo.evaluation.generalization import algorithm as generalization_evaluator
from pm4py.algo.evaluation.simplicity import algorithm as simplicity_evaluator

# ============================================================
# CREAZIONE CARTELLE DI DESTINAZIONE
# ============================================================
# Crea le cartelle se non esistono già
os.makedirs("algorithmGraphs", exist_ok=True)
os.makedirs("metricsGraphs", exist_ok=True)

# ============================================================
# SETUP LOGGING
# ============================================================
LOG_FILE = "process_mining_log.txt"
class Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for f in self.files: f.write(obj); f.flush()
    def flush(self):
        for f in self.files: f.flush()

log_f = open(LOG_FILE, "w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, log_f)

print(f"=== ANALISI OTTIMIZZATA (7 CATEGORIE) CON METRICHE E ATTRIBUTI ===\n")

# ============================================================
# FASE 1 & 2: PRE-PROCESSING E CATEGORIZZAZIONE SMART
# ============================================================
df = pd.read_csv('ecommerce-dataset.csv', encoding='ISO-8859-1')
df = df.dropna(subset=['CustomerID', 'InvoiceDate', 'Description'])
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

def get_smart_category(desc):
    d = str(desc).upper()
    if 'BAG' in d or 'TOTE' in d: return 'BAGS'
    if any(k in d for k in ['BAKING', 'CAKE', 'TIN', 'LUNCH', 'BOX', 'KITCHEN', 'PANTRY']): return 'KITCHEN & DINING'
    if any(k in d for k in ['DECOR', 'ART', 'SIGN', 'BUNTING', 'CLOCK', 'FRAME', 'PHOTO']): return 'HOME DECOR'
    if any(k in d for k in ['LIGHT', 'CANDLE', 'LAMP', 'HOLDER']): return 'LIGHTING'
    if any(k in d for k in ['MUG', 'GLASS', 'CUP', 'BOTTLE', 'TEA', 'SAUCER']): return 'DRINKWARE'
    if any(k in d for k in ['CARD', 'PAPER', 'TOY', 'GAME', 'GIFT']): return 'STATIONERY & GIFTS'
    if 'CHRISTMAS' in d or 'XMAS' in d: return 'XMAS'
    return 'OTHER'

df['Category'] = df['Description'].apply(get_smart_category)

order_activity = df.groupby(['InvoiceNo', 'CustomerID', 'InvoiceDate'])['Category'].agg(
    lambda x: x.mode()[0] if not x.mode().empty else 'OTHER'
).reset_index()

order_activity = order_activity.rename(columns={'CustomerID': 'case:concept:name', 'Category': 'concept:name', 'InvoiceDate': 'time:timestamp'})
order_activity['case:concept:name'] = order_activity['case:concept:name'].astype(int).astype(str)

active_cases = order_activity['case:concept:name'].value_counts()[lambda x: x > 1].index
final_log = order_activity[order_activity['case:concept:name'].isin(active_cases)].sort_values(['case:concept:name', 'time:timestamp'])

# ============================================================
# FUNZIONI PER METRICHE E GRAFICI
# ============================================================
def get_metrics(log, net, im, fm):
    fit = fitness_evaluator.apply(log, net, im, fm, variant=fitness_evaluator.Variants.TOKEN_BASED)
    prec = precision_evaluator.apply(log, net, im, fm, variant=precision_evaluator.Variants.ETCONFORMANCE_TOKEN)
    gen = generalization_evaluator.apply(log, net, im, fm)
    simp = simplicity_evaluator.apply(net)
    
    return {
        "Fitness": fit['log_fitness'],
        "Precision": prec,
        "Generalization": gen,
        "Simplicity": simp
    }

def plot_metrics(m_dict, miner_name, filename):
    names = list(m_dict.keys())
    values = list(m_dict.values())
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values, color=['skyblue', 'salmon', 'lightgreen', 'orange'])
    plt.ylim(0, 1.1)
    plt.title(f"Metriche di Qualità: {miner_name}")
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.3f}", ha='center')
    
    # Salva nella cartella metricsGraphs
    plt.savefig(os.path.join("metricsGraphs", filename))
    plt.close()

# ============================================================
# FASE 4: PROCESS DISCOVERY E EVALUATION
# ============================================================

# 1. Alpha Miner
net_a, im_a, fm_a = pm4py.discover_petri_net_alpha(final_log)
pm4py.save_vis_petri_net(net_a, im_a, fm_a, os.path.join("algorithmGraphs", "1_alpha_miner.png"))
metrics_a = get_metrics(final_log, net_a, im_a, fm_a)
plot_metrics(metrics_a, "Alpha Miner", "metrics_alpha.png")

# 2. Heuristic Miner
heu_net = pm4py.discover_heuristics_net(final_log, dependency_threshold=0.5)
pm4py.save_vis_heuristics_net(heu_net, os.path.join("algorithmGraphs", "2_heuristic_miner.png"))
net_h, im_h, fm_h = pm4py.convert_to_petri_net(heu_net)
metrics_h = get_metrics(final_log, net_h, im_h, fm_h)
plot_metrics(metrics_h, "Heuristic Miner", "metrics_heuristic.png")

# 3. Inductive Miner
tree = pm4py.discover_process_tree_inductive(final_log)
net_i, im_i, fm_i = pm4py.convert_to_petri_net(tree)
pm4py.save_vis_petri_net(net_i, im_i, fm_i, os.path.join("algorithmGraphs", "3_inductive_miner_petri.png"))
metrics_i = get_metrics(final_log, net_i, im_i, fm_i)
plot_metrics(metrics_i, "Inductive Miner", "metrics_inductive.png")

# ============================================================
# FASE 5: REASONING E ANALISI ATTRIBUTI
# ============================================================
dfg = pm4py.discover_dfg(final_log)[0]
print("\n--- ANALISI DEI COMPORTAMENTI RILEVATI ---")
print(f"Volume 'OTHER' ridotto al: {len(final_log[final_log['concept:name']=='OTHER'])/len(final_log):.1%}")

print("\nPERCORSI DI ACQUISTO PIÙ FREQUENTI:")
sorted_dfg = sorted(dfg.items(), key=lambda x: x[1], reverse=True)
for (s, t), c in [x for x in sorted_dfg if x[0][0] != x[0][1]][:5]:
    print(f"   {s} -> {t}: {c} transazioni")

print("\nCATEGORIE CON MASSIMA FIDELIZZAZIONE (Loop):")
for (s, t), c in [x for x in sorted_dfg if x[0][0] == x[0][1]][:3]:
    print(f"   {s}: {c} acquisti ripetuti")

# --- ANALISI ATTRIBUTI ---
print("\n--- ANALISI ATTRIBUTI (CASE / EVENT) ---")
total_cases = final_log['case:concept:name'].nunique()
total_events = len(final_log)

print(f"Numero totale di casi: {total_cases}")
print(f"Numero totale di eventi: {total_events}\n")

print("CASE ATTRIBUTE: CustomerID")
print(f"We obtain {total_cases} cases and {total_events} events associated.")
print(f"This means the 'CustomerID' attribute concerns {total_cases} cases and affects {total_events} events.\n")

print("EVENT ATTRIBUTE: Category")
cases_with_category = final_log.groupby('case:concept:name')['concept:name'].nunique()
affected_cases = cases_with_category[cases_with_category > 0].count()
print(f"We obtain {affected_cases} cases and {total_events} events associated.")
print(f"This means the 'Category' attribute concerns {affected_cases} cases and affects {total_events} events.\n")

# --- PERFORMANCE DEGLI ALGORITMI (METRICHE) ---
print("--- PERFORMANCE DEGLI ALGORITMI (METRICHE) ---")
for name, m in [("Alpha Miner", metrics_a), ("Heuristic Miner", metrics_h), ("Inductive Miner", metrics_i)]:
    print(f"\n[{name.upper()}]")
    for k, v in m.items():
        print(f" - {k}: {v:.4f}")

sys.stdout = sys.__stdout__
log_f.close()