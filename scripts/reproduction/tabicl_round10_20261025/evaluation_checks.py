"""Synthetic checks for ties, rank fusion, multiplicity and paired costs."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import rankdata
from scripts.reproduction.tabicl_round10_20261025.common import metrics,save_json
from scripts.reproduction.tabicl_round10_20261025.statistics import paired,median_cost_ratio

y=np.arange(20,dtype=float);indices=np.arange(20)
result=metrics(y,y,indices)
assert abs(result["spearman"]-1)<1e-12 and result["top10_recall"]==1 and result["best10_regret"]==0
constant=metrics(y,np.zeros(20),indices)
assert constant["spearman"]==0 and constant["top10_recall"]==1
members=[y,y[::-1],np.repeat(np.arange(10),2)]
fusion=sum(rankdata(value)/20 for value in members)/3
assert "mae" not in metrics(y,fusion,indices,False)
assert paired(np.ones(30),np.zeros(30))["ci_low"]==1
assert paired(np.zeros(30),np.zeros(30))["ties"]==30
assert median_cost_ratio([1,100,100],[1,2,100])==1
assert np.median([1,100,100])/np.median([1,2,100])!=1
save_json(ROOT/"reports/tabicl_round10_20261025/execution/evaluation_checks.json",
    {"status":"PASS","checks":["original_truth_and_canonical_ties","constant_prediction_spearman_zero",
     "rank_fusion_no_energy_error","paired_bootstrap_975_two_comparisons","median_of_paired_cost_ratios"],
     "real_gbsa_values_used":False})
print("PASS synthetic evaluation contracts")
