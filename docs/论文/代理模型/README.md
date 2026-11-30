# 代理模型论文库

整理日期：2026-10-29。共16篇原论文或作者预印本，按方法分为五类。保存版本、发表身份和项目适用范围见[完整目录](代理模型论文目录_20261029.csv)。

## 建议阅读顺序

TabICLv2 → TabPFN3.5与Nature版TabPFNv2 → 微调与推理适配 → 不确定性基准 → RNA表示/特征。树模型原论文用于已有方法的引用与复现说明。论文的通用基准结果不替代当前FMN/MMGBSA实测。

## 文献与本地原文

| 论文 | 发表载体及版本 | 本地PDF |
|---|---|---|
| [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://proceedings.mlr.press/v267/qu25d.html) | Proceedings of the 42nd International Conference on Machine Learning, PMLR 267:50817–50847；ICML 2025正式会议版，PMLR qu25d；本地31页。对应arXiv:2502.05564当前v2，2025-05-24，未以预印本替换本地正式版。 | [PDF](<01_表格基础模型_20261029/TabICL_ICML2025_PMLR267.pdf>) |
| [TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model](https://proceedings.mlr.press/v306/qu26a.html) | Proceedings of the 43rd International Conference on Machine Learning, PMLR 306:102477–102555；ICML 2026正式会议版，PMLR qu26a；本地79页。另有arXiv:2602.11139v2，2026-09-16，作者说明增加Appendix L实验及少量修正；未将两个版本声称为逐字相同。 | [PDF](<01_表格基础模型_20261029/TabICLv2_ICML2026_PMLR306.pdf>) |
| [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | Nature 637:319–326；Nature出版社正式开放获取PDF，本地23页，包含正文及扩展材料；正文引用页码为319–326。 | [PDF](<01_表格基础模型_20261029/TabPFN_v2_Nature2025.pdf>) |
| [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895v2) | arXiv / Prior Labs technical report；arXiv:2609.17895v2，2026-09-22；本地33页；截至检索日期arXiv显示的最新版本。 | [PDF](<01_表格基础模型_20261029/TabPFN_3_5_arXiv2609_17895v2.pdf>) |
| [Interpretable RNA Foundation Model from Unannotated Data for Highly Accurate RNA Structure and Function Predictions](https://arxiv.org/abs/2204.00300v5) | arXiv:2204.00300；arXiv v5, 2022-08-08 | [PDF](<02_RNA表示与特征_20261029/RNA01_RNA-FM_2022_arXiv-v5.pdf>) |
| [ERNIE-RNA: an RNA language model with structure-enhanced representations](https://www.nature.com/articles/s41467-025-64972-0) | Nature Communications 16, 10076；出版社正式版（Version of Record） | [PDF](<02_RNA表示与特征_20261029/RNA02_ERNIE-RNA_2025_NatureCommunications.pdf>) |
| [RiNALMo: general-purpose RNA language models can generalize well on structure prediction tasks](https://www.nature.com/articles/s41467-025-60872-5) | Nature Communications 16, 5671；出版社正式版（Version of Record） | [PDF](<02_RNA表示与特征_20261029/RNA03_RiNALMo_2025_NatureCommunications.pdf>) |
| [iFeatureOmega: an integrative platform for engineering, visualization and analysis of features from molecular sequences, structural and ligand data sets](https://doi.org/10.1093/nar/gkac351) | Nucleic Acids Research 50(W1), W434–W447；PMC收录正式版HTML全文；PDF原件尚未取得 | [官方全文HTML](<02_RNA表示与特征_20261029/RNA04_iFeatureOmega_2022_NAR_官方全文.html>) |
| [Fast Differentiable Sorting and Ranking](https://proceedings.mlr.press/v119/blondel20a.html) | Proceedings of the 37th International Conference on Machine Learning, PMLR 119:950-959；Official PMLR 2020 conference main-paper PDF; separate supplementary PDF is not included. | [PDF](<03_排序适配与不确定性_20261029/ADAPT01_Blondel_2020_Fast_Differentiable_Sorting_and_Ranking.pdf>) |
| [Benchmarking uncertainty quantification for protein engineering](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012639) | PLOS Computational Biology 21(1):e1012639；Official PLOS published article PDF; the separate S1 Appendix is not included. | [PDF](<03_排序适配与不确定性_20261029/ADAPT02_Greenman_2025_Benchmarking_Uncertainty_Protein_Engineering.pdf>) |
| [Retrieval & Fine-Tuning for In-Context Tabular Models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c40daf14d7a6469e65116507c21faeb7-Abstract-Conference.html) | Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Main Conference Track；Official NeurIPS 2024 conference PDF including appendices; original LoCalPFN paper. | [PDF](<03_排序适配与不确定性_20261029/ADAPT03_Thomas_2024_LoCalPFN_Retrieval_and_Fine_Tuning.pdf>) |
| [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) | KDD 2016；arXiv v3, 2016-06-10 | [PDF](<04_树模型基础_20261029/2016_XGBoost_Chen_Guestrin_arxiv_v3.pdf>) |
| [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) | NIPS 2017；正式会议版本 | [PDF](<04_树模型基础_20261029/2017_LightGBM_Ke_NIPS.pdf>) |
| [CatBoost: unbiased boosting with categorical features](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html) | NeurIPS 2018；正式会议版本 | [PDF](<04_树模型基础_20261029/2018_CatBoost_Prokhorenkova_NeurIPS.pdf>) |
| [On Finetuning Tabular Foundation Models](https://arxiv.org/abs/2506.08982) | arXiv:2506.08982；v2, 2025-06-11 | [PDF](<05_微调与推理适配_20261029/2025_On_Finetuning_Tabular_Foundation_Models_v2.pdf>) |
| [Test-Time Compute for Tabular Foundation Models: Mechanisms, Gains, and Limits](https://arxiv.org/abs/2610.12005) | arXiv:2610.12005；v1, 2026-10-08 | [PDF](<05_微调与推理适配_20261029/2026_Test_Time_Compute_Tabular_Foundation_Models_v1.pdf>) |

## 期刊与会议等级口径

ICML与NeurIPS按[CCF人工智能目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)登记A类会议；会议等级不写成SCI分区。期刊记录正式名称、DOI和发表状态，未取得指定年度官方JCR/中科院分区证据的字段保留未核验。预印本不继承相关旧模型论文的期刊身份。

官方文献来源及PDF页数、题名核验记录在[独立证据目录](../../../reports/one_shot_1000_research_20261029/)。PDF核验确认原件身份和可读性；不表示所有论文逐页精读。研究结论的阅读范围单独说明。