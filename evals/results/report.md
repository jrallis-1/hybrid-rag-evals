### MRR@10 by question class

| retriever | lookup | paraphrase | keyword | reverse | comparison | overall | hit@5 | p50 ms |
|---|---|---|---|---|---|---|---|---|
| `lexical` | 0.804 | 0.544 | 0.875 | 0.395 | 0.750 | **0.674** | 0.867 | 12 |
| `vector` | 0.917 | 0.854 | 0.861 | 0.778 | 0.958 | **0.874** | 0.967 | 15 |
| `vector-no-header` | 0.799 | 0.854 | 0.850 | 0.722 | 0.896 | **0.824** | 0.967 | 16 |
| `hybrid` | 0.875 | 0.819 | 0.861 | 0.769 | 0.938 | **0.852** | 0.967 | 27 |
| `hybrid+rerank` | 1.000 | 0.917 | 1.000 | 0.792 | 0.958 | **0.933** | 0.983 | 1844 |

### Hit@5 by question class

| retriever | lookup | paraphrase | keyword | reverse | comparison | overall | hit@5 | p50 ms |
|---|---|---|---|---|---|---|---|---|
| `lexical` | 0.917 | 0.833 | 0.917 | 0.667 | 1.000 | **0.867** | 0.867 | 12 |
| `vector` | 1.000 | 1.000 | 0.917 | 0.917 | 1.000 | **0.967** | 0.967 | 15 |
| `vector-no-header` | 1.000 | 1.000 | 0.917 | 0.917 | 1.000 | **0.967** | 0.967 | 16 |
| `hybrid` | 1.000 | 1.000 | 0.917 | 0.917 | 1.000 | **0.967** | 0.967 | 27 |
| `hybrid+rerank` | 1.000 | 1.000 | 1.000 | 0.917 | 1.000 | **0.983** | 0.983 | 1844 |

### Is the difference real?

Difference in overall mrr@10 vs `vector` (95% paired bootstrap, not corrected for 4 comparisons; an interval containing 0 is noise):
- `lexical`: -0.200 [-0.291, -0.106], distinguishable
- `vector-no-header`: -0.049 [-0.101, -0.002], distinguishable, borderline
- `hybrid`: -0.021 [-0.084, +0.037], within noise
- `hybrid+rerank`: +0.060 [+0.004, +0.121], distinguishable, borderline

Questions where `hybrid+rerank` had no relevant result in the top 3:
- **R04** (reverse) Which blood thinner warns that stopping it early raises the risk of stroke and clots?  first relevant: none in top 10; top: clopidogrel:warnings_and_cautions:2
