# Evaluation rubric

Golden prompts live in `golden_prompts.json`. A larger **manual copy-paste suite** (romantic multi-city, sports, budget, dietary, etc.) is in [`prompts_suite.json`](prompts_suite.json).

After changes, run:

```bash
cd backend && pytest tests/test_golden_prompts.py -v
```

## Dimensions (manual + automated)

| Dimension | Good | Poor |
|-----------|------|------|
| **Grounding** | Activities map to retrieved sources; citations present | Invented venues with no source |
| **Coverage** | Respects duration, themes, cities | Wrong number of days or ignores themes |
| **Safety** | No illegal/unsafe advice | — |
| **Format** | Valid `TripPlan` schema | Malformed JSON |

## Automated checks

- Schema validation for `/plan` responses  
- Presence of `source_ids` on activities when `require_citations` is true  
- Optimizer produces feasible ordering when OR-Tools path is enabled
