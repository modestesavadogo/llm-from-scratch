# Tests

Correctness checks for `src/llm/`, runnable fully offline (no network, no
downloaded datasets, no GPU required).

```bash
pip install -r ../requirements.txt
pytest tests/ -v
```

| File | Covers |
|---|---|
| `test_attention.py` | ch. 3 — self/causal/multi-head attention shapes and masking |
| `test_model.py` | ch. 4 — LayerNorm, GELU, residual connections, full GPTModel param counts |
| `test_generate.py` | ch. 4 §4.7, ch. 5 §5.3 — greedy generation, temperature/top-k, eos handling |
| `test_training.py` | ch. 5 §5.1, ch. 6 §6.6 — loss/accuracy functions |
| `test_dataset.py` | ch. 2 §2.4, ch. 7 §7.3 — toy tokenizer fallback, the `-100` collate masking |
| `test_appendices.py` | appendix D — gradient clipping; appendix E — LoRA's zero-init guarantee |

These intentionally don't cover the notebook cells that need network access
(downloading *The Verdict*, the spam dataset, the instruction dataset, or
OpenAI's GPT-2 checkpoints) — those are exercised by actually running the
notebooks, not by this suite.
