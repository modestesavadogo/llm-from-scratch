# `llm` — the canonical package

Every class and function here is built in a specific chapter of the book and
documented with a `Source:` line in its docstring pointing back to it. This
package exists so the notebooks in `../notebooks/` can `import` rather than
redefine — see the top-level README for the reasoning.

| File | Built in | Contents |
|---|---|---|
| `config.py` | ch. 4, ch. 5 §5.5 | `GPT_CONFIG_124M`, `MODEL_CONFIGS` (the 4 GPT-2 sizes) |
| `tokenizer_utils.py` | ch. 2, ch. 5 §5.1 | `SimpleTokenizerV2`, `text_to_token_ids`, `token_ids_to_text` |
| `dataset.py` | ch. 2 §2.6, ch. 6 §6.2-6.3, ch. 7 §7.2-7.3 | `GPTDatasetV1`, `SpamDataset`, `InstructionDataset`, collate functions |
| `attention.py` | ch. 3 | `SelfAttention`, `CausalAttention`, `MultiHeadAttention` |
| `model.py` | ch. 4 | `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel` |
| `generate.py` | ch. 4 §4.7, ch. 5 §5.3 | `generate_text_simple`, `generate` (temperature/top-k) |
| `training.py` | ch. 5 §5.1-5.2, ch. 6 §6.6-6.7 | loss/accuracy/eval functions, both training loops |
| `training_advanced.py` | appendix D | `train_model` (warmup + cosine decay + grad clipping) |
| `lora.py` | appendix E | `LoRALayer`, `LinearWithLoRA`, `replace_linear_with_lora` |
| `gpt_download.py` | ch. 5 §5.5 | download/load OpenAI's official GPT-2 checkpoints |

## Quick smoke test

```python
import sys; sys.path.insert(0, "src")
import torch
from llm.config import GPT_CONFIG_124M
from llm.model import GPTModel

model = GPTModel(GPT_CONFIG_124M)
x = torch.randint(0, 50257, (2, 8))
logits = model(x)
assert logits.shape == (2, 8, 50257)
print("OK —", sum(p.numel() for p in model.parameters()), "parameters")
```
