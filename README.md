# Build a Large Language Model — From Scratch

Personal study notebooks and a reusable Python package, built while working through Sebastian Raschka's **[*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch)** (Manning, 2025).

The goal of this repo is twofold:

1. **A reference notebook per chapter** — concepts in my own words, the math that matters, an annotated implementation, the book's exercises with answers, and a note on how the chapter connects to my own work in low-resource NLP for African languages.
2. **A clean, importable package** (`src/llm/`) holding the canonical version of every class and function built along the way — so chapter 7 imports the GPT model built in chapter 4 instead of redefining it, and the whole thing behaves like real, maintainable code rather than a pile of copy-pasted cells.

## Structure

```
.
├── src/llm/                          # the canonical, reusable package
│   ├── config.py                     # GPT_CONFIG_124M + the four GPT-2 size variants
│   ├── tokenizer_utils.py            # toy tokenizer (ch2) + text/token-id helpers
│   ├── dataset.py                    # GPTDatasetV1, SpamDataset, InstructionDataset, collate fns
│   ├── attention.py                  # SelfAttention, CausalAttention, MultiHeadAttention
│   ├── model.py                      # LayerNorm, GELU, FeedForward, TransformerBlock, GPTModel
│   ├── generate.py                   # generate_text_simple, generate (temperature/top-k)
│   ├── training.py                   # loss/accuracy/eval, pretraining + classification loops
│   ├── training_advanced.py          # Appendix D: warmup, cosine decay, gradient clipping
│   ├── lora.py                       # Appendix E: LoRALayer, LinearWithLoRA, replace_linear_with_lora
│   └── gpt_download.py               # download + load OpenAI's official GPT-2 checkpoints
│
├── notebooks/                        # the narrative — one notebook per chapter
│   ├── 01_understanding_llms.ipynb
│   ├── 02_working_with_text_data.ipynb
│   ├── 03_attention_mechanisms.ipynb
│   ├── 04_gpt_model_from_scratch.ipynb
│   ├── 05_pretraining.ipynb
│   ├── 06_finetuning_classification.ipynb
│   ├── 07_finetuning_instructions.ipynb
│   ├── appendix_D_training_loop_extras.ipynb
│   └── appendix_E_lora.ipynb
│
├── tests/                            # correctness checks for src/llm
├── data/                             # small/cached data files (gitignored where large)
└── assets/                           # saved plots, diagrams
```

**The pattern in every notebook:** *Big idea → Notes → Math → Code (imported from `src/llm`, not redefined) → Checkpoint → Exercises → a low-resource-NLP connection.* Notebooks are meant to be read top to bottom like a chapter summary, not just run for output.

## What's covered

| # | Chapter | What gets built |
|---|---|---|
| 1 | Understanding LLMs | — (concepts only: pretraining vs. fine-tuning, transformer architecture, why GPT is decoder-only) |
| 2 | Working with text data | BPE tokenization, sliding-window dataset, token + positional embeddings |
| 3 | Coding attention mechanisms | self-attention → causal attention → multi-head attention |
| 4 | Implementing a GPT from scratch | LayerNorm, GELU, FeedForward, residual connections, the full `GPTModel` |
| 5 | Pretraining on unlabeled data | cross-entropy loss, the training loop, temperature/top-k decoding, loading real GPT-2 weights |
| 6 | Fine-tuning for classification | repurposing a pretrained GPT as a spam classifier |
| 7 | Fine-tuning to follow instructions | Alpaca-style instruction tuning, `-100` loss masking, LLM-as-judge evaluation |
| D | Training loop extras | learning-rate warmup, cosine decay, gradient clipping |
| E | LoRA | parameter-efficient fine-tuning — ~50x fewer trainable parameters, comparable accuracy |

## Running this

```bash
git clone <this-repo>
cd llm-from-scratch
pip install -r requirements.txt
jupyter notebook notebooks/
```

Each notebook adds `../src` to its path and imports from `llm` directly:

```python
import sys; sys.path.insert(0, "../src")
from llm.model import GPTModel
from llm.config import GPT_CONFIG_124M
```

**Network access required for most notebooks** — they download *The Verdict* (chapter 5+), the UCI SMS Spam Collection (chapter 6, appendix E), the instruction dataset (chapter 7), and/or OpenAI's official GPT-2 checkpoint files (chapter 5 onward). Chapters 1, 3, and most of chapter 4 run fully offline.

**Chapter 7's §7.8 evaluation** additionally needs [Ollama](https://ollama.com) running locally with the `llama3` model pulled (`ollama run llama3`) — that's a separate local install, not a Python package.

## Why a package instead of repeated notebook cells

The book is deliberately incremental: chapter 4's `GPTModel` is loaded with pretrained weights in chapter 5, fine-tuned in chapter 6, fine-tuned differently in chapter 7, and patched with LoRA in appendix E. Defining these classes once in `src/llm/` and importing them everywhere means:

- every notebook is guaranteed to use the exact same, tested implementation;
- changes (e.g. a bug fix in `MultiHeadAttention`) propagate everywhere automatically;
- the repo reads as a small library with documentation, not a notebook graveyard.

## A personal note

I'm a Data & AI Engineering student with a research interest in AI sovereignty for African languages — several notebooks end with a short note connecting that chapter's idea to low-resource NLP (tokenizer fertility for under-resourced languages, why decoder-only architectures suit translation fine-tuning, LoRA as the practical way to fine-tune large open models like Llama-3 or NLLB-200 without a GPU cluster, and so on). These aren't part of the book — just where my own thinking connects to it.

## Attribution

All concepts, code structure, and explanations are derived from Sebastian Raschka's *Build a Large Language Model (From Scratch)* (Manning Publications, 2025), [ISBN 9781633437166](https://www.manning.com/books/build-a-large-language-model-from-scratch). This repository is a personal study artifact, not an official companion repo — see the [official one here](https://github.com/rasbt/LLMs-from-scratch) for the author's own code.

## License

MIT — see [LICENSE](LICENSE). The book's text, figures, and original wording remain the property of Manning Publications and the author; nothing here reproduces book text verbatim.
