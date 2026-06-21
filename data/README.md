# data/

Datasets downloaded by the notebooks land here (or in the directory the
notebook is run from) and are gitignored — they're small and easy to
re-download, so there's no reason to commit them.

What ends up here, by chapter:

- **Chapter 5+**: `the-verdict.txt` (Edith Wharton short story, ~20KB, used for the from-scratch pretraining demo)
- **Chapter 6, Appendix E**: `sms_spam_collection/`, `train.csv`, `validation.csv`, `test.csv` (UCI SMS Spam Collection)
- **Chapter 7**: `instruction-data.json`, `instruction-data-with-response.json`
- **Chapters 5-7, Appendix E**: `gpt2/` (OpenAI's official GPT-2 checkpoint files, fetched by `src/llm/gpt_download.py`)

Nothing here needs to be created manually — every notebook downloads what it
needs on first run and skips the download on subsequent runs if the file
already exists.
