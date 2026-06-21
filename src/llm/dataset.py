"""
dataset.py — PyTorch Dataset / DataLoader machinery.

Source:
  - chapter 2, §2.6 — GPTDatasetV1 / create_dataloader_v1 (sliding-window
    next-token-prediction pairs for pretraining).
  - chapter 6, §6.3 — SpamDataset (pad-to-longest classification batches).
  - chapter 7, §7.3 — InstructionDataset / custom_collate_fn (Alpaca-style
    prompt formatting, per-batch padding, -100 loss masking).
"""

import json
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------
# Chapter 2 — pretraining data pipeline
# --------------------------------------------------------------------------


class GPTDatasetV1(Dataset):
    """Slices a token stream into overlapping (input, target) chunks.

    target = input shifted by one token — this *is* next-token prediction
    encoded as a supervised pair. Source: chapter 2, §2.6.
    """

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Build a DataLoader of (input, target) pairs from raw text.

    Source: chapter 2, §2.6.
    """
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


# --------------------------------------------------------------------------
# Chapter 6 — spam classification dataset
# --------------------------------------------------------------------------


def download_and_unzip_spam_data(
    url: str, zip_path: str, extracted_path: str, data_file_path: Path
) -> None:
    """Download and unpack the UCI SMS Spam Collection dataset.

    Source: chapter 6, Listing 6.1.
    """
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return
    with urllib.request.urlopen(url) as response:
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")


def create_balanced_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Undersample the majority ("ham") class to match the "spam" count.

    Source: chapter 6, Listing 6.2.
    """
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    return balanced_df


def random_split(df: pd.DataFrame, train_frac: float, validation_frac: float):
    """Shuffle and split a DataFrame into train/validation/test.

    Source: chapter 6, Listing 6.3. Test fraction is implied as the remainder.
    """
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]
    return train_df, validation_df, test_df


class SpamDataset(Dataset):
    """Pads/truncates SMS messages to a uniform length for batching.

    Source: chapter 6, Listing 6.4. Pads with the GPT-2 end-of-text token
    (50256), which is a safe choice since the loss is computed only on the
    last token's logits during classification fine-tuning (§6.6) — padding
    tokens elsewhere in the sequence never directly enter the loss.
    """

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
        # truncate sequences longer than max_length
        self.encoded_texts = [
            encoded_text[: self.max_length] for encoded_text in self.encoded_texts
        ]
        # pad sequences shorter than max_length
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        return max(len(t) for t in self.encoded_texts)


# --------------------------------------------------------------------------
# Chapter 7 — instruction fine-tuning dataset
# --------------------------------------------------------------------------


def download_and_load_file(file_path: str, url: str) -> list:
    """Download (or load, if cached) the chapter-7 instruction JSON dataset.

    Source: chapter 7, Listing 7.1.
    """
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text_data = file.read()
    with open(file_path, "r") as file:
        data = json.load(file)
    return data


def format_input(entry: dict) -> str:
    """Render one instruction-dataset entry in the Alpaca prompt style.

    Source: chapter 7, Listing 7.2. Skips the "### Input:" section when the
    entry's 'input' field is empty.
    """
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class InstructionDataset(Dataset):
    """Pretokenizes Alpaca-formatted instruction/response pairs.

    Source: chapter 7, Listing 7.4. Padding and target-shifting happen later,
    per-batch, in `custom_collate_fn` — not here — so that each *batch* pads
    only to its own longest example rather than the dataset's longest.
    """

    def __init__(self, data: list, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id: int = 50256,
    ignore_index: int = -100,
    allowed_max_length: int | None = None,
    device: str = "cpu",
):
    """Pad a batch to its own longest sequence; build shifted targets.

    Source: chapter 7, Listing 7.5 (the final version, after the two earlier
    drafts in §7.3 — `custom_collate_draft_1` builds inputs only,
    `custom_collate_draft_2` adds the shifted targets, and this version adds
    -100 masking on top).

    Steps per example:
      1. append one pad token, then pad the rest to `batch_max_length`
      2. inputs = padded[:-1] ; targets = padded[1:]   (the shift-by-one)
      3. replace every pad token *except the first* in targets with
         `ignore_index` (-100), which `cross_entropy` ignores by default —
         this keeps exactly one <|endoftext|> per target so the model still
         learns *when to stop*, while excess padding doesn't affect the loss.
    """
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor
