"""Processing and dividing data for model training and evaluation"""

import pandas as pd
import html
import re
import emoji
from sklearn.model_selection import GroupShuffleSplit

# Upload datasets that need to be cleaned for model use
gab_proc = pd.read_csv('../data/input/processed/gab_hate_speech_processed.csv')
isaac_proc = pd.read_csv('../data/input/processed/isaac_hate_speech_annotated.csv') 
gpt_hatecheck = pd.read_csv('../data/input/processed/gpt_hatecheck_dataset_final.csv')

# Create train, test, and validation sets

print('Creating train, test, and validation sets...')

SEED = 42

# 60% train, 40% temp (val + test) grouped by conversation_id 
gss_train = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
train_idx, temp_idx = next(gss_train.split(gab_proc, groups=gab_proc["conversation_id"]))

train_df = gab_proc.iloc[train_idx].copy()
temp_df = gab_proc.iloc[temp_idx].copy()

# Split the 40% temp evenly into 20% val and 20% test
gss_val_test = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
val_rel_idx, test_rel_idx = next(gss_val_test.split(temp_df, groups=temp_df["conversation_id"]))

val_df = temp_df.iloc[val_rel_idx].copy()
test_df = temp_df.iloc[test_rel_idx].copy()

# Shuffle
splits = {  
    "train": train_df,
    "val": val_df,
    "test": test_df,
}
shuffled_splits = {
    name: df.sample(frac=1.0, random_state=SEED + idx).reset_index(
        drop=True
    )
    for idx, (name, df) in enumerate(splits.items())
}

train_df = shuffled_splits["train"]
val_df = shuffled_splits["val"]
test_df = shuffled_splits["test"]

print('Processing...')

# Clean the text

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)

def normalize_text(text: str) -> str:
  if not isinstance(text, str):
    return ""

  # Decode HTML entities first (e.g., "&gt;how does" -> ">how does", "100&#37;" -> "100%")
  s = html.unescape(text)

  # Replace URLs with a single placeholder token (matches HateBERT preprocessing)
  s = URL_PATTERN.sub("URL", s)

  # Convert emojis into text shortcodes
  s = emoji.demojize(s, language="en")

  # Strip leading quote markers (with or without space after) and trailing "~"
  s = re.sub(r"^\s*(?:\\?&gt;|\\?>)+\s*", "", s)
  s = re.sub(r"(?:\s*~{2,})+\s*$", "", s)

  # Collapse extra whitespace
  s = re.sub(r"\s+", " ", s).strip()
  return s

# Apply to new column so original raw text is preserved
train_df["clean_text"] = train_df["text"].apply(normalize_text)
val_df["clean_text"] = val_df["text"].apply(normalize_text)
test_df["clean_text"] = test_df["text"].apply(normalize_text)
isaac_proc["clean_text"] = isaac_proc["text"].apply(normalize_text) # also clean ISAAC extension
gpt_hatecheck["clean_text"] = gpt_hatecheck["message"].apply(normalize_text) # also clean GPT-HateCheck


# Save
PATH = '../data/input/processed/'
print(f'Saving datasets to {PATH}...')
cols = ['conversation_id', 'text_id', 'clean_text', 'is_hate_speech']
train_df[cols].to_csv(f'{PATH}gab_train_set.csv', index=False)
test_df[cols].to_csv(f'{PATH}gab_test_set.csv', index=False)
val_df[cols].to_csv(f'{PATH}gab_val_set.csv', index=False)
isaac_proc[cols].to_csv(f'{PATH}isaac_ext_set.csv', index=False)
gpt_hatecheck[['clean_text','hate_label']].rename(
  columns={'hate_label': 'is_hate_speech'}).to_csv(f'{PATH}gpt_hatecheck_train_set.csv', index=False)

print('Done!')
