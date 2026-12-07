"""Cleaning the Reddit and Gab hate speech datasets from Qian et al."""

import ast
import re
import pandas as pd

SEED = 42

# Upload the raw data
reddit = pd.read_csv('../data/input/raw/hate_speech_data/reddit.csv')
gab = pd.read_csv('../data/input/raw/hate_speech_data/gab.csv')

# In the raw data, each row may contain multiple posts/comments (each labeled with a numbered prefix)
# Code below places each piece of text into its own row

# Adding conversation_id
# Helps prevent data leakage that may come from splitting up texts from same conversation across train/test/val
reddit = reddit.reset_index().rename(columns={'index': 'conversation_id'})
gab = gab.reset_index().rename(columns={'index': 'conversation_id'})

# Extract exact (index, text_id) pairs from the structured `id` column (\S+ supports alphanumeric Reddit IDs)
ID_PAIR_RE = re.compile(r"(\d+)\.\s*(\S+)")

def parse_idx_list(val):
    """Safely converts '[2, 7]', list/ndarray, or NaN/None into a set of ints."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return set()
    if isinstance(val, str):
        val = val.strip()
        if not val or val.lower() == "nan":
            return set()
        val = ast.literal_eval(val)
    return set(int(x) for x in val)

def parse_conversation_text(text, expected_nums):
    """Slices `text` using ONLY the exact item numbers present in `id`."""
    if not isinstance(text, str) or not text.strip() or not expected_nums:
        return {}

    keys_pattern = "|".join(re.escape(str(n)) for n in expected_nums)
    # Lookahead (?=\s|$) prevents swallowing empty items like "1. 2. post text"
    delimiter_re = re.compile(rf"(?:^|[\r\n]+|\s+)({keys_pattern})\.(?=\s|$)")

    # Match each expected number sequentially
    matches = []
    pos = 0
    for m in delimiter_re.finditer(text):
        num = int(m.group(1))
        if pos < len(expected_nums) and num == expected_nums[pos]:
            matches.append(m)
            pos += 1

    text_map = {}
    for i, m in enumerate(matches):
        num = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        text_map[num] = text[start:end].strip()

    return text_map

for df, name in [(reddit, 'reddit'), (gab, 'gab')]:

    print(f'Cleaning the {name} hate speech dataset...')

    rows = []
    for row in df.itertuples(index=False):
        convo_id = row.conversation_id

        # Anchor on the clean `id` column to get exact item numbers and text IDs
        id_pairs = ID_PAIR_RE.findall(str(row.id))
        expected_nums = [int(num) for num, _ in id_pairs]
        text_id_map = {int(num): tid for num, tid in id_pairs}

        # Parse `text` using those exact expected item numbers
        text_map = parse_conversation_text(row.text, expected_nums)
        hs_indices = parse_idx_list(row.hate_speech_idx)

        # Align by the exact item numbers from `id`
        for idx in expected_nums:
            rows.append({
                "conversation_id": convo_id,
                "text_id": text_id_map.get(idx),
                "text": text_map.get(idx, ""),
                "is_hate_speech": int(idx in hs_indices), # 1 if idx is in hate_speech_idx, else 0
            })

    # Combine into DataFrame
    df_proc = pd.DataFrame(rows)

    # Remove deleted/missing posts
    df_proc = df_proc[
        df_proc['text'].notna()
        & (df_proc['text'].str.strip() != '')
        & (~df_proc['text'].isin(['[deleted]', '[removed]']))
    ].copy()

    if name == 'gab':
        df_proc['text_id'] = df_proc['text_id'].astype(float).astype(int).astype(str)  # removing decimals

    # Deduplicate overlapping/multi-annotator entries by text_id via majority vote
    before_dedup = len(df_proc)
    df_proc = (
        df_proc.groupby('text_id', as_index=False, sort=False)
        .agg({
            'conversation_id': 'first',
            'text': 'first',
            'is_hate_speech': lambda s: int(s.mean() >= 0.5),
        })
        [['conversation_id', 'text_id', 'text', 'is_hate_speech']]
    )
    print(f'Deduplicated {name}: {before_dedup} -> {len(df_proc)} unique posts')

    # Save results
    PATH = f'../data/input/processed/{name}_hate_speech_processed.csv'
    print(f'Saving to {PATH} ({len(df_proc)} rows)...')
    df_proc.to_csv(PATH, index=False)

    # Also saving a small sample of posts to annotate (checking agreement with human-generated labels)
    PATH = f'../data/input/processed/{name}_hate_speech_processed_sample.csv'
    sample_hate = df_proc[df_proc['is_hate_speech'] == 1].sample(25, random_state=SEED)
    sample_non_hate = df_proc[df_proc['is_hate_speech'] == 0].sample(25, random_state=SEED)
    full_sample = pd.concat([sample_hate, sample_non_hate])
    full_sample.sample(frac=1, random_state=SEED).to_csv(PATH, index=False)

print('Done!')