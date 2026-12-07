"""Match IDs in ISAAC dataset to IDs in Reddit hate speech dataset using DuckDB request"""

import duckdb
import pandas as pd
from dotenv import dotenv_values

# Fetch HF Token
config = dotenv_values("../.env") 
# Upload Reddit dataset annotated for hate speech
reddit_hate_speech = pd.read_csv('../data/input/processed/reddit_hate_speech_processed.csv')

# Open DuckDB connection
con = duckdb.connect()
con.execute("SET enable_progress_bar = true;")
con.execute("SET progress_bar_time = 500;") # show bar if query takes > 0.5s
con.execute(f"""
    CREATE SECRET hf_secret (
        TYPE huggingface,
        TOKEN '{config['HF_TOKEN']}'
    );
""")

print('Opening DuckDB connection...')

# Collect post IDs from Reddit hate speech dataset 
ids_df = pd.DataFrame({
    "text_id": reddit_hate_speech["text_id"].dropna().astype(str).str.strip().unique()
}).astype({"text_id": "object"})

print('Finding ID matches between ISAAC and Reddit hate speech dataset...')

# Pull selected columns from the ISAAC dataset (via Huggingface)
# Only pull rows with IDs that match a Reddit hate speech dataset ID
# 2017-2018, across all ISAAC identity categories
df_matches = con.sql("""
    SELECT
        src.id as text_id,
        src.text,  
        src.author,                        
        src.subreddit,
        src.type,             
        src.location,
        src.time as date,             
        regexp_extract(src.filename, 'datasets/BabakScrapes/isaac-reddit/([^/]+)/', 1) AS isaac_category,
        src.score as likes_minus_dislikes,
        ROUND(src.Sentiment_TextBlob_Polarity, 4) as sentiment_score,
        ROUND(src."2_anger", 4) as anger_score,
        ROUND(src."2_disgust", 4) as disgust_score,
        ROUND(src."2_fear", 4) as fear_score, 
        ROUND(src."2_joy", 4) as joy_score, 
        ROUND(src."2_neutral", 4) as neutral_score,
        ROUND(src."2_sadness", 4) as sadness_score,
        ROUND(src."2_surprise", 4) as surprise_score,
        CASE
            WHEN src.Moralization = 'Moralized' THEN 1
            WHEN src.Moralization = 'Non-Moralized' THEN 0
            ELSE NULL
        END AS moralized,
        ROUND(src.genericity_specific_proportion, 2) as specific_proportion,
        ROUND(src.genericity_generic_proportion, 2) as generic_proportion
    FROM read_parquet(
        'hf://datasets/BabakScrapes/isaac-reddit/*/ALL_201[78]-*.parquet',
        filename = true
    ) AS src
    INNER JOIN ids_df
        ON src.id = ids_df.text_id
""").df()

print('Processing and cleaning the dataset...')

# Adding annotation from Reddit hate speech dataset
merged = df_matches.merge(reddit_hate_speech[['conversation_id', 'text_id', 'is_hate_speech']], on='text_id')

# After merge, there are duplicate IDs because some texts appear in more than one ISAAC dataset (e.g. race & sexuality)
# One-hot encode isaac_category and collapse per text_id with max() so multi-category hits stay 1
category_dummies = (
    pd.get_dummies(merged["isaac_category"], prefix="isaac", dtype=int)
    .groupby(merged["text_id"])
    .max()
)
# Keep one base metadata row per text_id (dropping the raw isaac_category column)
base_df = (
    merged.drop(columns=["isaac_category"])
    .drop_duplicates(subset=["text_id"], keep="first")
)
# Join the collapsed dummy columns onto the deduplicated base DataFrame
isaac_collapsed = base_df.merge(category_dummies, on="text_id", how="left")

# Move conversation_id to first column
cols = ["conversation_id"] + [c for c in isaac_collapsed.columns if c != "conversation_id"]
isaac_collapsed = isaac_collapsed[cols]

# Save results
PATH = '../data/input/processed/isaac_hate_speech_annotated.csv'
print(f'Saving to {PATH}...')
isaac_collapsed.to_csv(PATH, index=False)

print('Done!')