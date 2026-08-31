import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from concurrent.futures import ProcessPoolExecutor, as_completed

# Load the Hugging Face Sentence Transformer Model
MODEL_NAME = "crazyjeannot/fr_literary_bge_base"
model = SentenceTransformer(MODEL_NAME)

# Parameters
INPUT_DIR = "/data/booknlp/BOOKNLP_GALLICA_SPRING24/"
OUTPUT_DIR = "/data/jbarre/GALLICA_FAMILY/EMBEDDINGS_OUTPUT"
WINDOW_SIZE = 512
ROLLING_STRIDE = 464  # 48 tokens overlap
MASK_TOKEN = "mask"

# Multi-GPU and batch settings
GPU_DEVICES = ['cuda:0', 'cuda:1']
BATCH_SIZE = 256
NUM_PREPROCESS_WORKERS = 4
MAX_WINDOWS_PER_CHUNK = 1000  # Process max 1000 windows at a time to avoid OOM

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_tokens(file_path):
    """Load .tokens file and return a DataFrame containing only necessary columns."""
    dtypes = {
        "sentence_ID": int,
        "token_ID_within_document": int,
        "word": str,
        "POS_tag": str,
    }

    try:
        tokens = pd.read_csv(file_path, sep='\t', dtype=dtypes, usecols=dtypes.keys(), low_memory=False)
    except ValueError:
        tokens = pd.read_csv(file_path, sep='\t', low_memory=False)
        tokens["word"] = tokens["word"].astype(str)

    tokens["word"] = tokens["word"].fillna("").astype(str)
    return tokens


def load_entities(file_path):
    """Load .entities file into a DataFrame."""
    try:
        entities = pd.read_csv(file_path, sep='\t', on_bad_lines='skip')
        return entities
    except pd.errors.ParserError as e:
        print(f"ParserError in file: {file_path}")
        return None


def replace_propn(tokens, entities):
    """Mask named entities (PER) only if they contain at least one PROPN (vectorized)."""
    if entities is None or entities.empty:
        return tokens

    named_entities = entities[(entities["prop"] == "PROP") | (entities["cat"] == "PER")]

    if named_entities.empty:
        return tokens

    token_ids = tokens["token_ID_within_document"].values
    pos_tags = tokens["POS_tag"].values
    mask = np.zeros(len(tokens), dtype=bool)

    for _, row in named_entities.iterrows():
        start_token = row["start_token"]
        end_token = row["end_token"]
        entity_mask = (token_ids >= start_token) & (token_ids <= end_token)

        if np.any(pos_tags[entity_mask] == "PROPN"):
            mask |= entity_mask

    tokens.loc[mask, "word"] = MASK_TOKEN
    return tokens


def extract_rolling_windows(tokens, window_size, stride):
    """Extracts rolling windows of tokens."""
    words = tokens["word"].tolist()
    words = [str(w) if isinstance(w, (str, int, float)) else "" for w in words]

    windows = [
        {
            "window_id": i // stride,
            "text": " ".join(words[i:i + window_size])
        }
        for i in range(0, len(words) - window_size + 1, stride)
    ]
    return windows


def preprocess_novel(file_path):
    """
    Preprocess a single novel: load, mask, extract windows.
    Returns (novel_name, text_windows, output_path) or None if failed.
    """
    novel_name = os.path.basename(file_path).replace(".tokens", "")
    output_path = os.path.join(OUTPUT_DIR, f"{novel_name}_embeddings.jsonl")

    if os.path.exists(output_path):
        return None

    entities_path = file_path.replace(".tokens", ".entities")

    try:
        tokens = load_tokens(file_path)
        entities = load_entities(entities_path) if os.path.exists(entities_path) else None

        if tokens is None or tokens.empty:
            return None

        tokens = replace_propn(tokens, entities)
        text_windows = extract_rolling_windows(tokens, WINDOW_SIZE, ROLLING_STRIDE)

        if not text_windows:
            return None

        return (novel_name, text_windows, output_path)

    except Exception as e:
        print(f"Error preprocessing {novel_name}: {e}")
        return None


def get_unprocessed_files(input_dir, output_dir):
    """Return list of .tokens files that haven't been processed yet."""
    token_files = [f for f in os.listdir(input_dir) if f.endswith(".tokens")]

    if os.path.exists(output_dir):
        processed = {f.replace("_embeddings.jsonl", "") for f in os.listdir(output_dir)
                     if f.endswith("_embeddings.jsonl")}
    else:
        processed = set()

    unprocessed = [
        os.path.join(input_dir, f) for f in token_files
        if f.replace(".tokens", "") not in processed
    ]

    print(f"Found {len(token_files)} total files, {len(processed)} already processed, {len(unprocessed)} to process.")
    return unprocessed


def save_embeddings(novel_name, text_windows, embeddings, output_path):
    """Save embeddings to JSONL file."""
    with open(output_path, "w", encoding="utf-8") as f:
        for window, emb in zip(text_windows, embeddings):
            entry = {
                "novel_name": novel_name,
                "window_id": window["window_id"],
                "text": window["text"],
                "embedding": emb.tolist()
            }
            f.write(json.dumps(entry) + "\n")


def encode_in_chunks(texts, model, pool, batch_size, max_windows_per_chunk):
    """
    Encode texts in chunks to avoid OOM on large novels.
    This prevents memory spikes when a single novel has thousands of windows.
    """
    if len(texts) <= max_windows_per_chunk:
        # Small enough, process in one go
        return model.encode_multi_process(texts, pool, batch_size=batch_size)

    # Large novel: process in chunks
    all_embeddings = []
    for i in range(0, len(texts), max_windows_per_chunk):
        chunk = texts[i:i + max_windows_per_chunk]
        embeddings = model.encode_multi_process(chunk, pool, batch_size=batch_size)
        all_embeddings.append(embeddings)

    return np.vstack(all_embeddings)


def main():
    """
    Process novels with parallel preprocessing and multi-GPU encoding.
    Large novels are processed in chunks to avoid OOM.
    """
    token_files = get_unprocessed_files(INPUT_DIR, OUTPUT_DIR)

    if not token_files:
        print("All files already processed!")
        return

    print(f"Processing {len(token_files)} novels using GPUs: {GPU_DEVICES}")
    print(f"Batch size: {BATCH_SIZE}, Preprocess workers: {NUM_PREPROCESS_WORKERS}")
    print(f"Max windows per chunk: {MAX_WINDOWS_PER_CHUNK}")

    # Start multi-GPU pool
    pool = model.start_multi_process_pool(target_devices=GPU_DEVICES)

    try:
        with ProcessPoolExecutor(max_workers=NUM_PREPROCESS_WORKERS) as executor:
            futures = {executor.submit(preprocess_novel, f): f for f in token_files}

            pbar = tqdm(total=len(token_files), desc="Processing novels")

            for future in as_completed(futures):
                result = future.result()

                if result is not None:
                    novel_name, text_windows, output_path = result
                    num_windows = len(text_windows)

                    # Extract texts
                    texts = [w["text"] for w in text_windows]

                    # Encode in chunks to avoid OOM on large novels
                    embeddings = encode_in_chunks(
                        texts, model, pool, BATCH_SIZE, MAX_WINDOWS_PER_CHUNK
                    )

                    # Save results
                    save_embeddings(novel_name, text_windows, embeddings, output_path)
                    pbar.set_postfix({"last": novel_name, "windows": num_windows})

                pbar.update(1)

            pbar.close()

    finally:
        model.stop_multi_process_pool(pool)

    print("Processing complete!")


if __name__ == "__main__":
    main()
