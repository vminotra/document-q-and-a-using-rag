from cohere import ClientV2
import time
import numpy as np
from app.config import *

# Load API key
co = ClientV2(api_key=COHERE_API_KEY)

# Configure batching to respect rate limits
# Cohere trial and free keys have strict rate limits.
# We'll use small batches and short pauses. so we don't spam the API.
# batch_size = 15  # Small batches to stay well under the rate limits
# wait_time = 15   # Seconds between batches


def get_float_embeddings(response):

    embeddings = getattr(response.embeddings, "float", None)

    if embeddings is None:
        embeddings = getattr(
            response.embeddings, "float_", None
        )

    if embeddings is None:
        raise ValueError("Float embeddings not found")

    return embeddings


def generate_chunk_embeddings(all_chunks, batch_size=15, wait_time=15, chunking_strategy="fixed token"):

    print(f"Generating embeddings for {chunking_strategy} chunks...")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Batch size: {batch_size}")

    all_embeddings = []
    num_batches = (len(all_chunks) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(all_chunks))
        batch = all_chunks[start_idx:end_idx]

        print(f"  Processing batch {batch_idx + 1}/{num_batches} (chunks {start_idx} to {end_idx})...")

        try:
            response = co.embed(
                texts=batch,
                model='embed-v4.0',
                input_type='search_document',
                embedding_types=['float']
            )
            all_embeddings.extend(get_float_embeddings(response))

            # Wait between batches to avoid rate limits
            if batch_idx < num_batches - 1:
                time.sleep(wait_time)

        except Exception as e:
            print(f"  ⚠ Hit rate limit or error: {e}")
            print(f"  Waiting 60 seconds before retry...")
            time.sleep(60)

            # Retry the same batch
            response = co.embed(
                texts=batch,
                model='embed-v4.0',
                input_type='search_document',
                embedding_types=['float']
            )
            all_embeddings.extend(response.embeddings.float_)

            if batch_idx < num_batches - 1:
                time.sleep(wait_time)

    print(f"✓ Generated {len(all_embeddings)} embeddings")

    # Convert to numpy array for storage
    embeddings_array = np.array(all_embeddings)
    print(f"Embeddings shape: {embeddings_array.shape}")

    return embeddings_array


def generate_query_embedding(query):

    response = co.embed(
        texts=[query],
        model="embed-v4.0",
        input_type="search_query",
        embedding_types=["float"]
    )

    return get_float_embeddings(response)[0]
