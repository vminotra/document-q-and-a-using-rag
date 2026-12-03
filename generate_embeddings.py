from cohere import ClientV2
from dotenv import load_dotenv
import os
import time
import numpy as np

# Load API key
load_dotenv()
cohere_api_key = os.getenv('COHERE_API_KEY')
co = ClientV2(api_key=cohere_api_key)

# Configure batching to respect rate limits
# Cohere trial and free keys have strict rate limits.
# We'll use small batches and short pauses. so we don't spam the API.
# batch_size = 15  # Small batches to stay well under the rate limits
# wait_time = 15   # Seconds between batches


def generate_chunk_embeddings(all_chunks, batch_size, wait_time):

    print("Generating embeddings for fixed token chunks...")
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
            all_embeddings.extend(response.embeddings.float_)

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
