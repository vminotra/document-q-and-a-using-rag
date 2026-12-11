def filter_relevant_chunks(
    retrieved_chunks,
    distance_threshold
):
    """
    Filter retrieved chunks using ChromaDB distance.

    Lower distance indicates greater similarity
    when using the squared L2 metric.
    """

    if distance_threshold < 0:
        raise ValueError(
            "Distance threshold cannot be negative."
        )

    filtered_chunks = []

    for chunk in retrieved_chunks:
        if chunk["distance"] <= distance_threshold:
            filtered_chunks.append(chunk)

    return filtered_chunks

    # return [
    #     chunk
    #     for chunk in retrieved_chunks
    #     if chunk["distance"] <= distance_threshold
    # ]

#
# sample_chunks = [
#         {
#             "chunk_id": "doc_1_chunk_0",
#             "text": "The AMF handles access and mobility management.",
#             "metadata": {
#                 "document_id": "doc_1",
#                 "document_name": "5G_Architecture.pdf",
#                 "page_number": 12,
#                 "strategy": "fixed_token"
#             },
#             "distance": 1.20
#         },
#         {
#             "chunk_id": "doc_1_chunk_1",
#             "text": "The AMF also manages registration.",
#             "metadata": {
#                 "document_id": "doc_1",
#                 "document_name": "5G_Architecture.pdf",
#                 "page_number": 13,
#                 "strategy": "fixed_token"
#             },
#             "distance": 1.80
#         }
# ]
#
# print(filter_relevant_chunks(sample_chunks, 1.65))
