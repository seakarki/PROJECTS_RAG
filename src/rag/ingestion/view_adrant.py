from qdrant_client import QdrantClient

client = QdrantClient(path="./qdrant_db")

result = client.scroll(
    collection_name="pdf_collection",
    limit=1,
    with_payload=True,
    with_vectors=True
)

point = result[0][0]
# print(result)


# for key, value in point.payload.items():
#     print(f"{key}")
# print("ID:", point.id)
# print("Content:", point.payload["content"])
# print("Metadata:", point.payload)
# print("Vector:", point.vector)


point_id = '1be6a476-6e95-5544-b0d3-de75983aae34'  # Replace with your actual record ID

result = client.retrieve(
    collection_name="pdf_collection",
    ids=[point_id],
    with_payload=True,
    with_vectors=False
)
print(result)

client.close()
