from uuid import uuid4, NAMESPACE_URL
from sentence_transformers import SentenceTransformer

# model = SentenceTransformer(
#     "sentence-transformers/all-MiniLM-L6-v2"
# )

# # Save model locally
# model.save("./models/all-MiniLM-L6-v2")

# print("Model downloaded and saved!")

import hashlib
text = 'the'
print(hashlib.sha256(text.encode()).hexdigest())
