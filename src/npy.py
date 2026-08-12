import numpy as np

np.set_printoptions(threshold=np.inf)

embeddings = np.load("../results/node2vec_embeddings.npy")

print(embeddings)