# compare two float32 embedding dumps [n, d]: per-token cosine similarity and relative L2 error
import sys, numpy as np
a = np.fromfile(sys.argv[1], dtype=np.float32); b = np.fromfile(sys.argv[2], dtype=np.float32); d = int(sys.argv[3])
a = a.reshape(-1, d); b = b.reshape(-1, d)
assert a.shape == b.shape, (a.shape, b.shape)
cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
rel = np.linalg.norm(a - b, axis=1) / (np.linalg.norm(b, axis=1) + 1e-12)
print(f"{a.shape[0]} tokens: cosine min {cos.min():.5f} mean {cos.mean():.5f}; rel L2 mean {rel.mean():.4f} max {rel.max():.4f}")
