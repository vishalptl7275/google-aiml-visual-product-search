import numpy as np
import tensorflow as tf
from data_pipeline import load_product_datasets, CLASS_NAMES, IMG_SIZE

class VisualProductSearchEngine:
    def __init__(self, model_path="models/product_inference.keras", catalog_size=200):
        full = tf.keras.models.load_model(model_path)
        self.embedder = tf.keras.Model(
            inputs=full.input,
            outputs=full.get_layer("product_embedding").output
        )
        _, _, (x_test, y_test) = load_product_datasets(train_limit=100, test_limit=catalog_size)
        self.catalog_labels = y_test
        imgs = self._prep_batch(x_test)
        embs = self.embedder.predict(imgs, verbose=0)
        self.catalog_embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)

    def _prep_batch(self, arr):
        t = tf.expand_dims(arr, axis=-1)
        t = tf.image.grayscale_to_rgb(t)
        t = tf.image.resize(t, IMG_SIZE)
        return tf.cast(t, tf.float32)

    def search(self, query_gray_img: np.ndarray, top_k: int = 3):
        q = self._prep_batch(np.expand_dims(query_gray_img, axis=0))
        q_emb = self.embedder.predict(q, verbose=0)[0]
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
        sims = self.catalog_embs @ q_emb
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            {"catalog_id": int(i), "category": CLASS_NAMES[int(self.catalog_labels[i])], "similarity": round(float(sims[i]), 4)}
            for i in top_idx
        ]

if __name__ == "__main__":
    engine = VisualProductSearchEngine()
    _, _, (x_test, y_test) = load_product_datasets(train_limit=100, test_limit=250)
    q_idx = 210
    matches = engine.search(x_test[q_idx], top_k=3)
    print(f"Query True Category: {CLASS_NAMES[int(y_test[q_idx])]}")
    for rank, m in enumerate(matches, 1):
        print(f"  Match {rank}: ID={m['catalog_id']} | {m['category']} | Cosine Sim={m['similarity']}")
