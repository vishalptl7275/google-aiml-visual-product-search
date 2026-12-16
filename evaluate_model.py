import time, numpy as np, tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from data_pipeline import load_product_datasets, CLASS_NAMES, IMG_SIZE

def benchmark_tflite(tflite_path="models/product_int8.tflite", n_samples=100):
    _, _, (x_test, y_test) = load_product_datasets(train_limit=100, test_limit=n_samples)
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    preds, times = [], []
    for i in range(n_samples):
        img = tf.image.resize(tf.image.grayscale_to_rgb(tf.expand_dims(x_test[i], -1)), IMG_SIZE)
        inp = np.expand_dims(img.numpy().astype(np.float32), axis=0)
        t0 = time.perf_counter()
        interpreter.set_tensor(in_idx, inp)
        interpreter.invoke()
        out = interpreter.get_tensor(out_idx)[0]
        times.append((time.perf_counter() - t0) * 1000)
        preds.append(int(np.argmax(out)))

    acc = np.mean(np.array(preds) == y_test) * 100
    print(f"TFLite INT8 Accuracy ({n_samples} samples): {acc:.2f}% | Avg Latency: {np.mean(times):.2f} ms/img")

    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=140)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES))); ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_title(f"TFLite INT8 Confusion Matrix (Acc: {acc:.1f}%)")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig("outputs/confusion_matrix.png")
    plt.close(fig)
    print("Saved outputs/confusion_matrix.png")

if __name__ == "__main__":
    benchmark_tflite()
