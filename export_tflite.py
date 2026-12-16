import os, pathlib, tensorflow as tf
from data_pipeline import IMG_SIZE

def build_inference_model(keras_model):
    # Reuse trained MobileNetV2 base + classifier head without training-only augmentation
    base = next(l for l in keras_model.layers if "mobilenetv2" in l.name.lower())
    dense = next(l for l in reversed(keras_model.layers) if isinstance(l, tf.keras.layers.Dense))

    inp = tf.keras.Input(shape=IMG_SIZE + (3,), name="image_input")
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inp)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="product_embedding")(x)
    out = dense(x)
    return tf.keras.Model(inp, out)

def export_all_variants(keras_path="models/product_classifier.keras"):
    trained = tf.keras.models.load_model(keras_path)
    inf_model = build_inference_model(trained)
    inf_model.save("models/product_inference.keras")

    variants = {
        "models/product_fp32.tflite": [],
        "models/product_fp16.tflite": [tf.lite.Optimize.DEFAULT],
        "models/product_int8.tflite": [tf.lite.Optimize.DEFAULT],
    }
    sizes = {}
    for out_path, opts in variants.items():
        conv = tf.lite.TFLiteConverter.from_keras_model(inf_model)
        if opts:
            conv.optimizations = opts
        if "fp16" in out_path:
            conv.target_spec.supported_types = [tf.float16]
        tfl_bytes = conv.convert()
        pathlib.Path(out_path).write_bytes(tfl_bytes)
        mb = len(tfl_bytes) / (1024 * 1024)
        sizes[out_path] = mb
        print(f"Exported {out_path:30s} -> {mb:.2f} MB")

    fp32_mb = sizes["models/product_fp32.tflite"]
    print(f"FP16 Compression: {fp32_mb / sizes['models/product_fp16.tflite']:.2f}x")
    print(f"INT8 Compression: {fp32_mb / sizes['models/product_int8.tflite']:.2f}x")

if __name__ == "__main__":
    export_all_variants()
