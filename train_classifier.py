import tensorflow as tf
from data_pipeline import load_product_datasets, IMG_SIZE, CLASS_NAMES

def build_model(num_classes=len(CLASS_NAMES)):
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
    ])
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = aug(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="product_embedding")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

if __name__ == "__main__":
    train_ds, test_ds, _ = load_product_datasets()
    model = build_model()
    history = model.fit(train_ds, validation_data=test_ds, epochs=5)
    loss, acc = model.evaluate(test_ds, verbose=0)
    model.save("models/product_classifier.keras")
    print(f"Saved models/product_classifier.keras | Validation Accuracy: {acc*100:.2f}%")
