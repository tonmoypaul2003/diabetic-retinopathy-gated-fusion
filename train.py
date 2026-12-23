"""APTOS 2019 five-class diabetic retinopathy grading with gated CNN fusion.

Refactored from the supplied research notebook. Run `python train.py --help`.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

MODELS = {
    "inceptionv3-efficientnetb3": ("InceptionV3", "EfficientNetB3"),
    "densenet121-inceptionv3": ("DenseNet121", "InceptionV3"),
    "xception-efficientnetb3": ("Xception", "EfficientNetB3"),
    "xception-resnet50": ("Xception", "ResNet50"),
    "densenet121-xception": ("DenseNet121", "Xception"),
    "xception-densenet121-efficientnetb3": ("Xception", "DenseNet121", "EfficientNetB3"),
    "convnexttiny-inceptionv3": ("ConvNeXtTiny", "InceptionV3"),
}
NUM_CLASSES = 5


def preprocess_file(path, size):
    """Resize and apply LAB-luminance CLAHE, returning RGB uint8."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def prepare_data(csv_path, image_dir, cache_dir, size):
    df = pd.read_csv(csv_path)
    if not {"id_code", "diagnosis"}.issubset(df.columns):
        raise ValueError("CSV must contain id_code and diagnosis columns")
    if not df.diagnosis.isin(range(NUM_CLASSES)).all():
        raise ValueError("diagnosis must be an integer between 0 and 4")
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for identifier in df.id_code.astype(str):
        target = cache_dir / f"{identifier}.png"
        if not target.exists():
            rgb = preprocess_file(image_dir / f"{identifier}.png", size)
            if not cv2.imwrite(str(target), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Failed to write {target}")
        paths.append(str(target))
    df = df.copy()
    df["path"] = paths
    return df


def make_dataset(df, batch_size, size, training=False, seed=42):
    paths = df.path.astype(str).to_numpy()
    labels = df.diagnosis.astype("int32").to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, [size, size])
        # Keep pixel range [0, 255]. Each backbone applies its own preprocessing.
        return tf.cast(image, tf.float32), label

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def backbone_input(x, name):
    """Backbone-specific input scaling; avoid double normalization."""
    if name in ("InceptionV3", "Xception"):
        return layers.Rescaling(1.0 / 127.5, offset=-1.0, name=f"{name}_scale")(x)
    if name == "ResNet50":
        # Keras ResNet50 uses BGR channels and ImageNet channel-mean subtraction.
        return layers.Lambda(
            lambda t: tf.keras.applications.resnet50.preprocess_input(t),
            name="ResNet50_preprocess",
        )(x)
    if name == "DenseNet121":
        return layers.Lambda(
            lambda t: tf.keras.applications.densenet.preprocess_input(t),
            name="DenseNet121_preprocess",
        )(x)
    # EfficientNetB3 and ConvNeXtTiny have built-in input normalization.
    return x


def gated_fusion(first, second, prefix, dim=512):
    """Learn sample-dependent softmax weights for two projected features."""
    p1 = layers.Dense(dim, name=f"{prefix}_projection_1")(first)
    p2 = layers.Dense(dim, name=f"{prefix}_projection_2")(second)
    joined = layers.Concatenate(name=f"{prefix}_concat")([p1, p2])
    gate = layers.Dense(256, activation="relu", name=f"{prefix}_gate_hidden")(joined)
    gate = layers.Dense(2, activation="softmax", name=f"{prefix}_gate")(gate)
    # Slicing via Keras ops avoids anonymous Lambda serialization for the gate.
    w1 = layers.Reshape((1,), name=f"{prefix}_w1")(keras.ops.take(gate, 0, axis=1))
    w2 = layers.Reshape((1,), name=f"{prefix}_w2")(keras.ops.take(gate, 1, axis=1))
    return layers.Add(name=f"{prefix}_fused")([
        layers.Multiply()([p1, w1]), layers.Multiply()([p2, w2])
    ])


def build_model(model_key, size=224, unfreeze_last=30, projection_dim=512):
    names = MODELS[model_key]
    inputs = keras.Input(shape=(size, size, 3), name="fundus_image")
    features = []
    for index, name in enumerate(names):
        backbone_class = getattr(keras.applications, name)
        backbone = backbone_class(weights="imagenet", include_top=False,
                                  input_shape=(size, size, 3))
        backbone._name = f"backbone_{index}_{name.lower()}"
        for layer in backbone.layers[:-unfreeze_last] if unfreeze_last else backbone.layers:
            layer.trainable = False
        # Preserve notebook behavior: backbone runs in inference mode (BN frozen).
        x = backbone(backbone_input(inputs, name), training=False)
        features.append(layers.GlobalAveragePooling2D(name=f"pool_{index}")(x))
    fused = features[0]
    for index, feature in enumerate(features[1:], start=1):
        fused = gated_fusion(fused, feature, f"fusion_{index}", projection_dim)
    x = layers.BatchNormalization()(fused)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    output = layers.Dense(NUM_CLASSES, activation="softmax", name="diagnosis")(x)
    return keras.Model(inputs, output, name=f"gated_{model_key.replace('-', '_')}")


def specificity(cm):
    result = []
    for i in range(NUM_CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        result.append(float(tn / (tn + fp)) if tn + fp else 0.0)
    return np.array(result)


def evaluate(model, test_df, test_ds, out_dir):
    proba = model.predict(test_ds, verbose=1)
    true = test_df.diagnosis.to_numpy(dtype=np.int32)
    pred = np.argmax(proba, axis=1)
    cm = confusion_matrix(true, pred, labels=np.arange(NUM_CLASSES))
    sensitivity = recall_score(true, pred, average=None, labels=np.arange(NUM_CLASSES), zero_division=0)
    spec = specificity(cm)
    metrics = {
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "precision_macro": float(precision_score(true, pred, average="macro", zero_division=0)),
        "recall_macro": float(np.mean(sensitivity)),
        "specificity_macro": float(np.mean(spec)),
        "f1_macro": float(f1_score(true, pred, average="macro", zero_division=0)),
        "gmean_macro": float(np.mean(np.sqrt(sensitivity * spec))),
        "mcc": float(matthews_corrcoef(true, pred)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(true, pred, weights="quadratic")),
    }
    try:
        metrics["auc_macro_ovr"] = float(roc_auc_score(
            true, proba, labels=np.arange(NUM_CLASSES), multi_class="ovr", average="macro"))
    except ValueError:
        metrics["auc_macro_ovr"] = None  # undefined if some classes absent
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "classification_report.txt").write_text(
        classification_report(true, pred, labels=np.arange(NUM_CLASSES), zero_division=0))
    pd.DataFrame(cm).to_csv(out_dir / "confusion_matrix.csv", index=False)
    pd.DataFrame({
        "Image Name": test_df.id_code.astype(str).to_numpy() + ".png",
        "Actual Label": true, "Predicted Label": pred,
        "Status": np.where(true == pred, "Correct", "Wrong"),
        "Confidence (%)": np.max(proba, axis=1) * 100,
    }).to_csv(out_dir / "test_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="APTOS train.csv")
    parser.add_argument("--images", type=Path, required=True, help="APTOS train_images directory")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="inceptionv3-efficientnetb3")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--unfreeze-last", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.unfreeze_last < 0:
        parser.error("--unfreeze-last must be nonnegative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    args.output.mkdir(parents=True, exist_ok=True)
    df = prepare_data(args.csv, args.images, args.output / "preprocessed", args.size)
    # Split records before batching/shuffling to prevent split leakage and ensure stable test order.
    train, heldout = train_test_split(df, test_size=0.30, stratify=df.diagnosis, random_state=args.seed)
    val, test = train_test_split(heldout, test_size=0.50, stratify=heldout.diagnosis, random_state=args.seed)
    train_ds = make_dataset(train, args.batch_size, args.size, training=True, seed=args.seed)
    val_ds = make_dataset(val, args.batch_size, args.size)
    test_ds = make_dataset(test, args.batch_size, args.size)
    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train.diagnosis.to_numpy())
    class_weights = dict(zip(classes.tolist(), weights.astype(float).tolist()))
    selected = list(MODELS) if args.model == "all" else [args.model]
    for key in selected:
        keras.backend.clear_session()
        out_dir = args.output / key
        out_dir.mkdir(parents=True, exist_ok=True)
        model = build_model(key, args.size, args.unfreeze_last)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])

        def schedule(epoch, lr):
            return lr * 0.1 if epoch > 0 and epoch % 10 == 0 else lr

        callbacks = [
            keras.callbacks.LearningRateScheduler(schedule),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                          restore_best_weights=True),
            keras.callbacks.CSVLogger(str(out_dir / "train_log.csv")),
        ]
        history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                            class_weight=class_weights, callbacks=callbacks)
        pd.DataFrame(history.history).to_csv(out_dir / "history.csv", index=False)
        model.save(out_dir / "model.keras")
        model.save_weights(out_dir / "model.weights.h5")
        evaluate(model, test, test_ds, out_dir)


if __name__ == "__main__":
    main()
