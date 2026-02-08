import argparse
import json

import numpy as np
import tensorflow as tf


def load_image(path, img_size):
    image = tf.keras.utils.load_img(path, target_size=img_size)
    array = tf.keras.utils.img_to_array(image)
    array = tf.expand_dims(array, axis=0)
    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    return array


def main():
    parser = argparse.ArgumentParser(description="Run inference with consistent preprocessing.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--class-names", required=True)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    with open(args.class_names) as f:
        class_names = json.load(f)

    image = load_image(args.image, (args.img_size, args.img_size))
    logits = model.predict(image)
    probs = tf.nn.softmax(logits, axis=1).numpy()[0]
    top_idx = int(np.argmax(probs))

    print(json.dumps({"prediction": class_names[top_idx], "confidence": float(probs[top_idx])}, indent=2))


if __name__ == "__main__":
    main()
