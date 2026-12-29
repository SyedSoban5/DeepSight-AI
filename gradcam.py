
import tensorflow as tf
import numpy as np
import cv2


def generate_gradcam(model, image_array):

    # Find the ResNet50 backbone by layer type
    base_model = next(
        (
            layer for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and "resnet50" in layer.name.lower()
        ),
        None
    )

    if base_model is None:
        raise ValueError(
            "ResNet50 backbone was not found in the model."
        )

    # Get final convolutional layer
    last_conv_layer = base_model.get_layer(
        "conv5_block3_out"
    )

    # Build Grad-CAM model
    grad_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    with tf.GradientTape() as tape:

        feature_maps, backbone_output = grad_model(
            image_array,
            training=False
        )

        # Pass through remaining classifier layers
        x = backbone_output

        found_backbone = False

        for layer in model.layers:

            if layer is base_model:
                found_backbone = True
                continue

            if found_backbone:
                if isinstance(layer, tf.keras.layers.Dropout):
                    x = layer(x, training=False)
                else:
                    x = layer(x)

        prediction = x

    gradients = tape.gradient(
        prediction,
        feature_maps
    )

    if gradients is None:
        raise ValueError(
            "Grad-CAM gradients could not be calculated."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    heatmap = tf.reduce_sum(
        feature_maps * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    heatmap = tf.nn.relu(heatmap)[0].numpy()

    heatmap = heatmap / (
        np.max(heatmap) + 1e-8
    )

    heatmap = cv2.resize(
        heatmap,
        (128, 128)
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    return heatmap
