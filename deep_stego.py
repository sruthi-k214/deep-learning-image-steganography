"""
deep_stego.py
CNN-based encoder-decoder steganography module.

NOTE: Reconstructed/cleaned from the project report's code screenshots. The
embed()/extract() wrapper methods referenced by app.py weren't visible in the
screenshots, so they're added below as thin wrappers around the encoder/decoder
+ the data<->image helpers, following the same pattern as the rest of the class.
Swap these for your real implementation if they differ.
"""

import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers


class DeepSteganography:
    """
    Deep learning based steganography using an encoder-decoder architecture.
    """

    def __init__(self):
        self.encoder = self._build_encoder()
        self.decoder = self._build_decoder()

        # Load pre-trained weights if available
        try:
            self.encoder.load_weights('models/encoder_weights.h5')
            self.decoder.load_weights('models/decoder_weights.h5')
        except Exception:
            print("Warning: Pre-trained models not found. Using random initialization.")

    def _build_encoder(self):
        """
        Build encoder network that embeds a secret into a cover image.
        """
        cover_input = layers.Input(shape=(None, None, 3), name='cover_image')
        secret_input = layers.Input(shape=(None, None, 3), name='secret_data')

        x = layers.Concatenate()([cover_input, secret_input])
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)

        # Output stego image
        output = layers.Conv2D(3, 3, padding='same', activation='sigmoid')(x)

        model = keras.Model(inputs=[cover_input, secret_input], outputs=output, name='encoder')
        return model

    def _build_decoder(self):
        """
        Build decoder network that extracts the secret from a stego image.
        """
        stego_input = layers.Input(shape=(None, None, 3), name='stego_image')

        x = layers.Conv2D(64, 3, padding='same', activation='relu')(stego_input)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)

        # Output recovered secret data
        output = layers.Conv2D(3, 3, padding='same', activation='sigmoid')(x)

        model = keras.Model(inputs=stego_input, outputs=output, name='decoder')
        return model

    def _data_to_image(self, data: str, shape: tuple) -> np.ndarray:
        """
        Convert text data to an image-shaped array so it can be fed to the encoder.
        """
        binary_data = ''.join(format(ord(c), '08b') for c in data)

        total_pixels = shape[0] * shape[1] * 3
        binary_data = binary_data[:total_pixels].ljust(total_pixels, '0')

        data_array = np.array([int(b) for b in binary_data], dtype=np.float32)
        data_array = data_array.reshape(shape[0], shape[1], 3)
        return data_array

    def _image_to_data(self, image: np.ndarray) -> str:
        """
        Convert an image-shaped array back into the original text data.
        """
        flat = image.flatten()
        binary_data = ''.join(['1' if x > 0.5 else '0' for x in flat])

        chars = []
        for i in range(0, len(binary_data), 8):
            byte = binary_data[i:i + 8]
            char_code = int(byte, 2)
            if char_code == 0:
                break
            chars.append(chr(char_code))

        return ''.join(chars)

    def embed(self, cover_image_file, data: str) -> Image.Image:
        """
        High-level helper: load a cover image, embed `data` into it,
        and return a PIL Image ready to send back to the client.
        """
        cover_img = Image.open(cover_image_file).convert('RGB')
        cover_arr = np.array(cover_img, dtype=np.float32) / 255.0

        secret_arr = self._data_to_image(data, cover_arr.shape)

        stego_arr = self.encoder.predict([
            np.expand_dims(cover_arr, axis=0),
            np.expand_dims(secret_arr, axis=0)
        ])[0]

        stego_arr = np.clip(stego_arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(stego_arr)

    def extract(self, stego_image_file) -> str:
        """
        High-level helper: load a stego image and recover the hidden text data.
        """
        stego_img = Image.open(stego_image_file).convert('RGB')
        stego_arr = np.array(stego_img, dtype=np.float32) / 255.0

        recovered_arr = self.decoder.predict(np.expand_dims(stego_arr, axis=0))[0]
        return self._image_to_data(recovered_arr)

    def train(self, cover_images, secret_images, epochs=50, batch_size=8):
        """
        Train the encoder and decoder together.
        """
        self.encoder.compile(optimizer='adam', loss='mse', metrics=['mae'])
        self.decoder.compile(optimizer='adam', loss='mse', metrics=['mae'])

        for epoch in range(epochs):
            # Train encoder: stego image should look like the cover image
            stego_images = self.encoder.predict([cover_images, secret_images])
            self.encoder.fit(
                [cover_images, secret_images],
                cover_images,
                batch_size=batch_size,
                epochs=1,
                verbose=0
            )

            # Train decoder: should extract the original secret from the stego image
            self.decoder.fit(
                stego_images,
                secret_images,
                batch_size=batch_size,
                epochs=1,
                verbose=0
            )

            print(f"Epoch {epoch + 1}/{epochs} completed")

        # Save weights
        self.encoder.save_weights('models/encoder_weights.h5')
        self.decoder.save_weights('models/decoder_weights.h5')
