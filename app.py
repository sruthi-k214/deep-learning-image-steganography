"""
app.py
Flask backend API for the Deep Learning-Powered Image Steganography project.

NOTE: This is reconstructed/cleaned from the project report's code screenshots.
The screenshots were partially cut off, so a few pieces (e.g. the tail end of
extract_gan, the /api/ml/embed and /api/ml/extract non-GAN routes) are stubbed
with TODOs — fill these in from your actual project source before pushing,
or delete the stubs if this repo already has the real files.
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
from dotenv import load_dotenv
from services.gan_stego import GANSteganography
from services.deep_stego import DeepSteganography
from services.steganalysis import SteganalysisDetector
import io

load_dotenv()

app = Flask(__name__)
CORS(app, origins=os.getenv('CORS_ORIGIN', 'http://localhost:8080'))

# Initialize services
gan_stego = GANSteganography()
deep_stego = DeepSteganography()
steganalysis = SteganalysisDetector()


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'ml-steganography'})


@app.route('/api/ml/embed/gan', methods=['POST'])
def embed_gan():
    """
    Embed data using GAN-based steganography.
    More secure and harder to detect than plain LSB.
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        if 'data' not in request.form:
            return jsonify({'error': 'No data provided'}), 400

        image_file = request.files['image']
        data = request.form['data']

        # Embed using GAN
        result_image = gan_stego.embed(image_file, data)

        # Return as image
        img_io = io.BytesIO()
        result_image.save(img_io, 'PNG')
        img_io.seek(0)

        return send_file(
            img_io,
            mimetype='image/png',
            as_attachment=True,
            download_name='secured-gan.png'
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/ml/extract/gan', methods=['POST'])
def extract_gan():
    """
    Extract data using GAN-based steganography.
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400

        image_file = request.files['image']

        # TODO: call gan_stego.extract(image_file) and return the recovered data.
        extracted_data = gan_stego.extract(image_file)
        return jsonify({'data': extracted_data})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/ml/embed', methods=['POST'])
def embed_deep():
    """
    Embed data using the plain CNN encoder (DeepSteganography).
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        if 'data' not in request.form:
            return jsonify({'error': 'No data provided'}), 400

        image_file = request.files['image']
        data = request.form['data']

        result_image = deep_stego.embed(image_file, data)

        img_io = io.BytesIO()
        result_image.save(img_io, 'PNG')
        img_io.seek(0)

        return send_file(
            img_io,
            mimetype='image/png',
            as_attachment=True,
            download_name='secured.png'
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/ml/extract', methods=['POST'])
def extract_deep():
    """
    Extract data using the plain CNN decoder (DeepSteganography).
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400

        image_file = request.files['image']
        extracted_data = deep_stego.extract(image_file)
        return jsonify({'data': extracted_data})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
