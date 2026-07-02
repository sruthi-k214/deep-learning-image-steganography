# Deep Learning–Powered Image Steganography for Key Security

A mini-project that hides an encrypted cryptocurrency private key inside a normal-looking
image, using AES encryption + a CNN encoder/decoder, so the key is both unreadable
**and** invisible.

---

## 1. Abstract

Cryptocurrency private keys are usually just stored in a file, wallet, or cloud — if that
file is found, the funds are gone. This project adds a second layer of defense: the key is
first **encrypted (AES)**, then **hidden inside a cover image** using a CNN-based
encoder/decoder (steganography), so an attacker doesn't even know a key exists in the
image. The output "stego image" looks identical to the original to the human eye.

## 2. Real-Time Use Case

- **Crypto wallet backup**: instead of storing `private_key.txt`, a user hides their key
  inside a normal photo (e.g., a vacation picture) and stores that photo in Google
  Photos/Drive. It looks like just another picture.
- **Secure key sharing**: send a teammate a "harmless" image over email/Slack instead of
  pasting a raw key in chat.
- **General pattern**: this same encrypt → embed → extract → decrypt pipeline works for
  *any* sensitive text (API keys, passwords, tokens), not just crypto keys.

## 3. How It Works (Simplified Flow)

```
Private Key
   → Validate/format key
   → Encrypt key (AES)
   → Embed encrypted key into cover image (CNN Encoder)
   → Stego Image (looks normal, key is hidden inside)
   → [store / send the image]
   → CNN Decoder extracts the encrypted key back out
   → Decrypt (AES)
   → Original Private Key recovered
```

Two CNNs are trained together:
- **Encoder**: takes (cover image + secret data) → outputs a stego image that looks like
  the cover image.
- **Decoder**: takes the stego image → outputs the hidden secret data back.

## 4. Tech Stack

| Layer | Tech |
|---|---|
| Frontend | React, JavaScript (ES6+), HTML/CSS |
| Backend | Python, Flask, Flask-CORS |
| Deep Learning | TensorFlow / Keras (CNN encoder-decoder) |
| Image Processing | OpenCV, Pillow (PIL), NumPy |
| Security | AES encryption (`cryptography` library) |

## 5. Core Skills This Project Demonstrates (mapped to Virtusa DS/ML Associate Engineer JD)

- **Python fundamentals** — OOP (classes for `DeepSteganography`, modules), file I/O, error handling
- **Deep Learning basics** — CNN architecture (Conv2D layers, encoder-decoder pattern), model training loop, loss/metrics (`mse`, `mae`)
- **Data preprocessing** — converting text ↔ binary ↔ image-array representation (`_data_to_image`, `_image_to_data`)
- **Applied ML libraries** — TensorFlow/Keras, NumPy, OpenCV
- **API development** — building REST endpoints with Flask (`/api/ml/embed`, `/api/ml/extract`)
- **Security fundamentals** — symmetric encryption (AES) as a preprocessing step before ML
- **End-to-end system thinking** — connecting a trained model to a usable web application

If you get asked about this project in an interview, the safest thing to describe from
real hands-on experience is: the CNN encoder-decoder design, why encryption happens
*before* embedding (defense in depth), and the Flask API layer — since those are the
parts you can explain line-by-line.

## 6. Future Enhancements

- Replace basic CNN with a **GAN-based** encoder-decoder for stronger, harder-to-detect embedding
- Add **AES-256 / hybrid (AES+RSA)** encryption instead of basic AES
- **Steganalysis resistance testing** (check if the hidden data is detectable by attack tools)
- Deploy on cloud (AWS/Azure) for scalable real-time use
- Mobile app version for on-the-go encode/decode
- Support hiding multiple keys / multiple data types in one image

## 7. Outcome / Summary

The system successfully encrypts a private key, embeds it into an image with no visible
distortion, and recovers the exact original key on extraction — no data loss. It shows how
combining **cryptography + deep learning** gives a more robust, "invisible" security layer
compared to plain encryption or plain steganography alone.

## 8. Project Structure (this repo)

```
├── app.py            # Flask backend API (routes for embed/extract)
├── deep_stego.py      # CNN encoder-decoder steganography logic
├── requirements.txt   # Python dependencies
└── README.md
```

## 9. Setup

```bash
pip install -r requirements.txt
python app.py
```

---
*Based on the project "Deep Learning-Powered Image Steganography for Key Security",
Aditya College of Engineering & Technology, published in IJRAR (Vol 13, Issue 2, 2026).*
