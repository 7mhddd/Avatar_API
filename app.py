from flask import Flask, request, jsonify, send_file
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch
import io

app = Flask(__name__)

# Load model (CPU compatible)
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

@app.route("/generate", methods=["POST"])
def generate():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = Image.open(request.files["image"]).convert("RGB")
    prompt = request.form.get(
        "prompt",
        "3D cartoon avatar, Pixar style, bright lighting, smooth skin, cute face"
    )

    result = pipe(prompt=prompt, image=image, strength=0.75, guidance_scale=7.5).images[0]

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    buf.seek(0)

    return send_file(buf, mimetype="image/png")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
