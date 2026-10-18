import os
from PIL import Image
from models.deepfake_detector import DeepfakeDetector
from models.xai_explainer import ViTGradCAM
import logging

logging.basicConfig(level=logging.INFO)

def create_dummy_image(path, size, color):
    img = Image.new('RGB', size, color=color)
    img.save(path)

def main():
    print("=" * 60)
    print("ORIGINX AI - COMPREHENSIVE PIPELINE TEST")
    print("=" * 60)

    # Prepare test directories
    os.makedirs("tests", exist_ok=True)
    os.makedirs("static/uploads", exist_ok=True)

    test_images = [
        {"name": "real_mock.jpg", "size": (256, 256), "color": "blue"},
        {"name": "fake_mock.jpg", "size": (512, 512), "color": "red"},
        {"name": "compressed_mock.jpg", "size": (256, 256), "color": "green", "quality": 10},
        {"name": "large_mock.png", "size": (1024, 1024), "color": "yellow"}
    ]

    for img_data in test_images:
        path = os.path.join("tests", img_data["name"])
        if not os.path.exists(path):
            img = Image.new('RGB', img_data["size"], color=img_data["color"])
            if "quality" in img_data:
                img.save(path, "JPEG", quality=img_data["quality"])
            else:
                img.save(path)

    detector = DeepfakeDetector()
    explainer = ViTGradCAM(detector)

    print("\nRunning tests...\n")

    for img_data in test_images:
        image_path = os.path.join("tests", img_data["name"])
        gradcam_path = os.path.join("static", "uploads", f"gradcam_{img_data['name']}")
        
        print("-" * 50)
        print(f"Testing image: {image_path}")

        # Test Prediction
        try:
            result = detector.predict(image_path)
            prediction = result["prediction"]
            confidence = result["confidence"]
            risk = result["risk"]
            local_region = result["local_strongest_region"]
            probs = result.get("class_probabilities", {})

            # Test Grad-CAM
            try:
                _, influential_region = explainer.generate(image_path, gradcam_path)
                gradcam_status = "SUCCESS"
            except Exception as e:
                gradcam_status = f"FAILED: {e}"
                influential_region = "None"

            print("\n" + "=" * 40)
            print("ORIGINX CUSTOM CNN IMAGE ANALYSIS")
            print("=" * 40)
            print(f"Probabilities: {probs}")
            print(f"Strongest Local Crop: {local_region}")
            print(f"Final Prediction: {prediction}")
            print(f"Final Confidence: {confidence:.2f}%")
            print(f"Risk Level: {risk}")
            print(f"Most Influential Region: {influential_region}")
            print(f"Grad-CAM: {gradcam_status}")
            print("=" * 40 + "\n")

        except Exception as e:
            print(f"Prediction failed: {e}")
            continue

if __name__ == "__main__":
    main()
