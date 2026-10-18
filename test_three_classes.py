import os
from models.deepfake_detector import DeepfakeDetector
from models.xai_explainer import ViTGradCAM

def run_tests():
    detector = DeepfakeDetector()
    explainer = ViTGradCAM(detector)

    dataset_base = r"C:\Users\24csa\OneDrive\REACT\OriginX_Model\dataset"
    classes = ["real", "manipulated", "fake"]

    print("=" * 60)
    print("TESTING 3-CLASS EVALUATION ON DATASET SAMPLES")
    print("=" * 60)

    for cls in classes:
        cls_dir = os.path.join(dataset_base, cls)
        if os.path.exists(cls_dir):
            files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if files:
                # Test multiple images per class
                for i in range(min(2, len(files))):
                    img_path = os.path.join(cls_dir, files[i])
                    res = detector.predict(img_path)
                    cam_path = os.path.join("static", "uploads", f"test_eval_gradcam_{cls}_{i}.jpg")
                    _, region = explainer.generate(img_path, cam_path)
                    print(f"\n[GROUND TRUTH: {cls.upper()}] - File: {files[i]}")
                    print(f"Prediction:   {res['prediction']}")
                    print(f"Confidence:   {res['confidence']}%")
                    print(f"Risk Level:   {res['risk']}")
                    print(f"Probabilities: REAL={res['class_probabilities']['real']}%, MANIPULATED={res['class_probabilities']['manipulated']}%, FAKE={res['class_probabilities']['fake']}%")
                    print(f"Forensic Indicator: {region}")
                    print(f"Grad-CAM saved: {cam_path}")

    print("\n" + "=" * 60)
    print("3-CLASS TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()
