import os
import shutil
from app import app

def test_image_analytics_page():
    print("=" * 60)
    print("VERIFYING DETAILED IMAGE ANALYTICS IN RESULT PAGE")
    print("=" * 60)

    client = app.test_client()
    dataset_base = r"C:\Users\24csa\OneDrive\REACT\OriginX_Model\dataset"

    samples = [
        {"class": "REAL", "path": os.path.join(dataset_base, "real", "real_0001.png")},
        {"class": "MANIPULATED", "path": os.path.join(dataset_base, "manipulated", "vid_001_frame_01.png")},
        {"class": "FAKE", "path": os.path.join(dataset_base, "fake", "ai_glide_0003.png")}
    ]

    for sample in samples:
        target_path = sample["path"]
        if not os.path.exists(target_path):
            print(f"Sample not found: {target_path}, skipping...")
            continue

        filename = os.path.basename(target_path)
        dest_path = os.path.join("static", "uploads", filename)
        shutil.copy2(target_path, dest_path)

        print(f"\n--- Testing sample [{sample['class']}] ({filename}) ---")
        response = client.get(f"/result/{filename}?media_type=image")
        assert response.status_code == 200, f"Expected 200, got {response.status_code}"

        html = response.get_data(as_text=True)

        # 1. Three-Class Probability Chart
        assert "Three-Class Probability Chart" in html, "Missing Three-Class Probability Chart"
        assert "Authentic (REAL)" in html, "Missing Authentic (REAL) bar"
        assert "Digital Manipulation" in html, "Missing Digital Manipulation bar"
        assert "AI-Generated (Synthetic)" in html, "Missing AI-Generated (Synthetic) bar"
        print("[PASS] 1. Three-Class Probability Chart rendered with all 3 classes")

        # 2. Detailed Prediction Summary & Risk Formulation
        assert "Empirical Risk Formulation" in html, "Missing Empirical Risk Formulation"
        assert "Risk Formula:" in html, "Missing Risk Formula definition"
        assert "Decision Threshold:" in html, "Missing Decision Threshold display"
        print("[PASS] 2. Prediction Summary & Risk Formulation rendered")

        # 3. Grad-CAM Explanation Section
        assert "Grad-CAM Explainability & Attention Analysis" in html, "Missing Grad-CAM explanation title"
        assert "Salient Feature Region:" in html, "Missing Salient Feature Region"
        assert "conv_block4[0]" in html, "Missing target layer conv_block4[0]"
        assert "Methodological Note:" in html, "Missing Grad-CAM methodological note"
        print("[PASS] 3. Grad-CAM Explanation & Disclaimer rendered")

        # 4. Multi-Criteria Forensic Scorecard
        assert "Multi-Criteria Forensic Scorecard" in html, "Missing Forensic Scorecard"
        assert "Decision Margin" in html, "Missing Decision Margin check"
        assert "Multi-Class Distribution Entropy" in html, "Missing Entropy check"
        assert "Local vs Global Spatial Consistency" in html, "Missing Spatial Consistency check"
        assert "Facial Geometry" in html and "Context Framing" in html, "Missing Facial Geometry check"
        assert "Calibrated Decision Threshold Validation" in html, "Missing Threshold check"
        print("[PASS] 4. Multi-Criteria Forensic Scorecard rendered with genuine metrics")

        # 5. Model Details Section
        assert "OriginX Custom CNN (Trained from Scratch)" in html, "Missing Custom CNN model name"
        assert "4-Stage ConvNet (Scratch)" in html, "Missing 4-Stage ConvNet architecture"
        assert "Temperature Scaling (T =" in html, "Missing Temperature Scaling details"
        assert "Completed" in html, "Missing Completed status"
        print("[PASS] 5. Model Details section rendered")

    print("\n" + "=" * 60)
    print("ALL IMAGE ANALYTICS VERIFICATIONS PASSED CLEANLY!")
    print("=" * 60)

if __name__ == "__main__":
    test_image_analytics_page()
