import io
import os
from PIL import Image
from app import app

def test_web_app():
    print("=" * 60)
    print("TESTING FLASK APPLICATION INTEGRATION")
    print("=" * 60)

    client = app.test_client()

    # 1. Test Home Page
    response = client.get("/")
    assert response.status_code == 200, f"Expected 200 on index, got {response.status_code}"
    print("[PASS] GET / -> HTTP 200")

    # 2. Test Image Upload Flow
    # Create test image in memory
    img_byte_arr = io.BytesIO()
    test_img = Image.new("RGB", (256, 256), color=(200, 100, 50))
    test_img.save(img_byte_arr, format="JPEG")
    img_byte_arr.seek(0)

    data = {
        "file": (img_byte_arr, "flask_integration_test.jpg"),
        "media_type": "image"
    }

    upload_response = client.post("/", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert upload_response.status_code == 200, f"Expected 200 on follow_redirects, got {upload_response.status_code}"
    print("[PASS] POST / (Image Upload) -> HTTP 200 (Redirect Followed to /result)")

    html_content = upload_response.get_data(as_text=True)

    # 3. Verify HTML contents
    assert "CONFIDENCE SCORE" in html_content, "Missing CONFIDENCE SCORE in result page"
    assert "OriginX Custom CNN" in html_content, "Missing OriginX Custom CNN model mention in result page"
    assert ("AUTHENTIC" in html_content or "DEEPFAKE" in html_content or "MANIPULATION" in html_content or "UNCERTAIN" in html_content), "Missing verdict in HTML"

    # Check that Grad-CAM was generated and saved
    gradcam_file = "static/uploads/gradcam_flask_integration_test.jpg"
    assert os.path.exists(gradcam_file), f"Expected Grad-CAM file {gradcam_file} to exist!"
    print(f"[PASS] Grad-CAM generated and saved at {gradcam_file}")

    # 4. Test PDF Report Download
    report_resp = client.get("/download_report/flask_integration_test.jpg?media_type=image&prediction=REAL&confidence=95.0&risk=LOW+RISK&region=Nose+/+Cheeks")
    assert report_resp.status_code == 200, f"Expected 200 on download_report, got {report_resp.status_code}"
    print("[PASS] GET /download_report -> HTTP 200 (PDF Generated and Downloadable)")

    print("\n" + "=" * 60)
    print("ALL FLASK INTEGRATION TESTS PASSED CLEANLY!")
    print("=" * 60)

if __name__ == "__main__":
    test_web_app()
