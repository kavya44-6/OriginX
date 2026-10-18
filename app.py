from flask import Flask, render_template, request, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from pathlib import Path
import logging
import os

from models.deepfake_detector import DeepfakeDetector
from models.xai_explainer import ViTGradCAM
from models.video_detector import VideoDetector
from models.audio_detector import AudioDetector
from utils.report_generator import ReportGenerator
from originx_video import detect_video

app = Flask(__name__)

# Load model once at startup
detector = DeepfakeDetector()
explainer = ViTGradCAM(detector)
video_detector = VideoDetector(detector, explainer)
audio_detector = AudioDetector()

UPLOAD_FOLDER = Path("static/uploads")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "mp4", "avi", "mov", "mp3", "wav", "m4a"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)
        
        media_type = request.form.get("media_type", "image")
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file.save(UPLOAD_FOLDER / filename)
            return redirect(url_for("result", filename=filename, media_type=media_type))
    return render_template("index.html")


@app.route("/result/<filename>", methods=["GET", "POST"])
def result(filename):
    if request.method == "POST" and "file" in request.files:
        file = request.files["file"]
        if file and file.filename != "" and allowed_file(file.filename):
            media_type = request.form.get("media_type", "image")
            new_filename = secure_filename(file.filename)
            file.save(UPLOAD_FOLDER / new_filename)
            return redirect(url_for("result", filename=new_filename, media_type=media_type))
        return redirect(url_for("index"))

    media_type = request.args.get("media_type") or request.form.get("media_type") or "image"
    file_path = UPLOAD_FOLDER / filename


    prediction = "UNKNOWN"
    confidence = 0.0
    risk = "UNKNOWN"
    gradcam_error = False
    gradcam_filename = None
    influential_region = "Unknown"
    detector_scores = None
    video_summary = None
    evidence_list = None
    attention_plot = None


    image_data = None

    # IMAGE
    if media_type == "image":
        try:
            result_data = detector.predict(str(file_path))
        except Exception as e:
            logging.error(f"Image analysis failed for {filename}: {e}")
            return render_template("index.html", error="Unable to read or process the image file. Please ensure it is a valid image.")

        prediction = result_data.get("prediction", "UNKNOWN")
        confidence = result_data.get("confidence", 0.0)
        risk = result_data.get("risk", "UNKNOWN")

        # Grad-CAM Generation
        gradcam_filename = f"gradcam_{filename}"
        gradcam_path = UPLOAD_FOLDER / gradcam_filename
        try:
            _, influential_region = explainer.generate(str(file_path), str(gradcam_path))
        except Exception as e:
            logging.error(f"Grad-CAM generation failed: {e}")
            gradcam_filename = None
            gradcam_error = True
            influential_region = "None"

        # Structured image analytics using genuinely computed custom CNN outputs
        real_p = float(result_data.get("class_probabilities", {}).get("real", 0.0))
        manip_p = float(result_data.get("class_probabilities", {}).get("manipulated", 0.0))
        fake_p = float(result_data.get("class_probabilities", {}).get("fake", 0.0))
        risk_score = round(manip_p + fake_p, 2)
        top_cls = result_data.get("top_class", "real")
        thresh_val = round(detector.thresholds.get(top_cls, 0.38) * 100.0, 1)
        thresh_status = "MET" if confidence >= thresh_val else "BELOW THRESHOLD"

        margin_val = float(result_data.get("margin", 0.0))
        entropy_val = float(result_data.get("entropy", 0.0))
        face_det = bool(result_data.get("face_detected", False))
        local_reg = result_data.get("local_strongest_region", "N/A")
        local_real_p = float(result_data.get("local_real_probability", 0.0))
        local_fake_p = float(result_data.get("local_fake_probability", 0.0))

        image_evidence = [
            {
                "check": "Decision Margin (Class Separation)",
                "result": "DECISIVE" if margin_val >= 0.30 else "BORDERLINE",
                "metric_val": f"ΔP = {margin_val:.2f}",
                "score": round((1.0 - min(1.0, margin_val)) * 100, 1),
                "detail": f"Probability separation between top-1 class ({prediction}) and runner-up is {margin_val * 100:.1f}%. A higher margin indicates clear feature distinction in the CNN embedding space."
            },
            {
                "check": "Multi-Class Distribution Entropy",
                "result": "LOW UNCERTAINTY" if entropy_val < 0.8 else ("MODERATE" if entropy_val < 1.2 else "HIGH UNCERTAINTY"),
                "metric_val": f"H = {entropy_val:.3f} bits",
                "score": round(min(100.0, (entropy_val / 1.585) * 100), 1),
                "detail": f"Shannon entropy across Real, Manipulated, and Fake distributions is {entropy_val:.3f} bits (max 1.585 bits). Lower entropy reflects high predictive certainty."
            },
            {
                "check": "Local vs Global Spatial Consistency",
                "result": "CORROBORATED" if (prediction == "REAL" and local_fake_p < 50) or (prediction != "REAL" and local_fake_p >= 50) else "DIVERGENT",
                "metric_val": f"Crop: {local_reg}",
                "score": round(local_fake_p, 1),
                "detail": f"Localized crop assessment on '{local_reg}' produced {local_fake_p:.1f}% forgery risk vs {local_real_p:.1f}% authentic probability, evaluating localized consistency."
            },
            {
                "check": "Facial Geometry & Context Framing",
                "result": "FACE LOCALIZED" if face_det else "GLOBAL SPATIAL GRID",
                "metric_val": "Skin Mask Contours" if face_det else "5-Quadrant Fallback",
                "score": 10.0 if face_det else 35.0,
                "detail": "Skin-tone HSV contour detection confirmed primary facial landmarks." if face_det else "No distinct facial contours detected; spatial quadrants were used to evaluate background and global structures."
            },
            {
                "check": "Calibrated Decision Threshold Validation",
                "result": "PASSED" if confidence >= thresh_val else "BORDERLINE",
                "metric_val": f"Threshold = {thresh_val:.0f}%",
                "score": 10.0 if confidence >= thresh_val else 65.0,
                "detail": f"Calibrated confidence of {confidence:.1f}% {('meets or exceeds' if confidence >= thresh_val else 'falls below')} the class-specific validation threshold ({thresh_val:.0f}%) tuned on the validation set."
            }
        ]

        image_data = {
            "real_probability": real_p,
            "manipulated_probability": manip_p,
            "fake_probability": fake_p,
            "risk_score": risk_score,
            "top_class": top_cls,
            "threshold": thresh_val,
            "threshold_status": thresh_status,
            "margin": margin_val,
            "entropy": entropy_val,
            "local_region": local_reg,
            "local_real": local_real_p,
            "local_fake": local_fake_p,
            "face_detected": face_det,
            "temperature": round(detector.temperature, 4),
            "evidence": image_evidence
        }

    # VIDEO
    elif media_type == "video":

        try:
            video_out_dir = UPLOAD_FOLDER / f"v_out_{filename}"
            video_out_dir.mkdir(parents=True, exist_ok=True)

            v_res = detect_video(str(file_path), output_dir=str(video_out_dir))

            prediction = v_res["verdict"]
            confidence = round(float(v_res["confidence"]) * 100.0, 2)

            fake_prob = float(v_res["fake_probability"])
            if prediction == "FAKE":
                risk = "HIGH RISK" if fake_prob >= 0.70 else "MEDIUM RISK"
            elif prediction == "REAL":
                risk = "LOW RISK"
            else:
                risk = "UNCERTAIN"

            # Parse Grad-CAM frames for visual display
            gradcam_frames = v_res.get("explainability", {}).get("gradcam_frames", [])
            if gradcam_frames and os.path.exists(gradcam_frames[0]):
                rel_path = os.path.relpath(gradcam_frames[0], start=str(UPLOAD_FOLDER))
                gradcam_filename = rel_path.replace("\\", "/")
            else:
                gradcam_filename = None
                gradcam_error = True

            # Parse Attention plot path
            attn_path = v_res.get("explainability", {}).get("attention_plot")
            if attn_path and os.path.exists(attn_path):
                rel_attn = os.path.relpath(attn_path, start=str(UPLOAD_FOLDER))
                attention_plot = rel_attn.replace("\\", "/")


            explanation_data = v_res.get("explanation", {})
            detector_scores = v_res.get("detector_scores", {})
            evidence_list = explanation_data.get("evidence", [])
            video_summary = explanation_data.get("summary", "")
            influential_region = f"Hypothesis: {explanation_data.get('fake_type_hypothesis', 'Deepfake Sequence Anomalies')}"

        except Exception as e:
            logging.error(f"Video analysis failed: {e}")
            prediction = "UNCERTAIN"
            confidence = 0.0
            risk = "ERROR"
            gradcam_error = True

    # AUDIO
    elif media_type == "audio":
        try:
            a_res = audio_detector.analyze_audio(str(file_path))
            prediction = a_res["prediction"]
            confidence = a_res["confidence"]
            risk = a_res["risk"]
            influential_region = a_res["influential_region"]
            gradcam_error = True # No spatial Grad-CAM image for pure audio
        except Exception as e:
            logging.error(f"Audio analysis failed: {e}")
            prediction = "UNCERTAIN"
            confidence = 0.0
            risk = "ERROR"
            gradcam_error = True

    return render_template(
        "result.html",
        filename=filename,
        gradcam_filename=gradcam_filename,
        gradcam_error=gradcam_error,
        influential_region=influential_region,
        media_type=media_type,
        prediction=prediction,
        confidence=confidence,
        risk=risk,
        detector_scores=detector_scores,
        video_summary=video_summary,
        evidence_list=evidence_list,
        attention_plot=attention_plot,
        image_data=image_data
    )



@app.route("/download_report/<filename>", methods=["GET", "POST"])
def download_report(filename):
    media_type = request.args.get("media_type") or request.form.get("media_type") or "image"
    prediction = request.args.get("prediction") or request.form.get("prediction") or "UNKNOWN"
    confidence = request.args.get("confidence") or request.form.get("confidence") or "0.0"
    risk = request.args.get("risk") or request.form.get("risk") or "UNKNOWN"
    region = request.args.get("region") or request.form.get("region") or "Unknown"


    report_pdf_name = f"OriginX_Report_{filename}.pdf"
    report_path = UPLOAD_FOLDER / report_pdf_name

    final_path = ReportGenerator.generate_pdf_report(
        filename=filename,
        media_type=media_type,
        prediction=prediction,
        confidence=confidence,
        risk=risk,
        influential_region=region,
        output_path=str(report_path)
    )

    return send_file(final_path, as_attachment=True)


if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )