import os
import math
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.originx_cnn import build_model, OriginXCNN


class DeepfakeDetector:
    """
    OriginX Image Classifier using custom CNN trained strictly from scratch.
    
    Zero pretrained weights. Zero transfer learning.
    Classes:
      0 = fake (AI-generated / synthetic)
      1 = manipulated (spliced / deepfake face-swap)
      2 = real (authentic photograph)
    """

    def __init__(self, checkpoint_path=None, class_mapping_path=None, calibration_path=None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ckpt_dir = os.path.join(base_dir, "checkpoints")

        self.checkpoint_path = checkpoint_path or os.path.join(ckpt_dir, "best_model.pth")
        self.class_mapping_path = class_mapping_path or os.path.join(ckpt_dir, "class_mapping.json")
        self.calibration_path = calibration_path or os.path.join(ckpt_dir, "calibration.json")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading custom OriginX CNN onto device: {self.device}")

        # 1. Load Class Mapping
        if os.path.exists(self.class_mapping_path):
            with open(self.class_mapping_path, "r") as f:
                mapping = json.load(f)
            self.idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}
            self.class_to_idx = mapping.get("class_to_idx", {})
        else:
            self.idx_to_class = {0: "fake", 1: "manipulated", 2: "real"}
            self.class_to_idx = {"fake": 0, "manipulated": 1, "real": 2}

        self.num_classes = len(self.idx_to_class)

        # 2. Load Temperature Calibration Parameter
        self.temperature = 1.0
        if os.path.exists(self.calibration_path):
            try:
                with open(self.calibration_path, "r") as f:
                    calib_data = json.load(f)
                self.temperature = float(calib_data.get("temperature", 1.0))
            except Exception as e:
                print(f"Warning: Could not read calibration file: {e}")

        # 3. Class-specific Decision Thresholds
        self.thresholds = {
            "fake": 0.40,
            "manipulated": 0.34,
            "real": 0.38
        }

        # 4. Instantiate Model Architecture (From Scratch)
        self.model = build_model(num_classes=self.num_classes)

        # 5. Load Trained Checkpoint Weights
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Trained checkpoint not found at: {self.checkpoint_path}. "
                "Ensure best_model.pth is present in models/checkpoints/."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()
        print("Custom OriginX CNN model loaded successfully from trained checkpoint.")

        # 6. Standard Preprocessing Pipeline matching Training Exactly
        self.image_size = 224
        self.norm_mean = [0.485, 0.456, 0.406]
        self.norm_std = [0.229, 0.224, 0.225]
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
        ])

    def load_image(self, image_path):
        """
        Safely load image using PIL with OpenCV fallback for WebP and unsupported formats.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            return image
        except Exception:
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                raise ValueError(f"Could not read image file: {image_path}. File may be corrupted or unsupported format.")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(img_rgb)

    def detect_faces(self, img_np):
        """
        Face bounding box detector using skin mask contours with fallback to spatial crops.
        """
        try:
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            mask = cv2.inRange(hsv, lower_skin, upper_skin)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            h, w = img_np.shape[:2]
            min_face_area = (w * h) * 0.04
            face_boxes = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > min_face_area:
                    x, y, fw, fh = cv2.boundingRect(cnt)
                    aspect = float(fh) / max(1, fw)
                    if 0.6 <= aspect <= 2.0:
                        face_boxes.append((x, y, fw, fh))
            return face_boxes
        except Exception:
            return []

    def _analyze_image(self, image_pil):
        """
        Runs input image through custom CNN and returns calibrated class probabilities.
        """
        input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            # Calibrated logits via temperature scaling
            calib_logits = logits / self.temperature
            probs = F.softmax(calib_logits, dim=1)[0].cpu().numpy()

        prob_dict = {}
        for idx in range(self.num_classes):
            c_name = self.idx_to_class.get(idx, f"class_{idx}")
            prob_dict[c_name] = float(probs[idx])

        return prob_dict

    def compute_uncertainty(self, probs_dict):
        """
        Compute Shannon entropy and decision margin across multiclass probabilities.
        """
        vals = [max(1e-6, min(1.0 - 1e-6, p)) for p in probs_dict.values()]
        entropy = -sum(p * math.log2(p) for p in vals)
        sorted_p = sorted(probs_dict.values(), reverse=True)
        margin = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else 1.0
        return round(entropy, 4), round(margin, 4)

    def predict(self, image_path):
        """
        Main prediction method for image classification.
        Integrates custom CNN inference, calibration, 3-class mapping, and risk evaluation.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = self.load_image(image_path)
        img_np = np.array(image)

        # 1. Global Image Forward Pass
        global_probs = self._analyze_image(image)
        entropy, margin = self.compute_uncertainty(global_probs)

        # 2. Local Analysis (Faces or Spatial Crops)
        faces = self.detect_faces(img_np)
        crops = {}
        if len(faces) > 0:
            for idx, (fx, fy, fw, fh) in enumerate(faces):
                pad_w, pad_h = int(fw * 0.15), int(fh * 0.15)
                x1 = max(0, fx - pad_w)
                y1 = max(0, fy - pad_h)
                x2 = min(image.width, fx + fw + pad_w)
                y2 = min(image.height, fy + fh + pad_h)
                crops[f"face_{idx+1}"] = image.crop((x1, y1, x2, y2))
        else:
            width, height = image.size
            crop_w, crop_h = width // 2, height // 2
            crops = {
                "top_left": image.crop((0, 0, crop_w, crop_h)),
                "top_right": image.crop((width - crop_w, 0, width, crop_h)),
                "bottom_left": image.crop((0, height - crop_h, crop_w, height)),
                "bottom_right": image.crop((width - crop_w, height - crop_h, width, height)),
                "center": image.crop((width // 4, height // 4, width - width // 4, height - height // 4)),
            }

        local_results = []
        for name, crop_img in crops.items():
            crop_probs = self._analyze_image(crop_img)
            local_results.append({
                "region": name,
                "fake_prob": crop_probs.get("fake", 0.0),
                "manip_prob": crop_probs.get("manipulated", 0.0),
                "real_prob": crop_probs.get("real", 0.0)
            })

        # Strongest anomalous local crop (max fake + manipulated)
        strongest_crop = max(local_results, key=lambda x: x["fake_prob"] + x["manip_prob"])

        # 3. Multi-Class Decision & Threshold Evaluation
        p_fake = global_probs.get("fake", 0.0)
        p_manip = global_probs.get("manipulated", 0.0)
        p_real = global_probs.get("real", 0.0)

        # Determine top class
        top_class = max(global_probs, key=global_probs.get)
        top_prob = global_probs[top_class]

        # Class names mapping to uppercase labels
        CLASS_DISPLAY = {
            "fake": "FAKE",
            "manipulated": "MANIPULATED",
            "real": "REAL"
        }
        prediction = CLASS_DISPLAY.get(top_class, top_class.upper())

        # Risk level calculation: P(fake) + P(manipulated)
        forgery_risk = p_fake + p_manip
        if top_class == "real" and top_prob >= self.thresholds.get("real", 0.38):
            risk = "LOW RISK"
        elif forgery_risk >= 0.65 or top_prob >= 0.70:
            risk = "HIGH RISK"
        elif forgery_risk >= 0.35:
            risk = "MEDIUM RISK"
        else:
            risk = "LOW RISK"

        confidence_percent = round(top_prob * 100.0, 2)

        # Human-readable explanation
        status_text = "meets" if top_prob >= self.thresholds.get(top_class, 0.33) else "is borderline with"
        explanation = (
            f"The custom CNN classified this image as {prediction} with {confidence_percent:.1f}% calibrated confidence. "
            f"Calibrated probabilities: Authentic (REAL): {p_real * 100:.1f}%, Digital Manipulation: {p_manip * 100:.1f}%, "
            f"AI-Generated (Synthetic): {p_fake * 100:.1f}%. "
            f"The confidence {status_text} the class decision threshold. Overall risk level: {risk}."
        )

        return {
            "prediction": prediction,
            "confidence": confidence_percent,
            "risk": risk,
            "top_class": top_class,
            "class_probabilities": {k: round(v * 100.0, 2) for k, v in global_probs.items()},
            "calibrated_probabilities": {k: round(v * 100.0, 2) for k, v in global_probs.items()},
            "real_probability": round(p_real * 100.0, 2),
            "fake_probability": round((p_fake + p_manip) * 100.0, 2),
            "global_real_probability": round(p_real * 100.0, 2),
            "global_fake_probability": round((p_fake + p_manip) * 100.0, 2),
            "global_synthetic_probability": round(p_fake * 100.0, 2),
            "global_manipulated_probability": round(p_manip * 100.0, 2),
            "local_strongest_region": strongest_crop["region"],
            "local_real_probability": round(strongest_crop["real_prob"] * 100.0, 2),
            "local_fake_probability": round((strongest_crop["fake_prob"] + strongest_crop["manip_prob"]) * 100.0, 2),
            "entropy": entropy,
            "margin": margin,
            "face_detected": len(faces) > 0,
            "explanation": explanation
        }