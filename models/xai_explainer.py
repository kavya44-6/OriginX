import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt


class GradCAMHook:
    """
    Native PyTorch Hook-based Grad-CAM implementation for OriginXCNN.
    Hooks into the final convolutional layer (conv_block4[0]).
    Zero external heavy library dependencies.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate_heatmap(self, input_tensor, target_class=None):
        self.model.eval()
        self.gradients = None
        self.activations = None

        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        # Ensure requires_grad for gradient backpropagation
        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        output = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()

        score = output[0, target_class]
        self.model.zero_grad()
        score.backward(retain_graph=True)

        # Global average pooling of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()

        if np.max(cam) != np.min(cam):
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


class ViTGradCAM:
    """
    OriginX Grad-CAM Explainer for the custom CNN.
    Maintains full signature compatibility with the web application and app.py.
    """

    def __init__(self, detector):
        self.detector = detector
        self.model = detector.model
        self.device = detector.device
        self.target_layer = self.model.get_target_layer_for_gradcam()

    def generate(self, image_path, output_path):
        print("Starting OriginX CNN Grad-CAM explainability...")

        # 1. Load Original Image
        if hasattr(self.detector, 'load_image'):
            image_pil = self.detector.load_image(image_path)
        else:
            image_pil = Image.open(image_path).convert("RGB")

        orig_w, orig_h = image_pil.size
        original_np = np.array(image_pil)

        # 2. Preprocess Input Tensor
        input_tensor = self.detector.transform(image_pil).unsqueeze(0).to(self.device)

        # 3. Determine Predicted Class
        with torch.no_grad():
            logits = self.model(input_tensor)
            pred_class = torch.argmax(logits, dim=1).item()

        print(f"Grad-CAM target class index: {pred_class} ({self.detector.idx_to_class.get(pred_class, 'unknown')})")

        # 4. Generate Heatmap via Hooks
        hook_cam = GradCAMHook(self.model, self.target_layer)
        try:
            cam_2d = hook_cam.generate_heatmap(input_tensor, target_class=pred_class)
        finally:
            hook_cam.remove_hooks()

        # 5. Resize Heatmap to Match Original Image
        cam_resized = cv2.resize(cam_2d, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)

        # 6. Colormap Application & Blending
        heatmap_uint8 = (cam_resized * 255).astype(np.uint8)
        color_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        color_heatmap_rgb = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

        # Alpha blend (50% original image, 50% heatmap)
        display_img_np = original_np.astype(np.float32)
        blended = 0.5 * display_img_np + 0.5 * color_heatmap_rgb.astype(np.float32)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        # 7. Save Visualization
        output_folder = os.path.dirname(output_path)
        if output_folder:
            os.makedirs(output_folder, exist_ok=True)

        blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, blended_bgr)
        print(f"OriginX Grad-CAM overlay successfully saved: {output_path}")

        # 8. Forensic Region Detection
        influential_region = "Background / Global Image Features"
        smoothed_cam = cv2.GaussianBlur(cam_resized, (31, 31), 0)
        max_idx = np.argmax(smoothed_cam)
        cy_orig, cx_orig = np.unravel_index(max_idx, smoothed_cam.shape)

        faces = []
        if hasattr(self.detector, 'detect_faces'):
            faces = self.detector.detect_faces(original_np)

        if len(faces) > 0:
            largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
            fx, fy, fw, fh = largest_face

            if fx <= cx_orig <= fx + fw and fy <= cy_orig <= fy + fh:
                relative_y = (cy_orig - fy) / max(1.0, float(fh))
                if relative_y < 0.33:
                    influential_region = "Eyes / Forehead"
                elif relative_y < 0.66:
                    influential_region = "Nose / Cheeks"
                else:
                    influential_region = "Mouth / Chin"
            else:
                margin_x = int(fw * 0.2)
                margin_y = int(fh * 0.2)
                if (fx - margin_x) <= cx_orig <= (fx + fw + margin_x) and \
                   (fy - margin_y) <= cy_orig <= (fy + fh + margin_y):
                    influential_region = "Face Boundary / Perimeter"
                else:
                    influential_region = "Outer Face / Background"
        else:
            # Spatial quadrants
            h_half, w_half = orig_h / 2, orig_w / 2
            v_pos = "Upper" if cy_orig < h_half else "Lower"
            h_pos = "Left" if cx_orig < w_half else "Right"
            influential_region = f"{v_pos}-{h_pos} Feature Region"

        print("Most influential region identified:", influential_region)
        return output_path, influential_region


# Alias for explicit naming
OriginXGradCAM = ViTGradCAM