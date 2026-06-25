import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.densenet121()
model.classifier = nn.Linear(model.classifier.in_features, 2)
model.load_state_dict(torch.load("tb_densenet.pth", map_location=device))
model = model.to(device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((160,160)),
    transforms.ToTensor(),
])

# Hook for gradients
gradients = []
def save_gradients(module, grad_in, grad_out):
    gradients.append(grad_out[0])

# Hook for feature maps
features = []
def save_features(module, input, output):
    features.append(output)

# Register hooks (DenseNet last conv layer)
final_conv = model.features[-1]
final_conv.register_forward_hook(save_features)
final_conv.register_backward_hook(save_gradients)

def generate_gradcam(img_path, output_path):
    img = Image.open(img_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)

    output = model(input_tensor)
    pred_class = output.argmax().item()

    model.zero_grad()
    output[0, pred_class].backward()

    grads = gradients[0].cpu().data.numpy()[0]
    fmap = features[0].cpu().data.numpy()[0]

    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = np.maximum(cam, 0)
    cam = cam / cam.max()
    cam = cv2.resize(cam, (160,160))

    img_np = np.array(img.resize((160,160)))
    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    result = heatmap * 0.4 + img_np

    cv2.imwrite(output_path, result)
    print("Grad-CAM saved to", output_path)


# Example image (change path if needed)
generate_gradcam("dataset/test/TB/" + os.listdir("dataset/test/TB")[0],
                 "gradcam_tb.png")
