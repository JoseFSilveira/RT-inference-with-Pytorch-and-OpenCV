AMBIENTE = "CUDA"  # "CUDA" ou "ROCM"
MODELO = "ResNet50" # "MobileNetV3", "ResNet50" ou "ResNet101"
BLEND_MASK = True

import os

if AMBIENTE == "ROCM":
    os.environ["HIP_VISIBLE_DEVICES"] = "0"

import cv2
import torch
import torch.nn.functional as F
import numpy as np
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

# HABILITAR PARA ROCM APENAS (GPU AMD)
if AMBIENTE == "ROCM":
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

# HABILITAR PARA CUDA APENAS (GPU NVIDIA)
if AMBIENTE == "CUDA":
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

print("Carregando PyTorch...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

# Importar modelo pre treinado do Pytorch Hub (pesos pré-treinados no COCO)
if MODELO == "MobileNetV3":
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    net = deeplabv3_mobilenet_v3_large(weights=weights).to(device).eval()
elif MODELO == "ResNet50":
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    net = deeplabv3_resnet50(weights=weights).to(device).eval()
elif MODELO == "ResNet101":
    weights = DeepLabV3_ResNet101_Weights.DEFAULT
    net = deeplabv3_resnet101(weights=weights).to(device).eval()
else:
    raise NameError(f"Modelo {MODELO} nao esta definido")
preprocess = weights.transforms()

# Cores para as 21 classes
np.random.seed(42)
colors = np.random.randint(0, 255, size=(21, 3), dtype=np.uint8)
# Força o fundo (classe 0) a ser preto para destacar os objetos e visitantes
colors[0] = [0, 0, 0] 

cv2.namedWindow(f'DeepLabV3 - {MODELO}', cv2.WINDOW_NORMAL)
cap = cv2.VideoCapture(0)

# Filtro temporal para suavizar as mascaras e reduzir o "flickering"
prev_mask = None
alpha = 0.6 if BLEND_MASK == True else 0.8

print("Câmera iniciada. Pressione 'q' para sair.")

with torch.inference_mode(): 
    while True:
        ret, frame = cap.read()
        if not ret: break

        # ==========================================
        # 2. INFERÊNCIA LIMPA
        # ==========================================
        # Converter BGR para RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Mudando formato da imagem para (C, H, W) e normalizando
        img_tensor = torch.from_numpy(frame_rgb.transpose((2, 0, 1)))
        input_tensor = preprocess(img_tensor).unsqueeze(0).to(device)

        # O DeepLabV3 devolve um dicionario. A chave 'out' tem o resultado final.
        output = net(input_tensor)['out']
        output = F.interpolate(output, size=(frame.shape[0], frame.shape[1]), mode='nearest')
        
        # Tirar a maior probabilidade (dimensão 1 e as 21 classes)
        preds = torch.argmax(output[0], dim=0).byte().cpu().numpy()

        # ==========================================
        # 3. PINTURA E SUAVIZACAO
        # ==========================================
        current_mask = colors[preds]

        if prev_mask is None:
            prev_mask = current_mask.astype(np.float32)
        
        smoothed_mask = cv2.addWeighted(current_mask.astype(np.float32), alpha, prev_mask, 1 - alpha, 0)
        prev_mask = smoothed_mask

        final_mask = smoothed_mask.astype(np.uint8)

        seg_show = cv2.addWeighted(frame, 0.7, final_mask, 0.6, 0) if BLEND_MASK == True else final_mask
        cv2.imshow(f'DeepLabV3 - {MODELO}', seg_show)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()