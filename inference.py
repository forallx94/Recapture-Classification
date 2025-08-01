import os
import argparse
import re
import csv
from glob import glob
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

def get_model(model_name, num_classes):
    """
    지정된 모델 이름에 따라 모델 아키텍처와 추론용 변환을 반환합니다.
    추론 시점에는 사전 학습된 가중치를 사용하지 않고, 저장된 state_dict를 불러옵니다.
    대신, 해당 아키텍처에 맞는 표준 변환(크기 조정, 정규화)을 가져옵니다.
    """
    model = None
    weights = None
    image_size = 224  # 기본 이미지 크기

    # EfficientNet 계열 모델 설정
    if model_name.startswith('efficientnet'):
        model_map = {
            'efficientnet_b0': (models.efficientnet_b0, models.EfficientNet_B0_Weights, 224),
            'efficientnet_b1': (models.efficientnet_b1, models.EfficientNet_B1_Weights, 240),
            'efficientnet_b2': (models.efficientnet_b2, models.EfficientNet_B2_Weights, 260),
            'efficientnet_b3': (models.efficientnet_b3, models.EfficientNet_B3_Weights, 300),
            'efficientnet_b4': (models.efficientnet_b4, models.EfficientNet_B4_Weights, 380),
            'efficientnet_b5': (models.efficientnet_b5, models.EfficientNet_B5_Weights, 456),
            'efficientnet_b6': (models.efficientnet_b6, models.EfficientNet_B6_Weights, 528),
            'efficientnet_b7': (models.efficientnet_b7, models.EfficientNet_B7_Weights, 600),
            'efficientnet_v2_s': (models.efficientnet_v2_s, models.EfficientNet_V2_S_Weights, 384),
        }
        if model_name in model_map:
            model_func, weights_enum, size = model_map[model_name]
            weights = weights_enum.DEFAULT
            model = model_func(weights=None) # 가중치는 파일에서 불러오므로 None
            image_size = size
        
        if model:
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)

    # MobileNet 계열 모델 설정
    elif model_name.startswith('mobilenet_v3'):
        if model_name == 'mobilenet_v3_large':
            weights = models.MobileNet_V3_Large_Weights.DEFAULT
            model = models.mobilenet_v3_large(weights=None)
        elif model_name == 'mobilenet_v3_small':
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            model = models.mobilenet_v3_small(weights=None)
        
        if model:
            num_ftrs = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(num_ftrs, num_classes)
        image_size = 224

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # Get the transforms associated with the model architecture
    if weights:
        transform = weights.transforms()
    else: # Fallback for models without standard weights enum
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    return model, transform

def predict_folder(model, image_folder, transform, class_names, device):
    """
    지정된 폴더의 모든 이미지에 대해 Top-3 예측을 수행하고 결과를 반환합니다.
    """
    image_paths = glob(os.path.join(image_folder, "*.[jp][pn]g"))
    if not image_paths:
        print(f"No images found in '{image_folder}'. Check the path and file extensions.")
        return []

    print(f"Found {len(image_paths)} images in '{image_folder}'. Starting prediction...")
    
    results = []
    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor)
                if output.shape[1] != len(class_names):
                    print(f"- '{os.path.basename(img_path)}' -> Error: Output dimension ({output.shape[1]}) does not match number of classes ({len(class_names)}).")
                    continue

                probs = F.softmax(output, dim=1)
                
                # Get top 3 predictions
                top_k = min(3, len(class_names))
                confidences, preds = torch.topk(probs, top_k, dim=1)
                
                row = {'image_path': os.path.basename(img_path)}
                for i in range(top_k):
                    row[f'pred_{i+1}'] = class_names[preds[0, i].item()]
                    row[f'conf_{i+1}'] = f"{confidences[0, i].item()*100:.2f}%"
                results.append(row)

        except Exception as e:
            print(f"Could not process file {os.path.basename(img_path)} due to error: {e}")
    
    print("Prediction complete.")
    return results

def main(args):
    """메인 추론 프로세스를 실행합니다.""" 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 클래스 이름 자동 로드 (split_dataset 우선)
    class_names = []
    val_dir = os.path.join(args.split_data_dir, 'val')
    if os.path.isdir(val_dir):
        class_names = [d.name for d in os.scandir(val_dir) if d.is_dir()]
    
    if not class_names and os.path.isdir(args.data_dir):
        class_names = [d.name for d in os.scandir(args.data_dir) if d.is_dir()]

    if not class_names:
        print(f"Error: Could not find class subdirectories in '{val_dir}' or '{args.data_dir}'. Please check the paths.")
        return
    
    class_names.sort() # ImageFolder와 동일한 순서 보장
    print(f"Found classes: {class_names}")
    num_classes = len(class_names)

    # 모델 경로에서 모델 이름 자동 추출
    model_name_match = re.search(r'(.+?)_(cross_entropy|focal_loss)', os.path.basename(args.model_path))
    if not model_name_match:
        print(f"Error: Could not automatically determine model name from path '{args.model_path}'.")
        print("Please ensure the model file name is in the format '<model_name>_<loss_type>_epoch<number>.pth'.")
        return
    model_name = model_name_match.group(1)
    loss_type = model_name_match.group(2) # loss_type is not used for model creation, but for info
    print(f"Automatically detected model: {model_name} (trained with {loss_type} loss)")

    # 모델 로드
    model, transform = get_model(model_name, num_classes)
    
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Model '{model_name}' loaded from '{args.model_path}'.")
    except FileNotFoundError:
        print(f"Error: Model file not found at '{args.model_path}'.")
        return
    except RuntimeError as e:
        print(f"Error loading model state_dict: {e}")
        print("Please ensure the detected model name matches the architecture of the saved model.")
        return

    model.to(device)
    model.eval()

    # 예측 실행
    results = predict_folder(model, args.image_folder, transform, class_names, device)

    # 결과를 CSV 파일로 저장
    if results:
        # 출력 디렉토리 생성
        output_dir = os.path.dirname(args.output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        top_k = min(3, len(class_names))
        header = ['image_path']
        for i in range(top_k):
            header.extend([f'pred_{i+1}', f'conf_{i+1}'])

        with open(args.output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(results)
        print(f"Inference results saved to '{args.output_csv}'")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference on a folder of images and save results to a CSV file.')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model file (.pth). The model name is inferred from this path.')
    parser.add_`'--image_folder', type=str, default='data/test_data', help='Folder with images to predict.')
    parser.add_argument('--data_dir', type=str, default='data/new_dataset', help='Path to the source data directory to infer class names (fallback).')
    parser.add_argument('--split_data_dir', type=str, default='data/split_dataset', help='Path to the split data directory to infer class names.')
    parser.add_argument('--output_csv', type=str, default='output/inference_results.csv', help='Path to save the inference results CSV file.')

    args = parser.parse_args()
    main(args)
