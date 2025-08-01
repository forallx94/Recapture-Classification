#!/bin/bash

# =================================================================
# 모델 학습 자동화 스크립트
# 아래 변수들을 수정하여 원하는 모델과 하이퍼파라미터를 설정할 수 있습니다.
# =================================================================

# 학습할 모델 목록 (공백으로 구분)
MODELS=("efficientnet_b0" "efficientnet_b4" "efficientnet_v2_s" "mobilenet_v3_large")

# 사용할 손실 함수 목록 (공백으로 구분)
LOSSES=("cross_entropy" "focal_loss")

# 공통 하이퍼파라미터
BATCH_SIZE=64
EPOCHS=50
LEARNING_RATE=1e-4
PATIENCE=3
GPU_DEVICES="0,1,2" # 사용할 GPU ID (예: "0" 또는 "0,1")

# =================================================================
# 학습 실행 루프
# =================================================================

# 스크립트 실행 시작 시간 기록
start_time=$(date +%s)

echo "Starting multi-model training script..."
echo "Models to train: ${MODELS[@]}"
echo "Loss functions to use: ${LOSSES[@]}"
echo "-----------------------------------------------------------------"

# 모델과 손실 함수 조합으로 반복 실행
for model in "${MODELS[@]}"
do
    for loss in "${LOSSES[@]}"
    do
        echo "▶️  Training Start: Model[$model] | Loss[$loss]"
        echo "-----------------------------------------------------------------"

        # train.py 실행
        python train.py \
            --model "$model" \
            --loss "$loss" \
            --batch_size $BATCH_SIZE \
            --num_epochs $EPOCHS \
            --learning_rate $LEARNING_RATE \
            --patience $PATIENCE \
            --gpu_devices "$GPU_DEVICES"

        # 학습 중 오류가 발생하면 스크립트 중단
        if [ $? -ne 0 ]; then
            echo "❗️ Error occurred while training Model[$model] with Loss[$loss]."
            echo "Exiting script."
            exit 1
        fi

        echo "✅ Training Finished: Model[$model] | Loss[$loss]"
        echo "-----------------------------------------------------------------"
    done
done

# 스크립트 실행 종료 시간 기록 및 총 소요 시간 계산
end_time=$(date +%s)
total_seconds=$((end_time - start_time))
total_minutes=$((total_seconds / 60))

echo "🎉 All training sessions completed successfully!"
echo "Total execution time: ${total_minutes} minutes."
