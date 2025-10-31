# DeepXplore

## 1 Project
This repository trains multiple ResNet50 variants on CIFAR-10 and runs DeepXplore-style differential testing to automatically surface suspicious/erroneous behavior (inputs on which models disagree). The pipeline is end-to-end reproducible: train → test → report.

## 2. Core Components

## 3. Environment Setup
It is recommended to use a conda environment 
data_module.py에서는 cifar10 관련 statistics를 활용하고 있음.

다른 데이터셋을 활용할 경우 통계 정보를 수정하는 것이 필요함.

```bash
# authorize to execute the code
chmod +x run_all.sh

# execute the code with basic setting
./main.sh

# examples: if you want to change the hyperparameters
LIGHT_EPOCHS=40 HEAVY_EPOCHS=80 SCRATCH_EPOCHS=120 \
NUM_SEEDS=200 TRANSFORMATION=occlusion OCCLUSION_SHAPE=12x12 \
./main.sh
```

main.sh: one-click end-to-end code (include model training)

test_code.py의 경우 훈련에 사용된 모델이 존재해야만 함.
