# DeepXplore

## 1 Project
This repository trains multiple ResNet50 variants on CIFAR-10 and runs DeepXplore-style differential testing to automatically surface suspicious/erroneous behavior (inputs on which models disagree). The pipeline is end-to-end reproducible: train → test → report.

## 2. Core Components
- **Model Training** (```trainer.py```)
    - Presets: ```resnet50_light```, ```resnet50_heavy```,```resnet50_scratch```.
    - CIFAR-10 loading, ```/255.0``` normalization (optional channel-wise standardizatio), common augmentations, LR scheduling, checkpoints.
    - Saves **Full Keras models** as ```.h5``` (architecture + weights).
- **DeepXplore Runner** (```run_deepxplore.py```)
    - Loads $\geq$ 2 models and performs differential strategy by combining a differential loss(encourage prediction disagreement) with a coverage loss (increase neuron activation coverage).
    - Emits per-case artifacts: original image, delta visualization, distances, and a machine-readable ```report.json```.
- **Coverage / Probing** (```coverage.py```)
    - Attaches probes to chosen layers (e.g. conv/block outputs) and computes coverage as the fraction of units exceeding a threshold.
- **Utilities**
    - ```data_module.py```: preprocessing and optional Z-score standardization,
    - ```model_factory.py```: model presets,
    - ```reporting.py```: json/png outputs for report,
    - ```test_code.py```: for smoke test with seed=5 for fast testing code,
    - ```bash.sh```: end-to-end runup code, including env construction, training, and DeepXplore.

## 3. Environment Setup
Conda environment is recommended. And this conda environment is build upon window system.
```bash
conda env create -f environment.yml
conda activate deepxplore
```
Notes
- For portability, avoid pinning a local prefix inside ```environment.yml```.
- Keep training and testing **preprocessing concsistent***.
- Environment will be installed automatically if you run the end-to-end runup code.

## 4. Quick Start
- **Smoke Test** (minimal, seed=5)

    Runs with at least two trained model; trains a small light preset if missing.
    ```bash
    python test_code.py --preset $PRESET
    ```
    Artifacts are written under ```./_smoke_results/``` (including ```report.json```).

- **Full Pipeline** (train 3 models $\rightarrow$ DeepXplore) 

    Creates and Updates the conda env, trains all presets, then runs differential testing.
    ```bash
    # authorize to execute the code
    chmod +x main.sh

    # execute the code with basic setting
    ./main.sh

    # examples: if you want to change the hyperparameters
    LIGHT_EPOCHS=40 HEAVY_EPOCHS=80 SCRATCH_EPOCHS=120 \
    NUM_SEEDS=200 TRANSFORMATION=occlusion OCCLUSION_SHAPE=12x12 \
    ./main.sh
    ```
    Models go to ```./trained_models/```; DeepXplore outputs to ```./suspicious_results_*/```.
    It is recommended to use a conda environment 

## 5. Manual Usage
```trainer.py```:
```bash
python trainer.py -- preset $PRESET
```
```run_deepxplore.py```:
```bash
python run_deepexplore.py \
    --weights "model_A:trained_models/resnet50_heavy.h5" \
    --weights "model_B:trained_models/resnet50_light.h5" \
    --weights "model_C:trained_models/resnet50_scratch.h5" \
    --num_seeds $NUM_SEEDS \
    --output_dir $OUTPUT_DIR \
    --report $REPORT \
    --strategy ${random,sequential} \
    --step_size $FLOAT \
    --max_iterations $INT \
    --diff_weight $FLOAT \
    --coverage_weight $FLOAT \
    --coverage_threshold $FLOAT \
    --target_model_index $INT \
    --transformation ${light,occlusion,blackout,none} \
    --occlusion_shape $HxW \
    --standardize
```

## 6. Script Arguments (for manual execution)
- ```--weights``` "NAME:PATH": repeatable; provide ≥2 models.
- ```--standardize```: use channel-wise z-score (dataset mean/std) instead of /255.0.
- ```--transformation```: input perturbation family used during search (e.g., occlusion).    
- ```--diff_weight```, ```--coverage_weight```: loss trade-off.
- ```--step_size```, ```--max_iterations```: search budget per seed.
- ```--strategy```: seed selection policy.

## 7. Training Results (Brief Results)
- ```resnet50_light```: 
- ```resnet50_heavy```:
- ```resnet50_scratch```: 

## 8. Notice
- I use statistics of CIFAR-10 at ```data_model.py```. If you change the datasets, strongly recommend to change the statistics.
- Trained model have to be exist to use test_code.py. I recommend you to change hyperparameters of training epochs to make a proxies of trained models to check the code briefly.