# Discrete Diffusion Language Models

This repository contains a from-scratch implementation of discrete diffusion language models, starting with a minimal implementation of D3PM (Discrete Denoising Diffusion Probabilistic Models, [Austin et al. 2021](https://arxiv.org/pdf/2107.03006)) and extending and specializing for MDLM (Masked Diffusion Language Models, [Sahoo et al. 2024](https://arxiv.org/pdf/2406.07524)).

## Structure of the repo
- `mdlm.py`: Defines the core MDLM class as a PyTorch Module. It requires three main components:
    - Base model (`models.py`): the neural network that predicts the denoised sequence given a noisy sequence at any timestep.
    - Noise schedule (`noise_schedule.py`): the noising mechanism that converts a clean sequence to noisy one required for forward and reverse process.
    - Sampler (`sampler.py`): the sampling strategy to generate timesteps and intermediate sequences.

    The implementation is agnostic of all these three component choices and can behave as either a D3PM or MDLM based on the above three choices.
- `models.py`: Defines the BERT-style neural architecture that supports the DLM.  
    TODO:
    - Add support for time embeddings.
- `noise_schedule.py`: Defines several popular choices for noise schedules and the parameter alpha.
- `sampler.py`: Handles every randomness associated in MDLM (except the initialization of base model's weights and dataset preparation), including the sampling of timesteps for forward/reverse process and the sampling of intermediate sequences based on model's predictions.
- `losses.py`: Defines classes to compute the diffusion loss to train the DLM.  
    TODO:
    - Currently includes only MDLM loss, implement other common loss functions from D3PM and others.
- `utils.py`: Miscellaneous functions used frequently across the codebase.
- `train.py`: Script to train a custom diffusion model by pulling together a dataset, a DLM model and a loss.
- `generate.py`: Generate tokens from a pretrained DLM by prompting with a prefill involving mask tokens.

## Instructions to run and generate
- Install requirements
    ```
    pip install -r requirements.txt
    pip install --pre --upgrade hydra-core              # Hydra 1.4 (pre-release version currently) is required 
    ```
- Train a model (hyperparameters are taken from `hyperparams.yaml` by default but can be overridden)
    ```
    python train.py \
        noise.alpha._target_=noise_schedule.Cosine \    # Overriding noise.alpha
        weights=checkpoints/Cosine                      # Overriding the directory path for storing weights
    ```
- Run inference on a pretrained model (hyperparameters are taken from `hyperparams.yaml` by default but can be overridden)
    ```
    python generate.py \
        noise.alpha._target_=noise_schedule.Cosine \    # Overrides need to be the same as during training
        weights=checkpoints/Cosine \                    # Overriding weights directory path
        +weightfile=epoch_30.pt \                       # Weights file (required argument)
        +'prefill="some inp[MASK]t as prefill"'         # Prefill input to the model (required argument)
        +length=20                                      # Length of output to be generated (required argument)
    ```

## LLM Usage
All code was ideated, designed and written by me from scratch and I take full responsibility of it.  
**Gemini** (in Google AI mode) and **ChatGPT** were used to resolve queries about the workings of PyTorch tensor indexing, Huggingface Tokenizers, Hydra, W&B and dataset cleaning libraries.  
**Gemini 4 Hydrogen** was prompted thrice to point out critical bugs in the entire codebase, which were all resolved by me manually.  
