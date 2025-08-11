# LLM Code Generation Model

A custom language model trained for Python code generation using nanoGPT architecture.

## Project Structure
- `process_dataset.py`: Combines and processes multiple Python code datasets
- `train_tokenizer.py`: Trains a custom BPE tokenizer for the code
- `train.py`: Main training script using nanoGPT architecture
- `config/`: Configuration files for training
- `data/`: Directory containing training datasets

## Setup
```bash
# Install requirements
pip install -r requirements.txt

# Process datasets
python process_dataset.py

# Train tokenizer
python train_tokenizer.py

# Train model
python train.py config/train_codegen.py
```

## Hardware Requirements
- GPU: NVIDIA RTX 4060 8GB VRAM
- RAM: 16GB
- CPU: AMD Ryzen 7

## Training Data Sources
- flytech/python-codes-25k
- Vezora PyCode Alpaca
- Other Python code datasets