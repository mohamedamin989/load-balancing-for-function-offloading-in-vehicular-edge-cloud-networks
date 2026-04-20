# Load Balancing for Function Offloading in Vehicular Edge/Cloud Networks

Master thesis project focused on learning-based execution-time prediction for offloaded functions in vehicular edge/cloud networks.

## Overview

The workflow models offloading scenarios through synthetic data generation, trains a neural model for execution-time prediction, and provides an integrated test setup.

## Key contributions

- Developed a synthetic-data generation script representing function offloading behavior.
- Trained a neural network model to predict execution time under varying offloading conditions.
- Built an integrated testing flow combining generated data and model evaluation.

## Tech stack

- Python
- TensorFlow
- NumPy / Pandas
- Jupyter Notebook

## Repository contents

- `synthetic_data_generator.py`: Synthetic dataset generation for offloading scenarios.
- `nn_dataset_per_tick.csv`: Generated dataset used for model training.
- `final_model_training.ipynb`: Notebook for model training and evaluation.

## Repro steps

1. Create and activate a Python environment.
2. Install dependencies used by the script and notebook (for example: NumPy, Pandas, scikit-learn, TensorFlow, Matplotlib).
3. (Optional) Regenerate dataset:

```bash
python3 synthetic_data_generator.py
```

4. Open and run `final_model_training.ipynb`.

## Notes

- The included CSV is the generated synthetic dataset used in this project version.
- You can modify generation parameters in `synthetic_data_generator.py` to create additional scenarios.
