# Load Balancing for Function Offloading in Vehicular Edge/Cloud Networks

This project explores function offloading behavior in vehicular edge/cloud environments with a machine learning workflow based on synthetic data generation and neural network training.

## Project overview

- Developed a script for synthetic data generation representing offloaded functions.
- Trained a neural network model to predict execution time.
- Built an integrated setup for testing and evaluation.

## Repository contents

- `synthetic_data_generator.py`: Synthetic dataset generation script for offloading scenarios.
- `nn_dataset_per_tick.csv`: Generated dataset used for model training.
- `final_model_training.ipynb`: Notebook containing neural network training and evaluation pipeline.

## How to run

1. Create a Python environment.
2. Install required dependencies used in the script and notebook (for example: NumPy, Pandas, scikit-learn, TensorFlow/PyTorch, Matplotlib).
3. (Optional) Regenerate synthetic data:

```bash
python3 synthetic_data_generator.py
```

4. Open and run `final_model_training.ipynb` for training and testing.

## Notes

- The included CSV reflects generated synthetic data for this project version.
- You can adjust generator parameters in `synthetic_data_generator.py` to produce new scenarios.
