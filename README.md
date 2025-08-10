# Neural Networks for Handwritten Digit Recognition

This project implements a neural network to recognize handwritten digits (specifically zeros and ones) using both TensorFlow/Keras and NumPy implementations.

## Overview

The project demonstrates binary classification of handwritten digits using a three-layer neural network:
- **Input Layer**: 400 neurons (20x20 pixel images flattened)
- **Hidden Layer 1**: 25 neurons with sigmoid activation
- **Hidden Layer 2**: 15 neurons with sigmoid activation  
- **Output Layer**: 1 neuron with sigmoid activation

## Dataset

- **Source**: Subset of the MNIST handwritten digit dataset
- **Size**: 1000 training examples (500 zeros, 500 ones)
- **Format**: 20x20 pixel grayscale images flattened to 400-dimensional vectors
- **Labels**: Binary (0 for digit zero, 1 for digit one)

## Files Structure

```
cvp/
├── README.md                 # This file
├── ZerosAndOnes.ipynb       # Main implementation notebook
├── Untitled.ipynb           # Additional notebook
├── autils.py                # Utility functions for data loading
├── utils.py                 # Additional utility functions
├── public_tests.py          # Unit tests
├── data/                    # Dataset files
│   ├── X.npy               # Training features
│   └── y.npy               # Training labels
├── images/                  # Supporting images and diagrams
└── archive/                 # Archived files
```

## Implementation

### TensorFlow/Keras Implementation

```python
model = Sequential([
    tf.keras.Input(shape=(400,)),
    Dense(25, activation="sigmoid"),
    Dense(15, activation="sigmoid"),
    Dense(1, activation="sigmoid")
])

model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(),
    optimizer=tf.keras.optimizers.Adam(0.001),
)

model.fit(X, y, epochs=20)
```

### NumPy Implementation

The project also includes a manual implementation of the neural network using NumPy:

- `my_dense()`: Implements a single dense layer
- `my_sequential()`: Implements the full three-layer network
- Forward propagation with sigmoid activation

## Performance

After training for 20 epochs:
- **Accuracy**: ~99.9%
- **Loss**: ~0.023
- **Training Time**: ~1-2 seconds on CPU

## Key Learning Points

1. **Model Training**: Always train the model before making predictions
2. **Weight Initialization**: Neural networks start with random weights
3. **Forward Propagation**: Understanding how data flows through layers
4. **Activation Functions**: Using sigmoid for binary classification
5. **Loss Functions**: Binary cross-entropy for binary classification

## Common Issues and Solutions

### Issue: Poor Predictions
**Problem**: Getting random or incorrect predictions
**Solution**: Ensure the model is trained before making predictions

```python
# ❌ Wrong - using untrained model
predictions = model.predict(X)

# ✅ Correct - train first, then predict
model.fit(X, y, epochs=20)
predictions = model.predict(X)
```

### Issue: Deprecation Warnings
**Problem**: NumPy warnings about array conversion
**Solution**: Extract single elements before comparison

```python
# ❌ Wrong
my_yhat = int(my_prediction >= 0.5)

# ✅ Correct
my_yhat = int(float(my_prediction) >= 0.5)
```

## Requirements

- Python 3.7+
- TensorFlow 2.x
- NumPy
- Matplotlib
- Jupyter Notebook

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd cvp
```

2. Install dependencies:
```bash
pip install tensorflow numpy matplotlib jupyter
```

3. Run the notebooks:
```bash
jupyter notebook
```

## Usage

1. Open `ZerosAndOnes.ipynb` for the main implementation
2. Follow the cells in order to understand the implementation
3. **Important**: Make sure to run the training cell before making predictions
4. The notebook includes both TensorFlow and NumPy implementations

## Results

The model successfully learns to distinguish between handwritten zeros and ones:
- **Zeros**: Predicted with ~0.015 probability (correctly classified as 0)
- **Ones**: Predicted with ~0.96 probability (correctly classified as 1)

## Project Status

✅ **Completed Features**:
- Neural network implementation in TensorFlow/Keras
- Manual implementation in NumPy
- Data loading and preprocessing
- Model training and evaluation
- Visualization of results

🔄 **Current Focus**:
- Binary classification of handwritten digits (0 and 1)
- Understanding neural network fundamentals
- Comparing TensorFlow and NumPy implementations

## Contributing

Feel free to submit issues and enhancement requests!

## License

This project is part of a machine learning course assignment. 