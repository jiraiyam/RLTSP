# Reinforcement Learning for Time Series Prediction (RLTSP)

This project implements a Reinforcement Learning framework for Time Series Prediction (RLTSP) using PyTorch. The framework combines Temporal Graph Convolutional Networks (T-GCN) with Deep Q-Learning to predict and trade on time series data.

## Features

- **Temporal Graph Convolutional Networks (T-GCN)** for time series forecasting
- **Deep Q-Learning** for reinforcement learning-based trading decisions
- **Prioritized Experience Replay** for efficient learning
- **Modular architecture** for easy extension
- **Data loading utilities** for handling time series data

## Project Structure

```
RLTSP/
├── RLTSP.py            # Main implementation of the RLTSP framework
├── data_loader.py      # Data loading and preprocessing utilities
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd RLTSP
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Unix or MacOS:
   source venv/bin/activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Prepare your data**:
   - Modify `data_loader.py` to load your time series data
   - The data should be returned as a NumPy array

2. **Train the model**:
   ```bash
   python RLTSP.py
   ```

3. **Customize training parameters**:
   - Adjust hyperparameters in `RLTSP.py` (learning rate, batch size, etc.)
   - Modify the model architecture in the `OptimizedTemporalGraphConvLayer` and `OptimizedDQNAgent` classes

## Components

### 1. Data Loading (`data_loader.py`)
- `load_data()`: Loads training data
- `load_test_data()`: Loads test data for evaluation
- `generate_sample_data()`: Generates synthetic time series data for testing

### 2. Core Framework (`RLTSP.py`)
- `OptimizedTemporalGraphConvLayer`: Implements the T-GCN architecture
- `OptimizedPredictiveEnvironment`: Environment for reinforcement learning
- `OptimizedDQNAgent`: Implements the DQN agent with experience replay
- `OptimizedRLTSPFramework`: Main framework that ties everything together

## Configuration

You can modify the following parameters in `RLTSP.py`:

```python
# In the main block
window_size = 20         # Number of time steps to look back
forecast_horizon = 5     # Number of steps to forecast ahead
batch_size = 32          # Training batch size
episodes = 100           # Number of training episodes
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For any questions or suggestions, please open an issue on the GitHub repository.
