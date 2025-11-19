import numpy as np
from scipy.optimize import minimize
import time

# Configuration
SEED = 42
SEQ_LENGTH = 10
HIDDEN_SIZE = 32
TRAIN_SPLIT = 0.8
MAX_ITER = 100

def generate_sequence(n=500000, seed=SEED):
    """Generate n random integers from 1 to 2^32-1"""
    np.random.seed(seed)
    return np.random.randint(1, 2**32, size=n, dtype=np.int64)

def preprocess_data(sequence):
    """Apply log1p and standardization"""
    # Apply log1p
    log_data = np.log1p(sequence.astype(np.float64))

    # Standardize
    mean = np.mean(log_data)
    std = np.std(log_data)
    standardized = (log_data - mean) / (std + 1e-8)

    return standardized, mean, std

def create_sliding_windows(data, seq_length=SEQ_LENGTH):
    """Create sliding windows from data"""
    n = len(data)
    X = np.zeros((n - seq_length, seq_length, 1))
    y = np.zeros(n - seq_length)

    for i in range(n - seq_length):
        X[i] = data[i:i+seq_length].reshape(-1, 1)
        y[i] = data[i+seq_length]

    return X, y

class ElmanRNN:
    """Elman (Simple) RNN implementation"""
    def __init__(self, input_size=1, hidden_size=HIDDEN_SIZE, output_size=1, seed=SEED):
        np.random.seed(seed)
        self.hidden_size = hidden_size

        # Xavier initialization
        self.Wxh = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.Whh = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.Why = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.bh = np.zeros((hidden_size,))
        self.by = np.zeros((output_size,))

    def forward(self, X):
        """
        Forward pass
        X: (batch_size, seq_length, input_size)
        Returns: predictions (batch_size,), cache for backward
        """
        batch_size, seq_length, _ = X.shape
        h = np.zeros((batch_size, seq_length + 1, self.hidden_size))

        for t in range(seq_length):
            h[:, t+1, :] = np.tanh(
                X[:, t, :] @ self.Wxh +
                h[:, t, :] @ self.Whh +
                self.bh
            )

        # Output from last hidden state
        y_pred = (h[:, -1, :] @ self.Why + self.by).flatten()

        cache = {'X': X, 'h': h}
        return y_pred, cache

    def backward(self, cache, dy):
        """
        Backward pass (BPTT)
        dy: (batch_size,) gradient of loss w.r.t. output
        Returns: gradients dict
        """
        X = cache['X']
        h = cache['h']
        batch_size, seq_length, _ = X.shape

        # Initialize gradients
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)

        # Gradient from output layer
        dy = dy.reshape(-1, 1)
        dWhy = h[:, -1, :].T @ dy
        dby = np.sum(dy, axis=0)

        # Backprop through time
        dh_next = dy @ self.Why.T

        for t in reversed(range(seq_length)):
            dh = dh_next
            dtanh = (1 - h[:, t+1, :]**2) * dh

            dWxh += X[:, t, :].T @ dtanh
            dWhh += h[:, t, :].T @ dtanh
            dbh += np.sum(dtanh, axis=0)

            dh_next = dtanh @ self.Whh.T

        return {
            'Wxh': dWxh,
            'Whh': dWhh,
            'Why': dWhy,
            'bh': dbh,
            'by': dby
        }

    def get_params(self):
        """Flatten all parameters into single vector"""
        return np.concatenate([
            self.Wxh.flatten(),
            self.Whh.flatten(),
            self.Why.flatten(),
            self.bh.flatten(),
            self.by.flatten()
        ])

    def set_params(self, params):
        """Set parameters from flattened vector"""
        idx = 0

        wxh_size = self.Wxh.size
        self.Wxh = params[idx:idx+wxh_size].reshape(self.Wxh.shape)
        idx += wxh_size

        whh_size = self.Whh.size
        self.Whh = params[idx:idx+whh_size].reshape(self.Whh.shape)
        idx += whh_size

        why_size = self.Why.size
        self.Why = params[idx:idx+why_size].reshape(self.Why.shape)
        idx += why_size

        bh_size = self.bh.size
        self.bh = params[idx:idx+bh_size].reshape(self.bh.shape)
        idx += bh_size

        by_size = self.by.size
        self.by = params[idx:idx+by_size].reshape(self.by.shape)

class GRU:
    """GRU (Gated Recurrent Unit) implementation"""
    def __init__(self, input_size=1, hidden_size=HIDDEN_SIZE, output_size=1, seed=SEED):
        np.random.seed(seed)
        self.hidden_size = hidden_size

        # Xavier initialization for all gates
        # Update gate
        self.Wxz = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.Whz = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.bz = np.zeros((hidden_size,))

        # Reset gate
        self.Wxr = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.Whr = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.br = np.zeros((hidden_size,))

        # Candidate hidden state
        self.Wxh = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.Whh = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.bh = np.zeros((hidden_size,))

        # Output
        self.Why = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.by = np.zeros((output_size,))

    def forward(self, X):
        """
        Forward pass
        X: (batch_size, seq_length, input_size)
        Returns: predictions (batch_size,), cache for backward
        """
        batch_size, seq_length, _ = X.shape
        h = np.zeros((batch_size, seq_length + 1, self.hidden_size))
        z = np.zeros((batch_size, seq_length, self.hidden_size))
        r = np.zeros((batch_size, seq_length, self.hidden_size))
        h_tilde = np.zeros((batch_size, seq_length, self.hidden_size))

        for t in range(seq_length):
            # Update gate
            z[:, t, :] = 1 / (1 + np.exp(-(
                X[:, t, :] @ self.Wxz +
                h[:, t, :] @ self.Whz +
                self.bz
            )))

            # Reset gate
            r[:, t, :] = 1 / (1 + np.exp(-(
                X[:, t, :] @ self.Wxr +
                h[:, t, :] @ self.Whr +
                self.br
            )))

            # Candidate hidden state
            h_tilde[:, t, :] = np.tanh(
                X[:, t, :] @ self.Wxh +
                (r[:, t, :] * h[:, t, :]) @ self.Whh +
                self.bh
            )

            # New hidden state
            h[:, t+1, :] = z[:, t, :] * h[:, t, :] + (1 - z[:, t, :]) * h_tilde[:, t, :]

        # Output from last hidden state
        y_pred = (h[:, -1, :] @ self.Why + self.by).flatten()

        cache = {'X': X, 'h': h, 'z': z, 'r': r, 'h_tilde': h_tilde}
        return y_pred, cache

    def backward(self, cache, dy):
        """
        Backward pass (BPTT)
        dy: (batch_size,) gradient of loss w.r.t. output
        Returns: gradients dict
        """
        X = cache['X']
        h = cache['h']
        z = cache['z']
        r = cache['r']
        h_tilde = cache['h_tilde']
        batch_size, seq_length, _ = X.shape

        # Initialize gradients
        dWxz = np.zeros_like(self.Wxz)
        dWhz = np.zeros_like(self.Whz)
        dbz = np.zeros_like(self.bz)
        dWxr = np.zeros_like(self.Wxr)
        dWhr = np.zeros_like(self.Whr)
        dbr = np.zeros_like(self.br)
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh = np.zeros_like(self.bh)
        dWhy = np.zeros_like(self.Why)
        dby = np.zeros_like(self.by)

        # Gradient from output layer
        dy = dy.reshape(-1, 1)
        dWhy = h[:, -1, :].T @ dy
        dby = np.sum(dy, axis=0)

        # Backprop through time
        dh_next = dy @ self.Why.T

        for t in reversed(range(seq_length)):
            dh = dh_next

            # Gradient w.r.t. h_tilde
            dh_tilde = dh * (1 - z[:, t, :])
            dtanh = (1 - h_tilde[:, t, :]**2) * dh_tilde

            dWxh += X[:, t, :].T @ dtanh
            dWhh += (r[:, t, :] * h[:, t, :]).T @ dtanh
            dbh += np.sum(dtanh, axis=0)

            # Gradient w.r.t. r
            dr = (dtanh @ self.Whh.T) * h[:, t, :]
            dsigmoid_r = r[:, t, :] * (1 - r[:, t, :]) * dr

            dWxr += X[:, t, :].T @ dsigmoid_r
            dWhr += h[:, t, :].T @ dsigmoid_r
            dbr += np.sum(dsigmoid_r, axis=0)

            # Gradient w.r.t. z
            dz = dh * (h[:, t, :] - h_tilde[:, t, :])
            dsigmoid_z = z[:, t, :] * (1 - z[:, t, :]) * dz

            dWxz += X[:, t, :].T @ dsigmoid_z
            dWhz += h[:, t, :].T @ dsigmoid_z
            dbz += np.sum(dsigmoid_z, axis=0)

            # Gradient to previous timestep
            dh_next = (
                dh * z[:, t, :] +
                dsigmoid_z @ self.Whz.T +
                dsigmoid_r @ self.Whr.T +
                (dtanh @ self.Whh.T) * r[:, t, :]
            )

        return {
            'Wxz': dWxz, 'Whz': dWhz, 'bz': dbz,
            'Wxr': dWxr, 'Whr': dWhr, 'br': dbr,
            'Wxh': dWxh, 'Whh': dWhh, 'bh': dbh,
            'Why': dWhy, 'by': dby
        }

    def get_params(self):
        """Flatten all parameters into single vector"""
        return np.concatenate([
            self.Wxz.flatten(), self.Whz.flatten(), self.bz.flatten(),
            self.Wxr.flatten(), self.Whr.flatten(), self.br.flatten(),
            self.Wxh.flatten(), self.Whh.flatten(), self.bh.flatten(),
            self.Why.flatten(), self.by.flatten()
        ])

    def set_params(self, params):
        """Set parameters from flattened vector"""
        idx = 0

        for attr in ['Wxz', 'Whz', 'bz', 'Wxr', 'Whr', 'br',
                     'Wxh', 'Whh', 'bh', 'Why', 'by']:
            param = getattr(self, attr)
            size = param.size
            setattr(self, attr, params[idx:idx+size].reshape(param.shape))
            idx += size

def compute_loss(model, X, y):
    """Compute MSE loss"""
    y_pred, _ = model.forward(X)
    loss = np.mean((y_pred - y)**2)
    return loss

def train_rnn(model, X_train, y_train, X_val, y_val, max_iter=MAX_ITER):
    """Train RNN using L-BFGS-B optimizer"""

    iteration = [0]
    losses = {'train': [], 'val': []}

    def objective(params):
        """Objective function for optimizer"""
        model.set_params(params)
        y_pred, cache = model.forward(X_train)
        loss = np.mean((y_pred - y_train)**2)

        # Compute gradients
        dy = 2 * (y_pred - y_train) / len(y_train)
        grads = model.backward(cache, dy)

        # Flatten gradients
        grad_vector = np.concatenate([g.flatten() for g in grads.values()])

        return loss, grad_vector

    def callback(params):
        """Callback to print progress"""
        iteration[0] += 1
        model.set_params(params)

        train_loss = compute_loss(model, X_train, y_train)
        val_loss = compute_loss(model, X_val, y_val)

        losses['train'].append(train_loss)
        losses['val'].append(val_loss)

        if iteration[0] % 10 == 0 or iteration[0] == 1:
            print(f"Iteration {iteration[0]}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")

    # Initial parameters
    x0 = model.get_params()

    print(f"Starting optimization with {len(x0)} parameters...")
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

    # Run optimizer
    result = minimize(
        objective,
        x0,
        method='L-BFGS-B',
        jac=True,
        callback=callback,
        options={'maxiter': max_iter, 'disp': True}
    )

    # Set final parameters
    model.set_params(result.x)

    return losses, result

def main():
    """Main execution function"""
    print("=" * 80)
    print("RNN COMPARISON: FULL COMPUTATION ON 500,000 SAMPLES")
    print("=" * 80)

    # Part 1: Data Generation and Preprocessing
    print("\n[PART 1] GENERATING AND PREPROCESSING DATA")
    print("-" * 80)

    print("Generating 500,000 random integers...")
    sequence = generate_sequence(n=500000)
    print(f"Generated sequence shape: {sequence.shape}")
    print(f"Sample values: {sequence[:5]}")

    print("\nPreprocessing data (log1p + standardization)...")
    data, mean, std = preprocess_data(sequence)
    print(f"Preprocessed data shape: {data.shape}")
    print(f"Mean: {mean:.6f}, Std: {std:.6f}")
    print(f"Sample preprocessed values: {data[:5]}")

    print("\nCreating sliding windows...")
    X, y = create_sliding_windows(data, seq_length=SEQ_LENGTH)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Total windows: {len(X)}")

    # Train/validation split
    split_idx = int(len(X) * TRAIN_SPLIT)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    print(f"\nTrain set: {len(X_train)} windows")
    print(f"Validation set: {len(X_val)} windows")

    # Part 2: Train Elman RNN
    print("\n" + "=" * 80)
    print("[PART 2] TRAINING ELMAN RNN")
    print("=" * 80)

    elman = ElmanRNN(input_size=1, hidden_size=HIDDEN_SIZE, output_size=1)
    print(f"Model parameters: {len(elman.get_params())}")

    start_time = time.time()
    elman_losses, elman_result = train_rnn(elman, X_train, y_train, X_val, y_val, max_iter=MAX_ITER)
    elman_time = time.time() - start_time

    elman_train_loss = compute_loss(elman, X_train, y_train)
    elman_val_loss = compute_loss(elman, X_val, y_val)

    print(f"\nElman RNN Training Complete!")
    print(f"Time: {elman_time:.2f} seconds")
    print(f"Final Train Loss: {elman_train_loss:.6f}")
    print(f"Final Validation Loss: {elman_val_loss:.6f}")

    # Part 3: Train GRU
    print("\n" + "=" * 80)
    print("[PART 3] TRAINING GRU")
    print("=" * 80)

    gru = GRU(input_size=1, hidden_size=HIDDEN_SIZE, output_size=1)
    print(f"Model parameters: {len(gru.get_params())}")

    start_time = time.time()
    gru_losses, gru_result = train_rnn(gru, X_train, y_train, X_val, y_val, max_iter=MAX_ITER)
    gru_time = time.time() - start_time

    gru_train_loss = compute_loss(gru, X_train, y_train)
    gru_val_loss = compute_loss(gru, X_val, y_val)

    print(f"\nGRU Training Complete!")
    print(f"Time: {gru_time:.2f} seconds")
    print(f"Final Train Loss: {gru_train_loss:.6f}")
    print(f"Final Validation Loss: {gru_val_loss:.6f}")

    # Part 4: Comparison
    print("\n" + "=" * 80)
    print("[PART 4] FINAL COMPARISON")
    print("=" * 80)

    print(f"\nElman RNN:")
    print(f"  Train Loss: {elman_train_loss:.6f}")
    print(f"  Validation Loss: {elman_val_loss:.6f}")
    print(f"  Training Time: {elman_time:.2f} seconds")

    print(f"\nGRU:")
    print(f"  Train Loss: {gru_train_loss:.6f}")
    print(f"  Validation Loss: {gru_val_loss:.6f}")
    print(f"  Training Time: {gru_time:.2f} seconds")

    if gru_val_loss < elman_val_loss:
        improvement = ((elman_val_loss - gru_val_loss) / elman_val_loss) * 100
        print(f"\n🏆 WINNER: GRU")
        print(f"   Improvement: {improvement:.2f}% lower validation loss")
    else:
        improvement = ((gru_val_loss - elman_val_loss) / gru_val_loss) * 100
        print(f"\n🏆 WINNER: Elman RNN")
        print(f"   Improvement: {improvement:.2f}% lower validation loss")

    print("\n" + "=" * 80)
    print("EXECUTION COMPLETE - ALL CALCULATIONS PERFORMED")
    print("=" * 80)

if __name__ == "__main__":
    main()
