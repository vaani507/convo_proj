
"""
TASK 5: DEEP NEURAL NETWORK FROM SCRATCH USING NUMPY

Hindi News Topic Classification

Layer convention:

Z[l] = W[l] @ A[l-1] + b[l]
A[l] = g[l](Z[l])

Backpropagation convention:

dZ[l] = dA[l] * g'[l](Z[l])
dW[l] = (1/m) * dZ[l] @ A[l-1].T
db[l] = (1/m) * sum(dZ[l], axis=1)

Output layer:
Softmax activation + Categorical Cross-Entropy loss.

Input shape:  (number of features, number of examples)
Output shape: (number of classes, number of examples)
"""

import numpy as np


class NumpyDNN:

   

    def __init__(
        self,
        layer_dims,
        activation="relu",
        initialization="he",
        learning_rate=0.01,
        seed=42
    ):


        self.layer_dims = layer_dims
        self.L = len(layer_dims) - 1

        self.activation_name = activation.lower()
        self.initialization = initialization.lower()

        self.learning_rate = learning_rate

        self.rng = np.random.default_rng(seed)

        self.W = {}
        self.b = {}

        self.initialize_parameters()

    

    def initialize_parameters(self):


        for l in range(1, self.L + 1):

            n_l = self.layer_dims[l]
            n_prev = self.layer_dims[l - 1]

            if self.initialization == "random":

                self.W[l] = (
                    self.rng.standard_normal((n_l, n_prev))
                    * 0.01
                )

            elif self.initialization == "xavier":

                self.W[l] = (
                    self.rng.standard_normal((n_l, n_prev))
                    * np.sqrt(1 / n_prev)
                )

            elif self.initialization == "he":

                self.W[l] = (
                    self.rng.standard_normal((n_l, n_prev))
                    * np.sqrt(2 / n_prev)
                )

            else:

                raise ValueError(
                    f"Unknown initialization: {self.initialization}"
                )

            self.b[l] = np.zeros((n_l, 1))

  

    def sigmoid(self, Z):

        Z = np.clip(Z, -500, 500)

        return 1 / (1 + np.exp(-Z))

    def tanh(self, Z):

        return np.tanh(Z)

    def relu(self, Z):

        return np.maximum(0, Z)

    def leaky_relu(self, Z):

        return np.where(Z > 0, Z, 0.01 * Z)



    def sigmoid_derivative(self, Z, A):

        return A * (1 - A)

    def tanh_derivative(self, Z, A):

        return 1 - A ** 2

    def relu_derivative(self, Z, A):

        return (Z > 0).astype(float)

    def leaky_relu_derivative(self, Z, A):

        return np.where(Z > 0, 1.0, 0.01)

  
    def activation(self, Z):

        if self.activation_name == "sigmoid":

            return self.sigmoid(Z)

        elif self.activation_name == "tanh":

            return self.tanh(Z)

        elif self.activation_name == "relu":

            return self.relu(Z)

        elif self.activation_name == "leaky_relu":

            return self.leaky_relu(Z)

        else:

            raise ValueError(
                f"Unsupported activation: {self.activation_name}"
            )

    def activation_derivative(self, Z, A):

        if self.activation_name == "sigmoid":

            return self.sigmoid_derivative(Z, A)

        elif self.activation_name == "tanh":

            return self.tanh_derivative(Z, A)

        elif self.activation_name == "relu":

            return self.relu_derivative(Z, A)

        elif self.activation_name == "leaky_relu":

            return self.leaky_relu_derivative(Z, A)

        else:

            raise ValueError(
                f"Unsupported activation: {self.activation_name}"
            )

  

    def softmax(self, Z):

       

        Z_shifted = Z - np.max(
            Z,
            axis=0,
            keepdims=True
        )

        exp_Z = np.exp(Z_shifted)

        return exp_Z / np.sum(
            exp_Z,
            axis=0,
            keepdims=True
        )

    

    def forward_propagation(self, X):

        

        cache = {}

        A = X

        cache["A0"] = X

        # Hidden layers
        for l in range(1, self.L):

            Z = (
                self.W[l] @ A
                + self.b[l]
            )

            A = self.activation(Z)

            cache[f"Z{l}"] = Z
            cache[f"A{l}"] = A

        # Output layer
        ZL = (
            self.W[self.L] @ A
            + self.b[self.L]
        )

        AL = self.softmax(ZL)

        cache[f"Z{self.L}"] = ZL
        cache[f"A{self.L}"] = AL

        return AL, cache



    def compute_loss(self, AL, Y):

       

        m = Y.shape[1]

        epsilon = 1e-12

        AL_clipped = np.clip(
            AL,
            epsilon,
            1 - epsilon
        )

        loss = -np.sum(
            Y * np.log(AL_clipped)
        ) / m

        return float(loss)

  

    def backward_propagation(self, X, Y, AL, cache):

       

        m = X.shape[1]

        gradients = {}

        # Output layer
        dZ = AL - Y

        for l in reversed(range(1, self.L + 1)):

            A_prev = cache[f"A{l-1}"]

            dW = (
                dZ @ A_prev.T
            ) / m

            db = np.sum(
                dZ,
                axis=1,
                keepdims=True
            ) / m

            gradients[f"dW{l}"] = dW
            gradients[f"db{l}"] = db

           
            if l > 1:

                dA_prev = (
                    self.W[l].T @ dZ
                )

                Z_prev = cache[f"Z{l-1}"]
                A_prev = cache[f"A{l-1}"]

                dZ = (
                    dA_prev
                    * self.activation_derivative(
                        Z_prev,
                        A_prev
                    )
                )

        return gradients


    def update_parameters(self, gradients):

        """
        Basic gradient descent:

        W[l] = W[l] - learning_rate * dW[l]

        b[l] = b[l] - learning_rate * db[l]
        """

        for l in range(1, self.L + 1):

            self.W[l] -= (
                self.learning_rate
                * gradients[f"dW{l}"]
            )

            self.b[l] -= (
                self.learning_rate
                * gradients[f"db{l}"]
            )

    

    def compute_accuracy(self, AL, Y):

        predictions = np.argmax(
            AL,
            axis=0
        )

        actual = np.argmax(
            Y,
            axis=0
        )

        return float(
            np.mean(predictions == actual)
        )

   

    def fit(
        self,
        X_train,
        Y_train,
        X_val=None,
        Y_val=None,
        epochs=50,
        batch_size=32,
        shuffle=True,
        verbose=True
    ):

        """
        Mini-batch gradient descent training.

        Returns:
            Dictionary containing:
                train_loss
                val_loss
                train_accuracy
                val_accuracy
        """

        m = X_train.shape[1]

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": []
        }

        for epoch in range(epochs):

            # Shuffle training examples
            if shuffle:

                permutation = self.rng.permutation(m)

                X_epoch = X_train[:, permutation]
                Y_epoch = Y_train[:, permutation]

            else:

                X_epoch = X_train
                Y_epoch = Y_train

            # Mini-batch training
            for start in range(0, m, batch_size):

                end = min(
                    start + batch_size,
                    m
                )

                X_batch = X_epoch[:, start:end]
                Y_batch = Y_epoch[:, start:end]

                # Forward propagation
                AL, cache = self.forward_propagation(
                    X_batch
                )

                # Backward propagation
                gradients = self.backward_propagation(
                    X_batch,
                    Y_batch,
                    AL,
                    cache
                )

                # Update parameters
                self.update_parameters(gradients)

            # Calculate complete training metrics
            train_probabilities, _ = (
                self.forward_propagation(X_train)
            )

            train_loss = self.compute_loss(
                train_probabilities,
                Y_train
            )

            train_accuracy = self.compute_accuracy(
                train_probabilities,
                Y_train
            )

            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)

            # Validation metrics
            if X_val is not None and Y_val is not None:

                val_probabilities, _ = (
                    self.forward_propagation(X_val)
                )

                val_loss = self.compute_loss(
                    val_probabilities,
                    Y_val
                )

                val_accuracy = self.compute_accuracy(
                    val_probabilities,
                    Y_val
                )

            else:

                val_loss = np.nan
                val_accuracy = np.nan

            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            if verbose:

                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Train Acc: {train_accuracy:.4f} | "
                    f"Val Acc: {val_accuracy:.4f}"
                )

        return history



    def predict_proba(self, X):

        """
        Returns class probabilities.

        Shape:
            (number of classes, number of examples)
        """

        probabilities, _ = self.forward_propagation(X)

        return probabilities

  

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return np.argmax(
            probabilities,
            axis=0
        )
