
"""
TASK 6: OPTIMIZATION ALGORITHMS FROM SCRATCH

Implemented:
1. Batch Gradient Descent
2. Stochastic Gradient Descent
3. Mini-Batch Gradient Descent
4. Momentum
5. RMSProp
6. Adam


"""

import numpy as np


class BaseOptimizer:

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def update(self, model, gradients, timestep):
        raise NotImplementedError




class BatchGD(BaseOptimizer):

    def update(self, model, gradients, timestep):

        for l in range(1, model.L + 1):

            model.W[l] -= (
                self.learning_rate * gradients[f"dW{l}"]
            )

            model.b[l] -= (
                self.learning_rate * gradients[f"db{l}"]
            )




class SGD(BaseOptimizer):

  

    def update(self, model, gradients, timestep):

        for l in range(1, model.L + 1):

            model.W[l] -= (
                self.learning_rate * gradients[f"dW{l}"]
            )

            model.b[l] -= (
                self.learning_rate * gradients[f"db{l}"]
            )



class MiniBatchGD(BaseOptimizer):

    

    def update(self, model, gradients, timestep):

        for l in range(1, model.L + 1):

            model.W[l] -= (
                self.learning_rate * gradients[f"dW{l}"]
            )

            model.b[l] -= (
                self.learning_rate * gradients[f"db{l}"]
            )




class Momentum(BaseOptimizer):

    def __init__(
        self,
        learning_rate=0.01,
        beta=0.9
    ):

        super().__init__(learning_rate)

        self.beta = beta
        self.velocity_W = {}
        self.velocity_b = {}

    def update(self, model, gradients, timestep):

        for l in range(1, model.L + 1):

            if l not in self.velocity_W:

                self.velocity_W[l] = np.zeros_like(model.W[l])
                self.velocity_b[l] = np.zeros_like(model.b[l])

            self.velocity_W[l] = (
                self.beta * self.velocity_W[l]
                + (1 - self.beta) * gradients[f"dW{l}"]
            )

            self.velocity_b[l] = (
                self.beta * self.velocity_b[l]
                + (1 - self.beta) * gradients[f"db{l}"]
            )

            model.W[l] -= (
                self.learning_rate * self.velocity_W[l]
            )

            model.b[l] -= (
                self.learning_rate * self.velocity_b[l]
            )



class RMSProp(BaseOptimizer):

    def __init__(
        self,
        learning_rate=0.001,
        beta=0.9,
        epsilon=1e-8
    ):

        super().__init__(learning_rate)

        self.beta = beta
        self.epsilon = epsilon

        self.squared_grad_W = {}
        self.squared_grad_b = {}

    def update(self, model, gradients, timestep):

        for l in range(1, model.L + 1):

            if l not in self.squared_grad_W:

                self.squared_grad_W[l] = np.zeros_like(model.W[l])
                self.squared_grad_b[l] = np.zeros_like(model.b[l])

            self.squared_grad_W[l] = (
                self.beta * self.squared_grad_W[l]
                + (1 - self.beta) * gradients[f"dW{l}"] ** 2
            )

            self.squared_grad_b[l] = (
                self.beta * self.squared_grad_b[l]
                + (1 - self.beta) * gradients[f"db{l}"] ** 2
            )

            model.W[l] -= (
                self.learning_rate
                * gradients[f"dW{l}"]
                / (
                    np.sqrt(self.squared_grad_W[l])
                    + self.epsilon
                )
            )

            model.b[l] -= (
                self.learning_rate
                * gradients[f"db{l}"]
                / (
                    np.sqrt(self.squared_grad_b[l])
                    + self.epsilon
                )
            )




class Adam(BaseOptimizer):

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):

        super().__init__(learning_rate)

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m_W = {}
        self.v_W = {}

        self.m_b = {}
        self.v_b = {}

    def update(self, model, gradients, timestep):

        for l in range(1, model.L + 1):

            if l not in self.m_W:

                self.m_W[l] = np.zeros_like(model.W[l])
                self.v_W[l] = np.zeros_like(model.W[l])

                self.m_b[l] = np.zeros_like(model.b[l])
                self.v_b[l] = np.zeros_like(model.b[l])

            # First moment estimates
            self.m_W[l] = (
                self.beta1 * self.m_W[l]
                + (1 - self.beta1) * gradients[f"dW{l}"]
            )

            self.m_b[l] = (
                self.beta1 * self.m_b[l]
                + (1 - self.beta1) * gradients[f"db{l}"]
            )

            
            self.v_W[l] = (
                self.beta2 * self.v_W[l]
                + (1 - self.beta2) * gradients[f"dW{l}"] ** 2
            )

            self.v_b[l] = (
                self.beta2 * self.v_b[l]
                + (1 - self.beta2) * gradients[f"db{l}"] ** 2
            )

            # Bias correction
            m_W_corrected = (
                self.m_W[l] / (1 - self.beta1 ** timestep)
            )

            m_b_corrected = (
                self.m_b[l] / (1 - self.beta1 ** timestep)
            )

            v_W_corrected = (
                self.v_W[l] / (1 - self.beta2 ** timestep)
            )

            v_b_corrected = (
                self.v_b[l] / (1 - self.beta2 ** timestep)
            )

            
            model.W[l] -= (
                self.learning_rate
                * m_W_corrected
                / (np.sqrt(v_W_corrected) + self.epsilon)
            )

            model.b[l] -= (
                self.learning_rate
                * m_b_corrected
                / (np.sqrt(v_b_corrected) + self.epsilon)
            )
