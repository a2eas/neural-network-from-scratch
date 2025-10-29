import numpy as np
import pandas as pd



class neuron1:
    def __init__(self, input_size , learning_rate=0.01):
        self.learning_rate = learning_rate
        self.input_size = input_size
        self.weights = np.random.rand(self.input_size)
        self.bias = np.random.rand(1)
    def feedforward(self, input_data):
        # Compute the output of the neuron
        self.input_data = input_data
        self.z = np.dot(self.weights, self.input_data) + self.bias
        return self.z
    def activation(self, z, function='relu'):
        # Apply activation function
        if function == 'relu':
            if z > 0:
                return z
            else:
                return 0
        if function == 'sigmoid':
            return 1 / (1 + np.exp(-z))

    def backpropagate(self, error):
        self.error = error
        # Update weights
        self.weights -= self.learning_rate * self.error * self.input_data
        # Update bias
        self.bias -= self.learning_rate * self.error
class NeuralNetwork:
    def __init__(self ,layers, learning_rate=0.01, activation='relu'):
        self.layers = layers
        self.learning_rate = learning_rate
        self.activation = activation
        self.neurons = []
        for i in range(len(layers) - 1):
            neuron = neuron1(input_size=layers[i], learning_rate=learning_rate)
            self.neurons.append(neuron)
    def feedforward(self, input_data):
        self.input_data = input_data
        for neuron in self.neurons:
            z = neuron.feedforward(self.input_data)
            self.input_data = neuron.activation(z, function=self.activation)
        return self.input_data
    def train(self, input_data, target_output, epochs):
        for epoch in range(epochs):
            losses = []
            for x, y in zip(input_data, target_output):
                output = self.feedforward(x)
                error = (output - y)
                losses.append(error**2)
                for neuron in reversed(self.neurons):
                    neuron.backpropagate(error)
            if epoch % 100 == 0:
                loss = np.mean(losses)
                print(f'Epoch {epoch}, Loss: {loss}')
    def predict(self, input_data):
        return self.feedforward(input_data)      
nn = NeuralNetwork(layers=[3,1,1], learning_rate=0.01, activation='relu')
X = np.array([
    [0, 0,0],
    [0, 1,0],
    [1, 0,0],
    [1, 1 ,1]
])
y = np.array([
    [0],
    [0],
    [0],
    [1]
])
nn.train(input_data=X, target_output=y, epochs=1000)
print("Prediction for input [1, 1,1]:", nn.predict(np.array([1, 1,1])))
