# ML Final Project
# Neural Network tuned with Genetic Algorithm
import random
import numpy as np

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

class NeuralNetwork:
    def __init__(self, min_hidden_layers=1, max_hidden_layers=4,
                 min_nodes=5, max_nodes=15, layers = None):
        self.inputs = None
        self.body = None
        self.fruit_pos = None
        self.direction = None
        self.inputs = None

        self.input_layer_size = 10 #number of features
        self.output_layer_size = 5 #number of Directions; FIXED
        
        #generate random NN architecture
        num_hidden = random.randint(min_hidden_layers, max_hidden_layers)
        hidden_layers = []
        for i in range(num_hidden):
            hidden_layers.append(random.randint(min_nodes, max_nodes))
        
        if layers is not None:
            self.layers = layers
        else:
            self.layers = [self.input_layer_size] + hidden_layers + [self.output_layer_size]
        
        
        #generate weights
        self.weights = []
        for i in range(len(self.layers)-1):
            #create a np array of weights, with each node pointing to each node in the next layer
            layer_weights = np.random.randn(self.layers[i], self.layers[i+1])
            self.weights.append(layer_weights)
        self.biases = []
        for i in range(len(self.layers)-1):
            self.biases.append(np.random.randn(self.layers[i+1]))

    def forward(self):
        inputs = np.array(self.inputs, dtype=float)
        for w, b in zip(self.weights, self.biases):
            inputs = sigmoid(np.dot(inputs, w) + b)
        return inputs #outputs

    def set_inputs(self,inputs):
        self.inputs = inputs

    def set_snake_pos(self, pos):
        self.snake_pos = pos

    def set_body(self, body):
        self.body = body

    def set_fruit_pos(self, fruit_pos):
        self.fruit_pos = fruit_pos
        
    def set_dir(self, direction):
        self.direction = direction

    def display(self):
        for i in range(len(self.layers)):
            print("layer:", i)
            print("weights:", self.weights[i-1])
            print("biases:", self.biases[i-1])
            
            
            



    



