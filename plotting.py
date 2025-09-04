import matplotlib.pyplot as plt
import numpy as np

class Plotting:
    '''
    This is a class that takes in the results of a model and uses them is several plots 
    (for example the loss curve).
    '''
    def __init__(self, model, epoch_data, synthetic_data, function_name):
        self.fig, self.axes = plt.subplots(1, 2, figsize=(10, 5))
        self.data = epoch_data
        self.model = model
        self.synthetic_data = synthetic_data
        self.name = function_name

    def plot_loss(self):
        self.axes[0].plot(range(1, len(self.data)+1),
                     self.data,
                     label='Training loss')
        self.axes[0].set_xlabel('Epoch')
        self.axes[0].set_ylabel('Loss')
        self.axes[0].set_title('Training loss curve')
        self.axes[0].legend()
        return self.fig, self.axes

    def plot_graphs(self):
        '''
        This function is used to plot the graph of the actual function against the 
        approximated. To do this, we can use the synthetic data (since it is already 
        drawn from the original function) or use the original function to produce
        data for plotting. The approximated function would use the same x-values 
        used for the original one and will predict values.
        '''
        model_preds = self.model(self.synthetic_data[:, :-1]).detach().numpy()
        synthetic_data = self.synthetic_data.detach().numpy()
        self.axes[1].plot(synthetic_data[:, :-1],
                             synthetic_data[:, -1],
                             label=f'Original function, {self.name}')
        self.axes[1].plot(synthetic_data[:, :-1],
                             model_preds,
                             label='Approximated function')
        self.axes[1].set_xlabel('x')
        self.axes[1].set_ylabel('y')
        self.axes[1].set_title('Original function against the approximated')
        self.axes[1].legend()
        return self.fig, self.axes
    
    def show(self):
        self.fig.show()