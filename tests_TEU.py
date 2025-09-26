# In this file we will write the code for the testing stage of the CI/CD
# pipeline. Since the function in this branch are somewhat a part of the
# utility, the tests are only testing if the functions are working properly,
# and not the output of the functions.
import unittest
from train_evaluation import TrainEval
from plotting import Plotting
import torch
import torch.nn as nn
import numpy as np

class DummyNN(nn.Module):
    '''
    In this class I will define a simple dummy neural network architecture so that I
    can check whether the train and evaluation function I defined in train_evaluation.py
    are giving me the correct output features (like shape), if the model would learn a bit
    or not.
    '''

    def __init__(self):
        super().__init__()

        self.simple_layer = nn.Linear(in_features=1,
                                      out_features=5)
        self.hidden_layer = nn.Linear(in_features=5,
                                      out_features=1)
        self.non_linearity = nn.Tanh()

    def forward(self, x):
        return self.non_linearity(self.hidden_layer(self.simple_layer(x)))
    

class TestUtilities(unittest.TestCase):
    '''
    This class contains the tests for the functions I defined in both the train_evaluation.py
    and in the plotting.py.
    '''

    def setUp(self):
        '''
        Here I will set up some dummy data and a dummy model that I have defined the architecture 
        above in the DummyNN class.
        '''
        self.dummy_input = 1
        self.num_samples = 5

        self.model = DummyNN()
        self.optimizer = torch.optim.SGD(params=self.model.parameters(),
                                         lr=0.01)
        self.criterion = nn.MSELoss()

        self.synthetic_train_data = torch.tensor(
            [
                [0.0, 0.0],
                [0.2, 0.04],
                [0.4, 0.16],
                [0.6, 0.36],
                [0.8, 0.64]
            ]
        )
        self.synthetic_test_data = torch.tensor(
            [
                [0.9, 0.81]
            ]
        )

        # DataLoaders
        self.dl = torch.utils.data.DataLoader(
            self.synthetic_train_data,
            batch_size=2,
            shuffle=True
        )
        self.test_dl = torch.utils.data.DataLoader(
            self.synthetic_test_data
        )

        self.wrapped_model = TrainEval(self.model,
                                       self.optimizer,
                                       self.dl,
                                       self.test_dl,
                                       self.criterion,
                                       device=True)

        self.wrapped_model_pinn = TrainEval(self.model,
                                            self.optimizer,
                                            self.dl,
                                            self.test_dl,
                                            self.criterion,
                                            device=True)

    def test_shape_and_loss(self):
        '''
        Here I will do the training step to get the trained model and the epoch loss data and test
        whether they make sense or not. For this to happen we need synthetic data which we can use
        numpy or math library in python, but instead for easier usage and less code I will just ask
        an AI to generate it (for a simple function like f(x)=x^2) for me and define the data 
        variables locally inside the function.
        '''
        self.model, epoch_data, timer = self.wrapped_model.train_general(num_epochs=100)
        self.model_pinn, epoch_data_pinn, timer = self.wrapped_model_pinn.train_pinn(
            num_epochs=100,
            init_condition=1.0,    #initial condition for f(x)=x^2
            init_condition_derivative=0.0,   #same as above line
            function_name='x^2'
            )

        to_test_shape = self.model(self.synthetic_train_data[:, :-1]).shape
        to_test_shape_pinn = self.model_pinn(self.synthetic_train_data[:, :-1]).shape
        first_loss = epoch_data[0]
        last_loss = epoch_data[-1]
        first_loss_pinn = epoch_data_pinn[0]
        last_loss_pinn = epoch_data_pinn[-1]

        self.assertTrue(
            to_test_shape == (self.num_samples, 1),
            f"output shape is {to_test_shape} which is incorrect"
        )
        self.assertLess(
            last_loss,
            first_loss,
            "loss did not decrease"
        )

        self.assertTrue(
            to_test_shape_pinn == (self.num_samples, 1),
            f"output shape is {to_test_shape_pinn} which is incorrect"
        )

        self.assertLess(
            last_loss_pinn,
            first_loss_pinn,
            "loss did not decrease"
        )

    def test_plots(self):
        '''
        This function will test whether the plot class I defined in plotting.py works fine. But
        since testing a plot function is different from testing a nummerical function, it requires
        different evaluations. I will explain what each of the lines do in the following.
        '''
        name = 'x^2'
        self.model, epoch_data, timer = self.wrapped_model.train_general(num_epochs=10)
        plotter = Plotting(self.model,
                           epoch_data,
                           self.synthetic_train_data,
                           function_name=name,
                           num_var=1)
        

        #first I will define a variable for each of the plots
        fig, axes = plotter.plot_loss()
        loss_axis = axes[0]
        fig, axes = plotter.plot_graphs()
        graphs_axis = axes[1]

        # in the following I will test the functionality of the plot for the loss curve
        self.assertEqual(          # checks if the title is correct
            loss_axis.get_title(), 
            'Training loss curve'
            )
        self.assertEqual(          # checks how many lines are in this graph (should be only the loss curve)
            len(loss_axis.lines),
            1
        )
        self.assertEqual(          # checks that the first and the only line in the plot is the loss curve
            loss_axis.lines[0].get_label(),
            'Training loss'
        )

        # in the following I will test the functionality of the plot for the graphs of 
        # the approximated and the original functions
        self.assertEqual(
            graphs_axis.get_title(),
            'Original function against the approximated'
        )
        self.assertEqual(          # should be two since there are two graphs plotted against each other
            len(graphs_axis.lines),
            2
        )
        # the following two assertions check the labels for the two graphs in the plot 
        self.assertEqual(
            graphs_axis.lines[0].get_label(),
            f'Original function, {name}'
        )
        self.assertEqual(
            graphs_axis.lines[1].get_label(),
            'Approximated function'
        )

    def test_evaluate(self):
        '''
        In this function I will test whether the evaluate method in the TrainEval class defined
        in the train_evaluation.py returns what we should expect from it to return, that is, a
        dictionary with three keys: 1.model 2.predictions 3.rmse loss.
        Since in 2 and in 3 the results are not fixed numbers we cannot test the numbers themselves,
        but only the data types and the existance of what we expect.
        '''
        results = self.wrapped_model.evaluate()
        # first check if results is a dictionary
        self.assertIsInstance(results, dict)
        # to check what the values corresponding to the three keys are
        self.assertIsInstance(results['targets'], (list, np.ndarray))
        self.assertIsInstance(results['predictions'], (list, np.ndarray))
        self.assertIsInstance(results['rmse loss'], (float, np.floating))

if __name__ == '__main__':
    unittest.main(verbosity=2)