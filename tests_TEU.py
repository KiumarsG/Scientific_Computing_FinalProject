# In this file we will write the code for the testing stage of the CI/CD
# pipeline. Since the function in this branch are somewhat a part of the
# utility, the tests are only testing if the functions are working properly,
# and not the output of the functions.
import unittest
from train_evaluation import TrainEval
import torch
import torch.nn as nn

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
        self.non_linearity = nn.ReLU()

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

    def test_shape_and_loss(self):
        '''
        Here I will do the training step to get the trained model and the epoch loss data and test
        whether they make sense or not. For this to happen we need synthetic data which we can use
        numpy or math library in python, but instead for easier usage and less code I will just ask
        an AI to generate it (for a simple function like f(x)=x^2) for me and define the data 
        variables locally inside the function.
        '''
        synthetic_train_data = torch.tensor(
            [
                [0.0, 0.0],
                [0.2, 0.04],
                [0.4, 0.16],
                [0.6, 0.36],
                [0.8, 0.64]
            ]
        )
        synthetic_test_data = torch.tensor(
            [
                [0.9, 0.81]
            ]
        )
        dl = torch.utils.data.DataLoader(
            synthetic_train_data,
            batch_size=2,
            shuffle=True
        )
        test_dl = torch.utils.data.DataLoader(
            synthetic_test_data
        )


        wrapped_model = TrainEval(self.model, 
                                  self.optimizer, 
                                  dl,
                                  test_dl,
                                  self.criterion)
        wrapped_model_pinn = TrainEval(self.model, 
                                       self.optimizer, 
                                       dl,
                                       test_dl,
                                       self.criterion)
        self.model, epoch_data = wrapped_model.train_general(num_epochs=100)
        self.model_pinn, epoch_data_pinn = wrapped_model_pinn.train_pinn(num_epochs=100,
                                                                         init_condition=1.0,    #initial condition for f(x)=x^2
                                                                         init_condition_derivative=0.0)     #same as above line

        to_test_shape = self.model(synthetic_train_data[:, :-1]).shape
        to_test_shape_pinn = self.model_pinn(synthetic_train_data[:, :-1]).shape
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


if __name__ == '__main__':
    unittest.main(verbosity=2)