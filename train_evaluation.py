import torch
import numpy as np
from sklearn.metrics import root_mean_squared_error as RMSE

class TrainEval:
    '''
    This is a class that recieves an NN model and turn it into an object.
    It contains training and evaluation attributes to make these processes easier to work with.
    Notice that we did not add the option of training on GPU since the model is small and CPU 
    would work just fine.
    '''

    def __init__(self, model, optimizer, dataloader, test_dataloader, criterion):
        '''
        We create four objects, model (defined by the pytorch library), results (which will be 
        updated through training and evaluation processes), optimizer, dataloaders and 
        criterion (loss funtion).
        '''
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.data_loader = dataloader
        self.test_data_loader = test_dataloader
        self.results = {}


    def train_pinn(self, num_epochs, init_condition, init_condition_derivative):
        '''
        This is the training function used for the model but the loss and the whole method is based on
        PINN's. That's why there are derivatives calculated in each minibatch and the loss function is 
        defined via the sum of different losses dependent on these derivatives. Interestingly, we do
        not need to use the targets (y) in this method.
        '''
        epoch_data = []
        self.model.train()

        for epoch in range(num_epochs):
            average_epoch_loss = 0

            for idx, x in enumerate(self.data_loader):
                self.optimizer.zero_grad()

                # separating the features and the target in each of the minibatches
                y = x[:, -1].unsqueeze(1)
                X = x[:, :-1].clone().detach().requires_grad_(True)

                # calculating the prediction, the first derivative, the second derivative, the residuals
                # of it and the loss corresponding to them
                preds = self.model(X)
                preds_dx = torch.autograd.grad(preds,
                                              X,
                                              grad_outputs=torch.ones_like(preds),
                                              create_graph=True)[0]
                preds_dx2 = torch.autograd.grad(preds_dx,
                                              X,
                                              grad_outputs=torch.ones_like(preds_dx),
                                              create_graph=True)[0]
                residual = preds + preds_dx2
                loss_physics = torch.mean(residual**2)

                # calculating the same thing for the boundary conditions
                x_init = torch.tensor([0.0],
                                      requires_grad=True)
                preds0 = self.model(x_init)
                preds0_dx = torch.autograd.grad(preds0,
                                              x_init,
                                              grad_outputs=torch.ones_like(preds0),
                                              create_graph=True)[0]
                loss_ic = (preds0 - init_condition) ** 2
                loss_ic_derivative = (preds0_dx - init_condition_derivative) ** 2

                # total loss in minibatch
                net_loss_mb = loss_physics + loss_ic + loss_ic_derivative

                # using the optimizer for the backward pass
                net_loss_mb.backward()
                self.optimizer.step()

                # adding the batch loss to the total batch for the current epoch
                average_epoch_loss += net_loss_mb.item()
            
            # averaging the loss by dividing by the number of minibatches and saving it
            average_epoch_loss /= len(self.data_loader)
            epoch_data.append(average_epoch_loss)
        
        return self.model, epoch_data


    def train_general(self, num_epochs):
        '''
        This train function just uses the architecture and loss_function given by the user to 
        approximate the original and explicit function.
        '''
        epoch_data = []
        self.model.train()

        for epoch in range(num_epochs):
            average_epoch_loss = 0

            for idx, x in enumerate(self.data_loader):
                self.optimizer.zero_grad()

                # separating the features and the target in each of the minibatches
                y = x[:, -1].unsqueeze(1)
                X = x[:, :-1]

                # calculating the prediction
                preds = self.model(X)

                # total loss in minibatch
                loss_mb = self.criterion(preds, y)

                # using the optimizer for the backward pass
                loss_mb.backward()
                self.optimizer.step()

                # adding the batch loss to the total batch for the current epoch
                average_epoch_loss += loss_mb.item()
            
            # averaging the loss by dividing by the number of minibatches
            average_epoch_loss /= len(self.data_loader)
            epoch_data.append(average_epoch_loss)

        return self.model, epoch_data
    
        
    def evaluate(self):
        '''
        This function will evaluate the performance of the newly trained model on the test_dataloader
        '''
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []

        with self.model.no_grad():
            for idx, x in enumerate(self.test_data_loader):

                y = x[:, -1].unsqueeze(1)
                x = x[:, :-1]

                preds = self.model(x)
                batch_loss = self.criterion(preds, y)

                total_loss += batch_loss.item()
                all_preds = np.array(all_preds.extend(preds.numpy()))
                all_targets = np.array(all_targets.extend(y.numpy()))

        rmse = RMSE(all_preds, all_targets)
        self.results[self.model] = {
            'targets': all_targets,
            'predictions': all_preds,
            'rmse loss': rmse
        }

        return self.results