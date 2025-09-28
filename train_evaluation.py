import torch
import numpy as np
from sklearn.metrics import root_mean_squared_error as RMSE
import time

class TrainEval:
    '''
    This is a class that recieves an NN model and turn it into an object.
    It contains training and evaluation attributes to make these processes easier to work with.
    Notice that we did not add the option of training on GPU since the model is small and CPU 
    would work just fine.
    '''

    def __init__(self, model, optimizer, dataloader, test_dataloader, criterion, device:bool):
        '''
        We create four objects, model (defined by the pytorch library), results (which will be 
        updated through training and evaluation processes), optimizer, dataloaders, 
        criterion (loss funtion) and device (a boolean indicating whether to access the gpu or not).
        '''
        self.optimizer = optimizer
        self.criterion = criterion
        self.data_loader = dataloader
        self.test_data_loader = test_dataloader
        if device:  #user wants to access gpu
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            else:
                print('gpu is not available right now...')
                self.device = torch.device('cpu')
        else:   #did not get permission to access gpu
            self.device = torch.device('cpu')
        self.model = model.to(self.device)
        self.results = {}


    def train_pinn(self, num_epochs, init_condition, init_condition_derivative, function_name):
        '''
        This is the training function used for the model but the loss and the whole method is based on
        PINN's. That's why there are derivatives calculated in each minibatch and the loss function is 
        defined via the sum of different losses dependent on these derivatives. Interestingly, we do
        not need to use the targets (y) in this method.
        '''
        s = time.process_time()
        epoch_data = []
        self.model.train()

        for epoch in range(num_epochs):
            average_epoch_loss = 0

            for idx, x in enumerate(self.data_loader):
                self.optimizer.zero_grad()

                # separating the features and the target in each of the minibatches
                y = x[:, -1].unsqueeze(1).to(self.device)
                X = x[:, :-1].to(self.device).requires_grad_(True)

                # calculating the prediction, the first derivative, the second derivative, the residuals
                # of it and the loss corresponding to them
                preds = self.model(X)
                if function_name in ['x^2', 'sin(x)']:
                    preds_dx = torch.autograd.grad(preds,
                                                   X,
                                                   grad_outputs=torch.ones_like(preds),
                                                   create_graph=True)[0]
                    preds_dx2 = torch.autograd.grad(preds_dx,
                                                    X,
                                                    grad_outputs=torch.ones_like(preds_dx),
                                                    create_graph=True)[0]

                    x_init = torch.tensor([[0.0]], 
                                          dtype=torch.float32, 
                                          device=self.device, 
                                          requires_grad=True)
            
                    # predict u(0) and u'(0)
                    preds0 = self.model(x_init)
                    preds0_dx = torch.autograd.grad(preds0, x_init, grad_outputs=torch.ones_like(preds0), create_graph=True)[0]
                    
                    # define scalar targets and calculate loss
                    ic_tensor = torch.tensor(init_condition, 
                                             dtype=torch.float32, 
                                             device=self.device)
                    ic_deriv_tensor = torch.tensor(init_condition_derivative, 
                                                   dtype=torch.float32, 
                                                   device=self.device)
                    
                    loss_ic = torch.mean((preds0 - ic_tensor) ** 2)
                    loss_ic_derivative = torch.mean((preds0_dx - ic_deriv_tensor) ** 2
                                                    )
                    if function_name == 'x^2':
                        residual = preds_dx2 - 2.0 
                    
                    else:
                        residual = preds_dx2 + torch.sin(X) 
                    
                elif function_name == 'sin(x)cos(y)':
                    total_grad = torch.autograd.grad(preds, 
                                                     X, 
                                                     grad_outputs=torch.ones_like(preds), 
                                                     create_graph=True)[0]
                    
                    # separate the first-order partials
                    u_x = total_grad[:, 0].unsqueeze(1)
                    u_y = total_grad[:, 1].unsqueeze(1)

                    # calculate the second-order partials (u_xx and u_yy)
                    u_xx = torch.autograd.grad(u_x, X, grad_outputs=torch.ones_like(u_x),
                                               create_graph=True)[0][:, 0].unsqueeze(1)
                    u_yy = torch.autograd.grad(u_y, X, grad_outputs=torch.ones_like(u_y),
                                               create_graph=True)[0][:, 1].unsqueeze(1) 

                    # PDE Residual: u_xx + u_yy = 0 (Laplace's Equation)
                    residual = u_xx + u_yy + 2*preds

                    x_init = torch.tensor([[0.0, 0.0]], dtype=torch.float32, 
                                          device=self.device, 
                                          requires_grad=True)
            
                    # predict u(0, 0) and Gradient vector at (0, 0)
                    preds0 = self.model(x_init)
                    preds0_grad = torch.autograd.grad(preds0, 
                                                      x_init, 
                                                      grad_outputs=torch.ones_like(preds0), 
                                                      create_graph=True)[0]
                    
                    # define vector targets and calculate loss
                    # init_condition_derivative should be a [1, 2] tensor (e.g., [[0.0, 0.0]])
                    ic_tensor = torch.tensor(init_condition,
                                             dtype=torch.float32, 
                                             device=self.device)
                    ic_deriv_tensor = torch.tensor(init_condition_derivative, 
                                                   dtype=torch.float32, 
                                                   device=self.device)
                    
                    loss_ic = torch.mean((preds0 - ic_tensor) ** 2)
                    
                    # Loss on the entire gradient vector: MSE( [u_x, u_y], [target_x, target_y] )
                    loss_ic_derivative = torch.mean((preds0_grad - ic_deriv_tensor) ** 2)


                loss_physics = torch.mean(residual**2)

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
        
        e = time.process_time()
        total_time = e - s
        return self.model, epoch_data, total_time


    def train_general(self, num_epochs):
        '''
        This train function just uses the architecture and loss_function given by the user to 
        approximate the original and explicit function.
        '''
        s = time.process_time()
        epoch_data = []
        self.model.train()

        for epoch in range(num_epochs):
            average_epoch_loss = 0

            for idx, x in enumerate(self.data_loader):
                self.optimizer.zero_grad()

                # separating the features and the target in each of the minibatches
                y = x[:, -1].unsqueeze(1).to(self.device)
                X = x[:, :-1].to(self.device)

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

        e = time.process_time()
        total_time = e - s
        return self.model, epoch_data, total_time
    
        
    def evaluate(self):
        '''
        This function will evaluate the performance of the newly trained model on the test_dataloader
        '''
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for idx, x in enumerate(self.test_data_loader):

                y = x[:, -1].unsqueeze(1).to(self.device)
                x = x[:, :-1].to(self.device)

                preds = self.model(x).squeeze()
                batch_loss = self.criterion(preds, y)

                total_loss += batch_loss.item()
                all_preds.append(preds.cpu().numpy())
                all_targets.append(y.squeeze().cpu().numpy())

        rmse = RMSE(all_preds, all_targets)
        self.results = {
            'model': self.model,
            'targets': all_targets,
            'predictions': all_preds,
            'rmse loss': rmse
        }

        return self.results