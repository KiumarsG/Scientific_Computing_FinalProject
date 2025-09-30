import matplotlib.pyplot as plt
import numpy as np

class Plotting:
    '''
    This is a class that takes in the results of a model and uses them is several plots 
    (for example the loss curve).
    '''
    def __init__(self, model, epoch_data, synthetic_data, function_name, num_var):
        self.threeD = True if num_var == 2 else False
        if not self.threeD:
            self.fig, self.axes = plt.subplots(1, 2, figsize=(10, 5))
        else:
            self.fig, self.axes = plt.subplots(1, 1, figsize=(5, 5))
        self.data = epoch_data
        self.model = model
        self.device = next(self.model.parameters()).device
        self.synthetic_data = synthetic_data
        self.name = function_name

    def plot_loss(self):
        if self.threeD:
            # If one subplot (num_var=2), self.axes is the Axes object itself.
            ax_to_plot = self.axes
        else:
            # If multiple subplots (num_var!=2), self.axes is an array, and we use the first element.
            ax_to_plot = self.axes[0]
        ax_to_plot.plot(range(1, len(self.data)+1),
                     self.data,
                     label='Training loss')
        ax_to_plot.set_xlabel('Epoch')
        ax_to_plot.set_ylabel('Loss')
        ax_to_plot.set_title('Training loss curve')
        ax_to_plot.legend()
        return self.fig, self.axes

    def plot_graphs(self):
        '''
        This function is used to plot the graph of the actual function against the 
        approximated. To do this, we can use the synthetic data (since it is already 
        drawn from the original function) or use the original function to produce
        data for plotting. The approximated function would use the same x-values 
        used for the original one and will predict values.
        '''
        model_preds = self.model(
            self.synthetic_data[:, :-1].to(self.device)
        ).detach().cpu().numpy()
        synthetic_data = self.synthetic_data.detach().cpu().numpy()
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

    def plot_surfaces(self, smoothness):
      '''
      This has the same functionality as the above function, but the function
      it uses to plot (sin(x)cos(y)) lies in the 3 dimensional space and is a 
      surface. The smoothness parameter is to specify how many points are used
      in the xy grid, i.e. how many polygons of (x,y,z) should it use to plot 
      the surface.
      '''
      fig_3d, [ax1, ax2] = plt.subplots(
          1,
          2, 
          figsize=(10, 5), 
          subplot_kw={'projection': '3d'}
      )

      x_range = np.linspace(0, 1, smoothness)
      y_range = np.linspace(0, 1, smoothness)
      x_grid, y_grid = np.meshgrid(x_range, y_range)

      true_z = np.sin(x_grid)*np.cos(y_grid)
      # note that we use (y, x, z) coordinated because it is easier to see
      ax1.plot_surface(
          y_grid,
          x_grid,
          true_z,
          alpha=0.5 # this is to make the surface transparent so that comparing
                    # the approximated points with the surface would be easier                         
      )

      # now we get to the points we use for approximating
      x_coord = self.synthetic_data[:, 0].cpu().numpy()
      y_coord = self.synthetic_data[:, 1].cpu().numpy()
      z_pred = self.model(
          self.synthetic_data[:, :-1].to(self.device)
      ).detach().cpu().numpy().flatten()

      ax1.scatter(
          y_coord,
          x_coord,
          z_pred,
          c='r',
          marker='o',
          s=10,
          label='Model Approximation'
      )

      ax1.set_title(f'True Surface vs. Model Predictions for {self.name}')
      ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')

      ax2.plot_surface(
          x_grid,
          y_grid,
          true_z,
          alpha=0.5 # this is to make the surface transparent so that comparing
                    # the approximated points with the surface would be easier
                              
      )

      ax2.scatter(
          x_coord,
          y_coord,
          z_pred,
          c='r',
          marker='o',
          s=10,
          label='Model Approximation'
      )

      ax2.set_title(f'True Surface vs. Model Predictions for {self.name}')
      ax2.set_xlabel('Y'); ax2.set_ylabel('X'); ax2.set_zlabel('Z')

      fig_3d.legend(
          [plt.Line2D([0], [0], color='r', marker='o', linestyle=''),
            plt.Rectangle((0, 0), 1, 1, color='lightgreen', alpha=0.5)],
          ['Model Approximation', 'True Surface'], 
          loc='upper right'
      )
      
      fig_3d.tight_layout(rect=[0, 0, 0.95, 1])

      return fig_3d, [ax1, ax2]
    
    def show(self):
        plt.show()