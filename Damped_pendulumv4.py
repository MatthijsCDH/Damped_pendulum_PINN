import jax
import jax.numpy as jnp
from jax import random, value_and_grad, lax
jax.config.update('jax_enable_x64', False)
from functools import partial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib
import numpy as np
import optax
import matplotlib.gridspec as gridspec

class NeuralNetwork:
    def __init__(self, architecture, X, y, rng_seed, **kwargs):

        self.rng = random.PRNGKey(rng_seed)

        # Split data into training and validation data
        self.N = X.shape[0]
        
        self.X_normalized, self.X_min, self.X_max = self.normalize(X)
        self.y_normalized, self.y_min, self.y_max = self.normalize(y)
        self.X_train, self.X_val = self.make_train_and_val_points(self.X_normalized)
        self.y_train, self.y_val = self.make_train_and_val_points(self.y_normalized)

        self.X_train = jax.device_put(self.X_train)
        self.y_train = jax.device_put(self.y_train)
        self.X_val = jax.device_put(self.X_val)
        self.y_val = jax.device_put(self.y_val)

        self.input_size = self.X_train.shape[1:]
        # Parameters
        self.learning_rate = kwargs.get("learning_rate", 0.5e-1)
        self.epochs = kwargs.get("epochs", 1000)
        self.train_batch_size = kwargs.get("train_batch_size", 32)
        self.architecture = tuple(
                    (layer["type"], layer["units"], layer["activation"])
                    for layer in architecture
        )

        # Dictionairy of the total train and validation losses
        self.history_train = {
            'total_loss_avg': [],
            'total_loss_std': [],
        }
        self.history_val = {
            'total_loss_avg': [],
            'total_loss_std': [],
        }

        # PINN Settings and Initialization
        # Collocation points
        self.N_phys = kwargs.get("N_phys", 1280)
        self.x_reach = kwargs.get("x_reach", 20)
        self.X_phys = self.make_collocation_points(self.X_min, self.X_max + self.x_reach, self.N_phys)
        self.X_phys, _, _ = self.normalize(self.X_phys, self.X_min, self.X_max)
        self.X_phys = jax.device_put(self.X_phys)

        # Initial conditions and ODE parameters
        self.y0 = kwargs.get("y0", 1.0)
        self.y0prime = kwargs.get("y0prime", 0.0)
        self.beta = kwargs.get("beta", 0.1)
        self.omega = kwargs.get("omega", 1.0)

        self.physics_lr = kwargs.get("physics_lr", 0.0)
        self.initial_lr = kwargs.get("initial_lr", 0.0)

        self.lambdas = jnp.array([kwargs.get("lambda_p", 2.0),
                                  kwargs.get("lambda_d", 0.1),
                                  kwargs.get("lambda_b", 2.0),
                                  kwargs.get("lambda_r", 0.0),
        ])
        
        self.physics_batch_size = kwargs.get("physics_batch_size", 128)
        
        # Dictionairy of the various train and validation losses
        self.history_train['data_loss_avg'] = []
        self.history_train['data_loss_std'] = []
        self.history_train['physics_loss_avg'] = []
        self.history_train['physics_loss_std'] = []
        self.history_train['boundary_loss_avg'] = []
        self.history_train['boundary_loss_std'] = []
        self.history_train['regularization_loss_avg'] = []
        self.history_train['regularization_loss_std'] = []

        self.history_val['data_loss_avg'] = []
        self.history_val['data_loss_std'] = []
        self.history_val['physics_loss_avg'] = []
        self.history_val['physics_loss_std'] = []
        self.history_val['boundary_loss_avg'] = []
        self.history_val['boundary_loss_std'] = []
        self.history_val['regularization_loss_avg'] = []
        self.history_val['regularization_loss_std'] = []

        # Initialize parameters
        self.params = self.initialize_params()
        
        self.lr_schedule = optax.cosine_decay_schedule(
            init_value=self.learning_rate,
            decay_steps=self.epochs,
            alpha=1e-2 
        )
        self.physics_lr_schedule = optax.cosine_decay_schedule(
            init_value=self.physics_lr,
            decay_steps=self.epochs,
            alpha=1e-2 
        )
        self.initial_lr_schedule = optax.cosine_decay_schedule(
            init_value=self.initial_lr,
            decay_steps=self.epochs,
            alpha=1e-2 
        )
        tx = optax.multi_transform(
            {
                "nn": optax.adam(self.lr_schedule),
                "physics": optax.adam(self.physics_lr_schedule),
                "initial": optax.adam(self.initial_lr_schedule)
            },
            param_labels={
                key: "physics" if key=="physics" else "initial" if key=="initial" else "nn"
                for key in self.params
            }
        )

        self.optimizer = tx
        self.opt_state = self.optimizer.init(self.params)

    def initialize_params(self):
        params = {}
        previous_channel_size = int(self.input_size[0])
        rng = self.rng

        for idx, (layer_type, unit_size, activation) in enumerate(self.architecture):
            if layer_type == "fc":
                rng, k = random.split(rng)
                W = random.normal(k,(unit_size, previous_channel_size)) * jnp.sqrt(1.0 / previous_channel_size)
                b = jnp.zeros((unit_size, 1))
                params[f"layer{idx+1}"] = {"W": W, "b": b}
                previous_channel_size = unit_size
            else:
                raise ValueError(f"Unsupported layer type: {layer_type}")
        if self.physics_lr > 0.0:
            rng, k1, k2 = random.split(rng, 3)
            params["physics"] = {"beta": jnp.array(random.uniform(k1, shape = ())), 
                                 "omega": jnp.log(jnp.array(random.uniform(k2, shape = ())))
                                 }
        else: 
            params["physics"] = {"beta": jnp.log(jnp.array(self.beta)), 
                                 "omega": jnp.log(jnp.array(self.omega))
                                 }
        if self.initial_lr > 0.0:
            rng, k1, k2 = random.split(rng, 3)
            params["initial"] = {"y0": jnp.array(random.uniform(k1, shape = ())), 
                                 "y0prime": jnp.array(random.uniform(k2, shape = ()))
                                 }
        else:
            params["initial"] = {"y0": jnp.array(self.y0), 
                                 "y0prime": jnp.array(self.y0prime)
                                 }
        self.rng = rng
        return params
    
    def normalize(self, X, X_min = None, X_max = None):
        if X_min is None:
            X_min = jnp.min(X) 
        if X_max is None:
            X_max = jnp.max(X)
        X_normalized = (X - X_min) / (X_max - X_min)
        return X_normalized, X_min, X_max
    
    def make_train_and_val_points(self, X, split = 0.8):
        perm = jax.random.permutation(self.rng, self.N)
        X = X[perm]
        X_train = X[:int(self.N*split)]
        X_val = X[int(self.N*split):]
        return X_train, X_val
    
    @staticmethod
    def make_collocation_points(x_min, x_max, N_phys):
        return jnp.linspace(x_min, x_max, N_phys).reshape(-1, 1)
    
    @staticmethod
    def make_train_batch(train_batch_size, X, y):
        N= X.shape[0]
        num_batches = N // train_batch_size
        if num_batches == 0:
            raise ValueError("Batch size is larger than the number of train data points")
        X_batches = X[:num_batches * train_batch_size].reshape((num_batches, train_batch_size, -1))
        y_batches = y[:num_batches * train_batch_size].reshape((num_batches, train_batch_size, -1))
        return X_batches, y_batches
    
    @staticmethod
    def make_physics_batch(physics_batch_size, X):
        N_phys = X.shape[0]
        num_batches = N_phys // physics_batch_size
        if num_batches == 0:
            raise ValueError("Batch size is larger than the number of train data points")
        X_batches = X[:num_batches * physics_batch_size].reshape((num_batches, physics_batch_size, -1))
        return X_batches
    
    def learning_rate_schedule(**kwargs):
        pass

    @staticmethod
    def fc_layer_forward(layer_params, X, activation):
        W = layer_params["W"]
        b = layer_params["b"]
        Z = jnp.dot(X, W.T) + b.T

        if activation == "tanh":
            return jnp.tanh(Z)
        elif activation == "relu":
            return jnp.maximum(0.0, Z)
        elif activation == "linear":
            return Z
        elif activation =="sin":
            return jnp.sin(Z)
        else:
            raise ValueError(f"Unsupported activation function: {activation}")

    @staticmethod
    def forward_propagation(params, X, architecture):
        A = X
        for idx, (layer_type, units_size, activation) in enumerate(architecture):
            if layer_type == "fc":
                layer_params = params[f"layer{idx+1}"]
                A = NeuralNetwork.fc_layer_forward(layer_params, A, activation)
        return A

    @staticmethod
    def data_loss_function(y_pred, y_true):
        return jnp.mean((y_pred - y_true)**2)
    
    @staticmethod
    def network_scalar(params, x, architecture):
        x = jnp.reshape(x, (1, 1))
        y = NeuralNetwork.forward_propagation(params, x, architecture)
        return jnp.squeeze(y)
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def physics_loss_function(params, X_phys, architecture, X_min, X_max, y_min, y_max):

        dx = X_max - X_min
        dy = y_max - y_min

        beta  = jnp.exp(params["physics"]["beta"])
        omega = jnp.exp(params["physics"]["omega"])
        def u_hat(x_hat):
            return NeuralNetwork.network_scalar(params, x_hat, architecture)

        du_dxhat = jax.grad(u_hat)
        d2u_dxhat2 = jax.grad(du_dxhat)

        u_hat_vals, du_hat_vals, d2u_hat_vals = jax.vmap(
            lambda x: (u_hat(x), du_dxhat(x), d2u_dxhat2(x))
        )(X_phys)

        y    = y_min + dy * u_hat_vals
        y_x  = (dy / dx) * du_hat_vals
        y_xx = (dy / dx**2) * d2u_hat_vals

        residual = y_xx + 2.0 * beta * y_x + (omega ** 2) * y
        return jnp.mean(residual ** 2)

    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def boundary_condition_loss_function(params, architecture, X_min, X_max, y_min, y_max): 
        x0 = jnp.array(0.0) 
        dx = X_max - X_min 
        dy = y_max - y_min 
        x0_hat = (x0 - X_min) / dx 
        y0_hat_pred = NeuralNetwork.network_scalar(params, x0_hat, architecture) 
        dyhat_dxhat = jax.grad(NeuralNetwork.network_scalar, argnums=1) 
        dyhat0 = dyhat_dxhat(params, x0_hat, architecture) 
        y0_pred = y_min + dy * y0_hat_pred 
        y0p_pred = (dy / dx) * dyhat0 
        
        y0 = params["initial"]["y0"] 
        y0prime = params["initial"]["y0prime"] 
        loss_b = (y0_pred - y0) ** 2 + (y0p_pred - y0prime) ** 2 
        return loss_b

    @staticmethod
    def regularization_loss_function(params):
        layers = params.copy()
        layers.pop("physics", None)
        layers.pop("initial", None)
        leaves = jax.tree_util.tree_leaves(layers)
        loss = sum(jnp.sum(x ** 2) for x in leaves )
        return loss
   
    @staticmethod
    @partial(jax.jit)
    def auto_scaller(lambdas, losses, epoch, max_epochs):
        new_lambdas = lambdas
        return new_lambdas
    
    @staticmethod
    def total_loss_function(params, X, y, X_phys, architecture, **kwargs):
        X_min = kwargs.get("X_min", 0)
        X_max = kwargs.get("X_max", 1.0)
        y_min = kwargs.get("y_min", 0)
        y_max = kwargs.get("y_max", 1.0)

        y_pred = NeuralNetwork.forward_propagation(params, X, architecture)
        loss_d = NeuralNetwork.data_loss_function(y_pred, y)
        loss_p = NeuralNetwork.physics_loss_function(params, X_phys, architecture, X_min, X_max, y_min, y_max) if X_phys is not None else 0.0
        loss_b = NeuralNetwork.boundary_condition_loss_function(params, architecture, X_min, X_max, y_min, y_max)
        loss_r = NeuralNetwork.regularization_loss_function(params)
        return jnp.array([loss_p, loss_d, loss_b, loss_r])


    @partial(jax.jit, static_argnames=("architecture","optimizer"))
    def train_step_jitted(params, opt_state, lambdas, X_train, y_train, X_phys, architecture, optimizer, **kwargs):  
        def loss_fn(p):
            all_losses = NeuralNetwork.total_loss_function(
                p, X_train, y_train, X_phys, architecture, **kwargs
            )
            total_loss = jnp.dot(lambdas, all_losses)
            return total_loss, all_losses

        (_, all_losses), grads = value_and_grad(loss_fn, has_aux = True)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        new_lambdas = NeuralNetwork.auto_scaller(lambdas, all_losses, kwargs['epoch'], kwargs['epochs'])
        return new_params, new_opt_state, new_lambdas, all_losses
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture", "optimizer"))
    def train_epoch_jitted(params, opt_state, lambdas, X_train, y_train, X_phys, architecture, optimizer, **kwargs):
        def train_step(carry, X_all):
            X_train, y_train = X_all
            params, opt_state, lambdas = carry
            new_params, new_opt_state, new_lambdas, loss = NeuralNetwork.train_step_jitted(params, opt_state, lambdas, X_train, y_train, X_phys, architecture, optimizer, **kwargs)
            return (new_params, new_opt_state, new_lambdas), loss
        
        batches = (X_train, y_train)
        (params_out, opt_state_out, new_lambdas), losses = lax.scan(train_step, (params, opt_state, lambdas), batches)
        return params_out, opt_state_out, new_lambdas, losses
    
    def train_epoch(self, epoch):
        X_train_batches, y_train_batches = NeuralNetwork.make_train_batch(self.train_batch_size, self.X_train, self.y_train)
        X_train_batches = jax.device_put(X_train_batches)
        y_train_batches = jax.device_put(y_train_batches)

        X_phys_batches = NeuralNetwork.make_physics_batch(self.physics_batch_size, self.X_phys)
        X_phys_batches = jnp.reshape(X_phys_batches, (-1,))
        X_phys_batches = jax.device_put(X_phys_batches)

        self.params, self.opt_state, self.lambdas, losses = NeuralNetwork.train_epoch_jitted(self.params, self.opt_state, self.lambdas, X_train_batches, y_train_batches, X_phys_batches, self.architecture, self.optimizer,
                                                                learning_rate=self.learning_rate, physics_lr=self.physics_lr, initial_lr=self.initial_lr,
                                                                X_min = self.X_min, X_max = self.X_max, y_min = self.y_min, y_max = self.y_max,
                                                                epoch = epoch, epochs = self.epochs
                                                                )

        return self.dict_losses(losses)
    
    def dict_losses(self, losses):
        return {
            "physics_loss": losses[:, 0],
            "data_loss": losses[:, 1],
            "boundary_loss": losses[:, 2],
            "regularization_loss": losses[:, 3],
            "total_loss": jnp.dot(losses, self.lambdas),
        }
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def val_step_jitted(params, lambdas, X_val, y_val, architecture, **kwargs):
        all_losses = NeuralNetwork.total_loss_function(params, X_val, y_val, X_phys = None,
                                                        architecture=architecture, **kwargs)

        return all_losses
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def val_epoch_jitted(params, lambdas, X_val, y_val, architecture, **kwargs):
        def val_step(carry, X_all):
            X_val, y_val = X_all
            loss = NeuralNetwork.val_step_jitted(carry, lambdas, X_val, y_val, architecture, **kwargs)
            return carry, loss
        batches = (X_val, y_val)
        _, losses = lax.scan(val_step, params, batches)
        return losses
    
    def val_epoch(self):
        X_val_batches, y_val_batches = NeuralNetwork.make_train_batch(self.train_batch_size, self.X_val, self.y_val)
        X_val_batches = jax.device_put(X_val_batches)
        y_val_batches = jax.device_put(y_val_batches)
        
        losses = NeuralNetwork.val_epoch_jitted(self.params, self.lambdas, X_val_batches, y_val_batches, self.architecture, 
                                                )
        return self.dict_losses(losses)
    
    def compute_average_and_std(self, loss, key, loss_type):
        loss_average = float(jnp.mean(jnp.array(loss)))
        loss_std = float(jnp.std(jnp.array(loss)))
        getattr(self, f"history_{loss_type}")[f"{key}_avg"].append(loss_average)
        getattr(self, f"history_{loss_type}")[f"{key}_std"].append(loss_std)
        return loss_average, loss_std

    def train(self):
        self.lambdas_history = []
        for epoch in range(self.epochs):
            losses_train = self.train_epoch(epoch)
            self.lambdas_history.append(self.lambdas)
            for key in losses_train:
                self.compute_average_and_std(losses_train[key], key, "train")
            losses_val = self.val_epoch()
            for key in losses_val:
                self.compute_average_and_std(losses_val[key], key, "val")
            
            print(
            f"Epoch {epoch+1}/{self.epochs} | "
            f"Train: {float(self.history_train['total_loss_avg'][-1]):.4e} ± {float(self.history_train['total_loss_std'][-1]):.4e} | "
            f"Val: {float(self.history_val['total_loss_avg'][-1]):.4e} ± {float(self.history_val['total_loss_std'][-1]):.4e}"
            )
        print("Learned initial position y0:", float(self.params["initial"]["y0"]))
        print("Learned initial velocity y0prime:", float(self.params["initial"]["y0prime"]))
        print("Learned initial beta:", np.exp(float(self.params["physics"]["beta"])))
        print("Learned initial omega:", jnp.exp(float(self.params["physics"]["omega"])))
    
    def predict(self, X):
        return NeuralNetwork.forward_propagation(self.params, X, self.architecture)
     
    def plot_loss_over_epoch(self, type_loss, log_scale=True):
        plt.figure(figsize=(8, 5))
        epochs = range(len(self.history_train[f'{type_loss}_avg']))
        
        # Training
        train_mean = jnp.array(self.history_train[f'{type_loss}_avg'])
        train_std = jnp.array(self.history_train[f'{type_loss}_std'])
        if log_scale:
            train_lower = jnp.clip(train_mean - train_std, a_min=0.1)
            train_upper = jnp.clip(train_mean + train_std, a_min=0.1)
        else:
            train_lower = train_mean - train_std
            train_upper = train_mean + train_std

        plt.plot(epochs, train_mean, label=f"Train {type_loss}", color="blue")
        plt.fill_between(epochs, train_lower, train_upper, alpha=0.2, color="blue")
        # Validation
        if type_loss != "physics_loss": 
            val_mean = jnp.array(self.history_val[f'{type_loss}_avg'])
            val_std = jnp.array(self.history_val[f'{type_loss}_std'])
            if log_scale:
                val_lower = jnp.clip(val_mean - val_std, a_min=0.1)
                val_upper = jnp.clip(val_mean + val_std, a_min=0.1)
            else:
                val_lower = val_mean - val_std
                val_upper = val_mean + val_std

            plt.plot(epochs, val_mean, label=f"Validation {type_loss}", color="orange")
            plt.fill_between(epochs, val_lower, val_upper, alpha=0.2, color="orange")

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Training & Validation {type_loss} (mean ± std)")
        plt.legend()
        plt.grid(True)
        if log_scale:
            plt.yscale("log")
        plt.tight_layout()
        plt.show()

    def plot_current_prediction(self, x, y):
        x_plot_norm, _, _ = self.normalize(x, self.X_min, self.X_max)

        y_pred_norm = NeuralNetwork.forward_propagation(
            self.params, x_plot_norm, self.architecture
        )
        y_pred = y_pred_norm * (self.y_max - self.y_min) + self.y_min
        x = np.array(x).squeeze()
        y_pred = np.array(y_pred).squeeze()
        
        # 6. Plot
        plt.figure(figsize=(9, 5))


        plt.plot(x, y_pred, color="red", linewidth=2, label="Model prediction")
        plt.plot(x, y, color="blue", label="True value")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("Model Prediction vs Data")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_lambas_over_epoch(self, log_scale = False):
        lambdas_stack = np.stack(self.lambdas_history)
        epochs = range(len(lambdas_stack[:,0]))

        plt.plot(epochs, lambdas_stack[:, 0], label=r"$\lambda_p$ (physics)", color = "red")
        plt.plot(epochs, lambdas_stack[:, 1], label=r"$\lambda_d$ (data)", color = "blue")
        plt.plot(epochs, lambdas_stack[:, 2], label=r"$\lambda_b$ (boundary)", color = "green")
        plt.plot(epochs, lambdas_stack[:, 3], label=r"$\lambda_r$ (regularization)", color = "purple")

        plt.xlabel("Epoch")
        plt.ylabel("Lambda value")
        plt.title("Lambda values over training")
        plt.legend()
        plt.grid(True)
        if log_scale:
            plt.yscale("log")
        plt.tight_layout()
        plt.show()

class LiveAnimation:
    def __init__(self, model, x_test, y_test, loss_types = ("total_loss", "data_loss", "physics_loss", "boundary_loss"), log_scale=True):
        self.model = model
        self.loss_types = loss_types 
        self.N_loss_types = len(self.loss_types)
        self.log_scale = log_scale
        self.x_test = x_test
        self.y_test = y_test

        self.x_test = jnp.asarray(self.x_test).reshape(-1, 1)
        self.y_test = jnp.asarray(self.y_test).reshape(-1, 1)

        self.epochs = int(model.epochs)

        self.x_np = np.asarray(self.x_test).flatten()
        self.y_true_np = np.asarray(self.y_test).flatten()

        self.fig = None
        self.anim = None
        self.line_pred = None
        self.line_train_loss = None
        self.line_val_loss = None
        self.train_fill = None
        self.val_fill = None

    def animate(self, interval=0):
        self.fig = plt.figure(figsize=(16, 8)) 
        gs = gridspec.GridSpec(nrows=max(self.N_loss_types,1), ncols=2, width_ratios=[3, 1], height_ratios=[1]* self.N_loss_types) 
        
        # Prediction line
        self.ax_pred = self.fig.add_subplot(gs[:,0]) 
        self.ax_pred.set_xlim(float(self.x_test.min()), float(self.x_test.max()))
        self.ax_pred.set_ylim(float(self.y_test.min()), float(self.y_test.max()))
        self.line_pred, = self.ax_pred.plot([], [], color="red", linestyle='dashed', linewidth=2, label="Model prediction") 
        self.line_true, = self.ax_pred.plot(self.x_np, self.y_true_np, color = "blue", label="True value")
        self.ax_pred.legend() 
        self.ax_pred.grid(True) 
       # Losses plots
        self.loss_lines = {} 
        for i, loss_type in enumerate(self.loss_types): 
            ax = self.fig.add_subplot(gs[i,1]) 
            setattr(self, f"ax_{loss_type}", ax) 
            line_train, = ax.plot([], [], label="Train", color="blue") 
            self.loss_lines[f"train_{loss_type}"] = line_train 
            if loss_type != "physics_loss": 
                line_val, = ax.plot([], [], label="Validation", color="orange") 
                self.loss_lines[f"val_{loss_type}"] = line_val
                
            ax.set_xlabel("Epoch")
            ax.set_ylabel(f"{loss_type}") 
            ax.legend()
            if self.log_scale:
                plt.yscale("log") 
            ax.grid(True) 

        self.anim = FuncAnimation(
            self.fig,
            self.update,
            frames=range(self.epochs),
            interval=interval,
            blit=False,
            repeat=False,
        )
        return self.fig, self.anim

    def update(self, frame):
        # Training and validation results per epoch
        losses_train = self.model.train_epoch(frame)
        for key in losses_train:
            self.model.compute_average_and_std(losses_train[key], key, "train")
        losses_val = self.model.val_epoch()
        for key in losses_val:
            self.model.compute_average_and_std(losses_val[key], key, "val")
        # Prediction line

        x_test_norm, _, _ = self.model.normalize(self.x_test, self.model.X_min, self.model.X_max)
        y_test_norm = self.model.predict(x_test_norm)

        y_pred = y_test_norm * (self.model.y_max - self.model.y_min) + self.model.y_min
        y_pred_np = np.asarray(y_pred).flatten()
        self.line_pred.set_data(self.x_np, y_pred_np)
        lines = [self.line_pred]

        # losses line
        for loss_type in self.loss_types:
            train_avg = np.asarray(self.model.history_train[f"{loss_type}_avg"], dtype=float)
            epochs = np.arange(1, len(train_avg) + 1)

            line_train = self.loss_lines[f"train_{loss_type}"]
            line_train.set_data(epochs, train_avg)
            lines.append(line_train)

            val_key = f"val_{loss_type}"
            if val_key in self.loss_lines:
                val_avg = np.asarray(self.model.history_val[f"{loss_type}_avg"], dtype=float)
                line_val = self.loss_lines[val_key]
                line_val.set_data(epochs, val_avg)
                lines.append(line_val)
            ax = getattr(self, f"ax_{loss_type}")
            ax.relim()
            ax.autoscale_view()

        self.ax_pred.set_title(f"Epoch {frame + 1}/{self.epochs}")

        return (self.line_pred, self.line_train_loss, self.line_val_loss, self.train_fill, self.val_fill)

if __name__ == "__main__":
    def Data(N_samples, x_min=0, x_max=20, beta=0.1, omega=1.0):
        xs = jnp.linspace(x_min, x_max, N_samples).reshape(-1, 1)
        omega_d = jnp.sqrt(jnp.maximum(omega**2 - beta**2, 0.0))
        ys = jnp.exp(-beta * xs) * (jnp.cos(omega_d * xs) + (beta / omega_d) * jnp.sin(omega_d * xs))
        #y0 = 1.0
        #y0prime = 0.0
        #beta = 0.1
        #omega = 1.0
        return xs, ys
    
    beta= 0.1
    omega= 1.0
    x_max = 20
    x_reach = 20

    x_train, y_train = Data(N_samples = 128, x_min=0, x_max=x_max, beta=beta, omega=omega)
    x_val, y_val   = Data(N_samples = 10000, x_min=0, x_max=x_reach+x_max, beta=beta, omega=omega)
    
    architecture = [
        {"type": "fc", "units": 20, "activation": "sin"},
        {"type": "fc", "units": 100, "activation": "tanh"},
        {"type": "fc", "units": 100, "activation": "tanh"},
        {"type": "fc", "units": 1,  "activation": "linear"}, 
    ]
    model = NeuralNetwork(
        architecture = architecture,
        X = x_train,
        y = y_train,
        rng_seed = 5,
        train_batch_size = 8,
        physics_batch_size = 128,
        N_phys = 1280,
        learning_rate = 0.2e-1,
        physics_lr = 0.0,
        initial_lr = 0.0,
        lambda_p = 2.0,
        lambda_b = 1.0,
        lambda_d = 0.1,
        lambda_r = 1e-6,   
        epochs = 5000,
        x_reach = x_reach,
        beta = beta,
        omega = omega
        )  
    model.train()
    
    # animator = LiveAnimation(model, x_val, y_val)
    # fig, anim = animator.animate(interval=0) 
    # plt.show()

  
    model.plot_loss_over_epoch("total_loss")
    model.plot_loss_over_epoch("data_loss")
    model.plot_loss_over_epoch("physics_loss")
    model.plot_loss_over_epoch("boundary_loss")
    model.plot_current_prediction(x_val, y_val)
    model.plot_lambas_over_epoch()
