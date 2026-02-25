import jax
import jax.numpy as jnp
from jax import random, value_and_grad, lax
jax.config.update('jax_enable_x64', False)
from functools import partial
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import optax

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
        self.learning_rate = kwargs.get("learning_rate", 1e-3)
        self.epochs = kwargs.get("epochs", 1000)
        self.train_batch_size = kwargs.get("train_batch_size", 32)
        self.architecture = tuple(
                    (layer["type"], layer["units"], layer["activation"])
                    for layer in architecture
        )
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
        self.N_phys = kwargs.get("N_phys", 128)
        self.X_phys = self.make_collocation_points(self.X_min, self.X_max+20, self.N_phys)
        self.X_phys, _, _ = self.normalize(self.X_phys, self.X_min, self.X_max)
        self.X_phys = jax.device_put(self.X_phys)

        # Initial conditions and ODE parameters
        self.y0 = kwargs.get("y0", 1.0)
        self.y0prime = kwargs.get("y0prime", 0.0)
        self.beta = kwargs.get("beta", 0.1)
        self.omega = kwargs.get("omega", 1.0)

        self.physics_lr = kwargs.get("physics_lr", 0.0)
        self.initial_lr = kwargs.get("initial_lr", 0.0)

        self.lambda_p = kwargs.get("lambda_p", 1.0)
        self.lambda_d = kwargs.get("lambda_d", 1.0)
        self.lambda_b = kwargs.get("lambda_b", 1.0)
        self.lambda_r = kwargs.get("lambda_r", 0.0)

        self.physics_batch_size = kwargs.get("physics_batch_size", 128)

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

        # self.lr_schedule = optax.cosine_decay_schedule(
        #     init_value=self.learning_rate,
        #     decay_steps=self.epochs,
        #     alpha=1e-2 
        # )

        # self.optimizer = optax.adam(self.lr_schedule)
        # self.opt_state = self.optimizer.init(self.params)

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
        # residual_scale = jnp.sqrt(jnp.mean(residual ** 2)) + 1e-8
        # residual_norm  = residual / residual_scale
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
    def auto_scaller():
        pass
    @staticmethod
    def total_loss_function(params, X, y, X_phys, architecture, return_all_losses = False, **kwargs):
        lambda_p = kwargs.get("lambda_p", 1.0)
        lambda_d = kwargs.get("lambda_d", 1.0)
        lambda_b = kwargs.get("lambda_b", 1.0)
        lambda_r = kwargs.get("lambda_r", 0.0)
        X_min = kwargs.get("X_min", 0)
        X_max = kwargs.get("X_max", 1.0)
        y_min = kwargs.get("y_min", 0)
        y_max = kwargs.get("y_max", 1.0)

        y_pred = NeuralNetwork.forward_propagation(params, X, architecture)
        loss_d = NeuralNetwork.data_loss_function(y_pred, y)
        loss_p = NeuralNetwork.physics_loss_function(params, X_phys, architecture, X_min, X_max, y_min, y_max) if X_phys is not None else 0.0
        loss_b = NeuralNetwork.boundary_condition_loss_function(params, architecture, X_min, X_max, y_min, y_max)
        loss_r = NeuralNetwork.regularization_loss_function(params)
        total_loss = lambda_p * loss_p + lambda_b * loss_b + lambda_d * loss_d + lambda_r * loss_r
        if return_all_losses:
            return {"total_loss": total_loss,
                    "data_loss": loss_d,
                    "physics_loss": loss_p,
                    "boundary_loss": loss_b,
                    "regularization_loss": loss_r}
        else:
            return total_loss

    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def train_step_jitted(params, X_train, y_train, X_phys, architecture, **kwargs):
        learning_rate = kwargs.get("learning_rate", 1e-3)
        physics_lr = kwargs.get("physics_lr", 0.0)
        initial_lr = kwargs.get("initial_lr", 0.0)

        def loss_for_grad(p):
            return NeuralNetwork.total_loss_function(p, X_train, y_train, X_phys, 
                                                     architecture, return_all_losses = False, **kwargs)

        _, grads = value_and_grad(loss_for_grad)(params)
        new_params = {}

        def update_physics(_):
            return jax.tree_util.tree_map(lambda p, g: p - physics_lr * g, params["physics"], grads["physics"])
        
        def keep_physics(_):
            return params["physics"]

        new_params["physics"] = lax.cond(physics_lr > 0.0, update_physics, keep_physics, operand=None)

        def update_initial(_):
            return jax.tree_util.tree_map(lambda p, g: p - initial_lr * g, params["initial"], grads["initial"])
        
        def keep_initial(_):
            return params["initial"]

        new_params["initial"] = lax.cond(initial_lr > 0.0, update_initial, keep_initial, operand=None)

        for key in params.keys():
            if key not in ("physics", "initial"):
                new_params[key] = jax.tree_util.tree_map(
                    lambda p, g: p - learning_rate * g,
                    params[key],
                    grads[key]
                )
        losses_list = NeuralNetwork.total_loss_function(params, X_train, y_train, X_phys, 
                                                   architecture, return_all_losses=True, **kwargs)
        return new_params, losses_list
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def train_epoch_jitted(params, X_train, y_train, X_phys, architecture, **kwargs):
        def train_step(params, X_all):
            X_train, y_train = X_all
            new_params, loss = NeuralNetwork.train_step_jitted(params, X_train, y_train, X_phys, architecture, **kwargs)
            return new_params, loss
        
        batches = (X_train, y_train)
        params_out, losses = lax.scan(train_step, params, batches)
        return params_out, losses
    
    def train_epoch(self):
        X_train_batches, y_train_batches = NeuralNetwork.make_train_batch(self.train_batch_size, self.X_train, self.y_train)
        X_train_batches = jax.device_put(X_train_batches)
        y_train_batches = jax.device_put(y_train_batches)

        X_phys_batches = NeuralNetwork.make_physics_batch(self.physics_batch_size, self.X_phys)
        X_phys_batches = jnp.reshape(X_phys_batches, (-1,))
        X_phys_batches = jax.device_put(X_phys_batches)

        self.params, losses = NeuralNetwork.train_epoch_jitted(self.params, X_train_batches, y_train_batches, X_phys_batches, self.architecture, 
                                                               lambda_p=self.lambda_p, lambda_d=self.lambda_d, lambda_b=self.lambda_b, lambda_r=self.lambda_r,
                                                               learning_rate=self.learning_rate, physics_lr=self.physics_lr, initial_lr=self.initial_lr,
                                                               X_min = self.X_min, X_max = self.X_max, y_min = self.y_min, y_max = self.y_max
                                                               )
    
        return losses
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def val_step_jitted(params, X_val, y_val, architecture, **kwargs):
        losses_list = NeuralNetwork.total_loss_function(params, X_val, y_val, X_phys = None,
                                                        architecture=architecture, return_all_losses=True, **kwargs)
        return losses_list
    
    @staticmethod
    @partial(jax.jit, static_argnames=("architecture",))
    def val_epoch_jitted(params, X_val, y_val, architecture, **kwargs):
        def val_step(carry, X_all):
            X_val, y_val = X_all
            loss = NeuralNetwork.val_step_jitted(carry, X_val, y_val, architecture, **kwargs)
            return carry, loss
        batches = (X_val, y_val)
        _, losses = lax.scan(val_step, params, batches)
        return losses
    
    def val_epoch(self):
        X_val_batches, y_val_batches = NeuralNetwork.make_train_batch(self.train_batch_size, self.X_val, self.y_val)
        X_val_batches = jax.device_put(X_val_batches)
        y_val_batches = jax.device_put(y_val_batches)
        
        losses = NeuralNetwork.val_epoch_jitted(self.params, X_val_batches, y_val_batches, self.architecture, 
                                                lambda_p=self.lambda_p, lambda_d=self.lambda_d, lambda_b=self.lambda_b, lambda_r=self.lambda_r,
                                                )
        return losses
    
    def compute_average_and_std(self, loss, key, loss_type):
        loss_average = float(jnp.mean(jnp.array(loss)))
        loss_std = float(jnp.std(jnp.array(loss)))
        getattr(self, f"history_{loss_type}")[f"{key}_avg"].append(loss_average)
        getattr(self, f"history_{loss_type}")[f"{key}_std"].append(loss_std)
        return loss_average, loss_std

    def train(self):
        for epoch in range(self.epochs):
            losses_train = self.train_epoch()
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
     
    def plot_loss_over_epoch(self, type_loss):
        plt.figure(figsize=(8, 5))
        epochs = range(len(self.history_train[f'{type_loss}_avg']))
        # Training
        train_mean = jnp.array(self.history_train[f'{type_loss}_avg'])
        train_std = jnp.array(self.history_train[f'{type_loss}_std'])
        plt.plot(epochs, train_mean, label=f"Train {type_loss}", color="blue")
        plt.fill_between(
            epochs,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.2,
            color="blue"
        )

        # Validation
        val_mean = jnp.array(self.history_val[f'{type_loss}_avg'])
        val_std = jnp.array(self.history_val[f'{type_loss}_std'])
        plt.plot(epochs, val_mean, label=f"Validation {type_loss}", color="orange")
        plt.fill_between(
            epochs,
            val_mean - val_std,
            val_mean + val_std,
            alpha=0.2,
            color="orange"
        )

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Training & Validation {type_loss} (mean ± std)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_current_prediction(self, num_points=1000):
        x_plot = jnp.linspace(self.X_min, 40, num_points).reshape(-1, 1)
        x_plot_norm, _, _ = self.normalize(x_plot, self.X_min, self.X_max)

        y_pred_norm = NeuralNetwork.forward_propagation(
            self.params, x_plot_norm, self.architecture
        )
        y_pred = y_pred_norm * (self.y_max - self.y_min) + self.y_min
        x_plot = np.array(x_plot).squeeze()
        y_pred = np.array(y_pred).squeeze()

        x_data = np.array(self.X_normalized * (self.X_max - self.X_min) + self.X_min).squeeze()
        y_data = np.array(self.y_normalized * (self.y_max - self.y_min) + self.y_min).squeeze()

        # 6. Plot
        plt.figure(figsize=(9, 5))

        plt.scatter(
            x_data,
            y_data,
            s=10,
            alpha=0.4,
            label="Training data",
            color="tab:blue"
        )

        plt.plot(
            x_plot,
            y_pred,
            color="tab:red",
            linewidth=2,
            label="Model prediction"
        )

        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("Current Model Prediction vs Data")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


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
    
    x_test, y_test = Data(N_samples= 10000, x_min=0, x_max=20, beta=0.1, omega=1.0)
    architecture = [
        {"type": "fc", "units": 100, "activation": "sin"},
        {"type": "fc", "units": 100, "activation": "tanh"},
        {"type": "fc", "units": 100, "activation": "tanh"},
        {"type": "fc", "units": 1,  "activation": "linear"}, 
    ]
    model = NeuralNetwork(
        architecture=architecture,
        X = x_test,
        y = y_test,
        rng_seed= 5,
        train_batch_size = 512,
        physics_batch_size = 128,
        N_phys = 1280,
        learning_rate=1e-2,
        physics_lr = 0.0,
        initial_lr = 0.0,
        lambda_p=1,
        lambda_b=1,
        lambda_d=1,
        lambda_r=1e-6,   
        epochs=5000,
        )
    model.train()
    model.plot_loss_over_epoch("total_loss")
    model.plot_loss_over_epoch("data_loss")
    model.plot_loss_over_epoch("physics_loss")
    model.plot_loss_over_epoch("boundary_loss")
    model.plot_current_prediction()
