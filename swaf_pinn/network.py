"""Fourier-feature tanh MLP, SOAP optimizer, train state, and the PINN base (loss, weights, step)"""

from functools import partial
from typing import Callable, Dict
import jax, jax.numpy as jnp, optax
from flax import linen as nn
from flax.training import train_state
from jax import jacrev, jit, lax, pmap, random, value_and_grad, vmap
from jax.flatten_util import ravel_pytree
from jax.nn.initializers import glorot_normal, normal, zeros
from jax.tree_util import tree_leaves, tree_map, tree_reduce
from soap_jax import soap
from swaf_pinn.utils import patch_optax_for_soap

patch_optax_for_soap()


class FourierEmbs(nn.Module):
    """[cos(xB), sin(xB)], B ~ N(0, embed_scale^2) frozen during training."""
    embed_scale: float
    embed_dim: int

    @nn.compact
    def __call__(self, x):
        kernel = self.param("kernel", normal(self.embed_scale), (x.shape[-1], self.embed_dim // 2))
        kernel = lax.stop_gradient(kernel)
        return jnp.concatenate([jnp.cos(jnp.dot(x, kernel)), jnp.sin(jnp.dot(x, kernel))], axis=-1)


class Embedding(nn.Module):
    embed_dim: int

    @nn.compact
    def __call__(self, x):
        return FourierEmbs(embed_scale=2.0, embed_dim=self.embed_dim)(x)


class Dense(nn.Module):
    features: int
    kernel_init: Callable = glorot_normal()
    bias_init: Callable = zeros

    @nn.compact
    def __call__(self, x):
        kernel = self.param("kernel", self.kernel_init, (x.shape[-1], self.features))
        bias = self.param("bias", self.bias_init, (self.features,))
        return jnp.dot(x, kernel) + bias


class Mlp(nn.Module):
    """Fourier features + depth tanh layers."""
    depth: int
    width: int
    out_dim: int

    @nn.compact
    def __call__(self, x):
        x = Embedding(embed_dim=self.width)(x)
        for _ in range(self.depth):
            x = jnp.tanh(Dense(features=self.width)(x))
        return x, Dense(features=self.out_dim)(x)


class TrainState(train_state.TrainState):
    loss_weights: Dict
    momentum: float

    def apply_weights(self, loss_weights):
        """Running average of old and new loss weights."""
        average = lambda old, new: old * self.momentum + (1 - self.momentum) * new
        return self.replace(loss_weights=lax.stop_gradient(tree_map(average, self.loss_weights, loss_weights)))


def create_optimizer():
    """SOAP (preconditioner every 10 steps), gradient clipping 1; lr 0 -> 1e-3 over 5000 steps, then x0.9 every 2000 steps."""
    warmup = optax.linear_schedule(init_value=0.0, end_value=1e-3, transition_steps=5000)
    decay = optax.exponential_decay(init_value=1e-3, transition_steps=2000, decay_rate=0.9)
    schedule = optax.join_schedules([warmup, decay], [5000])
    tx = soap(learning_rate=schedule, b1=0.9, b2=0.999, weight_decay=0.0,
              precondition_frequency=10, qr_dtype=jnp.float64)
    return optax.chain(optax.clip_by_global_norm(1.0), tx)


class PINN:
    """Base class for SWE1D/SWE2D; subclasses set in_dim, out_dim, residual_names, r_net, losses."""
    in_dim: int
    out_dim: int
    residual_names: list

    def __init__(self, config):
        self.config = config
        self.state = self.create_train_state()
        self.r_pred_fn = vmap(self.r_net, (None,) + (0,) * self.in_dim)

    def loss_names(self):
        raise NotImplementedError

    def create_train_state(self):
        """Replicated train state; initial-condition weights 100, others 1."""
        network = Mlp(depth=self.config.arch.depth, width=self.config.arch.width,
                      out_dim=self.out_dim)
        params = network.init(random.PRNGKey(self.config.seed), jnp.ones(self.in_dim))
        weights = {name: 100.0 if name.startswith("ic_") else 1.0 for name in self.loss_names()}
        state = TrainState.create(apply_fn=network.apply, params=params, tx=create_optimizer(),
                                  loss_weights=weights, momentum=0.9)
        n = jax.local_device_count()
        return tree_map(lambda x: jnp.broadcast_to(jnp.asarray(x), (n,) + jnp.shape(x)), state)

    def residual_losses(self, params, batch):
        """Mean squared residuals over the batch."""
        residuals = self.r_pred_fn(params, *[batch[:, i] for i in range(batch.shape[1])])
        return {name: jnp.mean(r ** 2) for name, r in zip(self.residual_names, residuals)}

    @partial(jit, static_argnums=(0,))
    def loss(self, params, state, batch):
        loss_dict = self.losses(params, state, batch)
        weighted = tree_map(lambda loss, weight: loss * weight, loss_dict, state.loss_weights)
        return tree_reduce(lambda a, b: a + b, weighted), loss_dict

    @partial(jit, static_argnums=(0,))
    def compute_weights(self, params, state, batch):
        """Weights = mean gradient norm / gradient norm of each term."""
        grads = jacrev(self.losses)(params, state, batch)
        grad_norms = {k: jnp.linalg.norm(ravel_pytree(g)[0]) for k, g in grads.items()}
        mean_norm = jnp.mean(jnp.stack(tree_leaves(grad_norms)))
        return tree_map(lambda norm: mean_norm / (norm + 1e-5 * mean_norm), grad_norms)

    @partial(pmap, axis_name="batch", static_broadcasted_argnums=(0,))
    def update_weights(self, state, batch):
        return state.apply_weights(lax.pmean(self.compute_weights(state.params, state, batch), "batch"))

    @partial(pmap, axis_name="batch", static_broadcasted_argnums=(0,))
    def step(self, state, batch):
        _, grads = value_and_grad(self.loss, has_aux=True)(state.params, state, batch)
        return state.apply_gradients(grads=lax.pmean(grads, "batch"))
