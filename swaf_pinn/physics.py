"""Shallow water PINNs SWE1D, SWE2D: residuals, sources, losses, errors. h = softplus(w - b), g = 9.812."""

from functools import partial
import jax, jax.numpy as jnp
from jax import jit, vmap
from swaf_pinn.network import PINN


def bed(config, *xy):
    """Bed b from physics.bed_fn, else flat."""
    bed_fn = getattr(getattr(config, "physics", None), "bed_fn", None)
    return bed_fn(*xy) if callable(bed_fn) else 0.0 * xy[0]


def sources(config, h, q, xy):
    """Bed slope -g h b_xi plus Manning friction -g n^2 q_i |q| / h^(7/3), per direction."""
    physics, S = getattr(config, "physics", None), [0.0] * len(q)
    if callable(getattr(physics, "bed_fn", None)):
        if len(q) == 1:
            b_x = physics.bed_fn_slope(*xy)
            S = [S[0] + -9.812 * h * b_x]
        else:
            S = [s + -9.812 * h * getattr(physics, f"bed_fn_slope_{d}")(*xy) for s, d in zip(S, "xy")]
    if getattr(physics, "manning_n", None) is not None:
        cf = 9.812 * physics.manning_n ** 2
        for i, qi in enumerate(q):
            h_safe = h + 1e-6
            if len(q) == 1:
                S[i] = S[i] + -cf * qi * jnp.abs(qi) / h_safe ** (7.0 / 3.0)
            else:
                q_mag = jnp.sqrt(q[0] ** 2 + q[1] ** 2 + 1e-8 ** 2)
                S[i] = S[i] + -cf * qi * q_mag / h_safe ** (7.0 / 3.0)
    return S


class ShallowWater(PINN):
    """SWE1D and SWE2D: trial space, fields on the reference grid, initial losses, error norms."""
    field_names: list

    def __init__(self, config, initial, t_star, *coords):
        self.initial, self.t_star, self.coords, self.t0 = initial, t_star, coords, t_star[0]
        super().__init__(config)
        at_time = self.outputs
        for i in reversed(range(len(coords))):
            at_time = vmap(at_time, (None, None) + tuple(0 if j == i else None for j in range(len(coords))))
        self.at_time = at_time
        self.on_grid = vmap(at_time, (None, 0) + (None,) * len(coords))

    def loss_names(self):
        names = "huv"[:len(self.coords) + 1]
        return [f"ic_{k}" for k in names] + self.residual_names + [f"bc_{k}" for k in names]

    def neural_net(self, params, t, *xy):
        z = jnp.stack([t / self.t_star[-1]] + [c / s[-1] for c, s in zip(xy, self.coords)])
        _, out = self.state.apply_fn(params, z)
        return (jax.nn.softplus(out[0] - bed(self.config, *xy)),) + tuple(out[1:self.out_dim])

    def outputs(self, params, t, *xy):
        """(h, u[, v], fluxes) as one array."""
        return jnp.stack(self.neural_net(params, t, *xy))

    def split(self, out):
        return tuple(out[..., i] for i in range(len(self.coords) + 1))

    def fields_at(self, params, t):
        """(h, u[, v]) at time t on the spatial grid."""
        return self.split(self.at_time(params, t, *self.coords))

    def grid_fields(self, params):
        """(h, u[, v]) on the space-time grid."""
        return self.split(self.on_grid(params, self.t_star, *self.coords))

    def initial_losses(self, params):
        return {f"ic_{k}": jnp.mean((f0 - f) ** 2)
                for k, f0, f in zip("huv", self.initial, self.fields_at(params, self.t0))}

    @partial(jit, static_argnums=(0,))
    def error_norms(self, params, *references):
        """Squared L2 norms of the error and of the reference, for w, hu[, hv]."""
        (h, *velocities), (h_ref, *velocities_ref) = self.grid_fields(params), references
        b = bed(self.config, *jnp.meshgrid(*self.coords, indexing="ij"))[None]
        pairs = [(h + b, h_ref + b)] + [(h * u, h_ref * u_ref) for u, u_ref in zip(velocities, velocities_ref)]
        return jnp.array([[jnp.sum((p - r) ** 2), jnp.sum(r ** 2)] for p, r in pairs])


class SWE1D(ShallowWater):
    """Outputs w, u, hu, hu^2 + g h^2/2."""
    in_dim, out_dim = 2, 4
    residual_names = ["mass", "momentum", "flux1", "flux2"]
    field_names = ["h", "hu"]

    def r_net(self, params, t, x):
        def conserved(t, x):
            h, u, f1, f2 = self.neural_net(params, t, x)
            return jnp.stack([h + bed(self.config, x), h * u, f1, f2, h, u])

        q, linear = jax.linearize(conserved, t, x)
        one, zero = jnp.ones_like(t), jnp.zeros_like(t)
        q_t, q_x = linear(one, zero), linear(zero, one)
        f1, f2, h, u = q[2], q[3], q[4], q[5]
        hu = h * u
        (S,) = sources(self.config, h, [hu], (x,))
        return q_t[0] + q_x[2], q_t[1] + q_x[3] - S, f1 - hu, f2 - (h * u ** 2 + 0.5 * 9.812 * h ** 2)

    @partial(jit, static_argnums=(0,))
    def losses(self, params, state, batch):
        loss_dict = {**self.initial_losses(params), **self.residual_losses(params, batch)}
        (x,) = self.coords
        d_dx = lambda x: vmap(jax.jacfwd(self.outputs, argnums=2), (None, 0, None))(params, self.t_star, x)
        ends = [d_dx(x[0]), d_dx(x[-1])]
        loss_dict["bc_h"] = sum(jnp.mean(e[:, 0] ** 2) for e in ends)
        loss_dict["bc_u"] = sum(jnp.mean(e[:, 1] ** 2) for e in ends)
        return loss_dict


class SWE2D(ShallowWater):
    """Outputs w, u, v, hu^2 + g h^2/2, hv^2 + g h^2/2, hu, hv, huv."""
    in_dim, out_dim = 3, 8
    residual_names = ["mass", "momentum1", "momentum2", "flux1", "flux2", "flux3", "flux4", "flux5"]
    field_names = ["h", "hu", "hv"]

    def r_net(self, params, t, x, y):
        def conserved(t, x, y):
            h, u, v, f1, f2, f3, f4, f5 = self.neural_net(params, t, x, y)
            return jnp.stack([h + bed(self.config, x, y), h * u, h * v, f1, f2, f3, f4, f5, h, u, v])

        q, linear = jax.linearize(conserved, t, x, y)
        one, zero = jnp.ones_like(t), jnp.zeros_like(t)
        q_t, q_x, q_y = linear(one, zero, zero), linear(zero, one, zero), linear(zero, zero, one)
        f1, f2, f3, f4, f5, h, u, v = q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10]
        hu, hv = h * u, h * v
        Sx, Sy = sources(self.config, h, [hu, hv], (x, y))
        return (q_t[0] + q_x[5] + q_y[6], q_t[1] + q_x[3] + q_y[7] - Sx, q_t[2] + q_x[7] + q_y[4] - Sy,
                f1 - (h * u * u + 0.5 * 9.812 * h * h), f2 - (h * v * v + 0.5 * 9.812 * h * h),
                f3 - hu, f4 - hv, f5 - h * u * v)

    def on_wall(self, params, axis, xs, ys):
        """Outputs and their derivative along x (axis 1) or y (axis 2) on the grid t_star x xs x ys."""
        tangent = tuple(jnp.asarray(float(i == axis)) for i in range(3))
        fn = lambda t, x, y: jax.jvp(lambda *z: self.outputs(params, *z), (t, x, y), tangent)
        return vmap(vmap(vmap(fn, (None, None, 0)), (None, 0, None)), (0, None, None))(self.t_star, xs, ys)

    @partial(jit, static_argnums=(0,))
    def losses(self, params, state, batch):
        loss_dict = {**self.initial_losses(params), **self.residual_losses(params, batch)}
        x, y = self.coords
        bc = {"h": 0.0, "u": 0.0, "v": 0.0}
        for x_wall in (x[0], x[-1]):
            out, d_dx = self.on_wall(params, 1, jnp.array([x_wall]), y)
            bc["h"] += jnp.mean(d_dx[..., 0] ** 2)
            bc["u"] += jnp.mean(out[..., 1] ** 2)
            bc["v"] += jnp.mean(d_dx[..., 2] ** 2)
        for y_wall in (y[0], y[-1]):
            out, d_dy = self.on_wall(params, 2, x, jnp.array([y_wall]))
            bc["h"] += jnp.mean(d_dy[..., 0] ** 2)
            bc["u"] += jnp.mean(d_dy[..., 1] ** 2)
            bc["v"] += jnp.mean(out[..., 2] ** 2)
        loss_dict.update({f"bc_{k}": value for k, value in bc.items()})
        return loss_dict
