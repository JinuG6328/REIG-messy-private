import argparse
import pickle
import torch

import pyro
import pyro.distributions as dist
from pyro.contrib.oed.eig import opt_eig_ape_loss, _vnmc_eig_loss, _ace_eig_loss
from pyro.contrib.util import rmv
from pyro.util import is_bad

output_dir = "./run_outputs/gradinfo/"

class TensorLinear(nn.Module):
    __constants__ = ['bias']

    def __init__(self, *shape, bias=True):
        super(TensorLinear, self).__init__()
        self.in_features = shape[-2]
        self.out_features = shape[-1]
        self.batch_dims = shape[:-2]
        self.weight = nn.Parameter(torch.Tensor(*self.batch_dims, self.out_features, self.in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(*self.batch_dims, self.out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        return rmv(self.weight, input) + self.bias


class PosteriorGuide(nn.Module):
    def __init__(self, y_dim, w_dim, batching):
        super(PosteriorGuide, self).__init__()
        n_hidden = 64
        self.linear1 = TensorLinear(*batching, y_dim, n_hidden)
        self.linear2 = TensorLinear(*batching, n_hidden, n_hidden)
        self.output_layer = TensorLinear(*batching, n_hidden, w_dim + 2)
        self.covariance_shape = batching + (w_dim, w_dim)
        self.softplus = nn.Softplus()
        self.relu = nn.ReLU()

    def forward(self, y_dict, design_prototype, observation_labels, target_labels):
        y = y_dict["y"] - .5
        x = self.relu(self.linear1(y))
        x = self.relu(self.linear2(x))
        final = self.output_layer(x)

        posterior_mean = final[..., :-2]
        scale_tril_multiplier = 1e-6 + self.softplus(final[..., -1])

        pyro.module("posterior_guide", self)
        
        posterior_scale_tril = pyro.param(
            "posterior_scale_tril",
            torch.eye(posterior_mean.shape[-1], device=posterior_mean.device).expand(self.covariance_shape),
            constraint=constraints.lower_cholesky
        )
        posterior_scale_tril = posterior_scale_tril * scale_tril_multiplier.unsqueeze(-1).unsqueeze(-1)

        batch_shape = design_prototype.shape[:-2]
        with pyro.plate_stack("guide_plate_stack", batch_shape):
            pyro.sample("w", dist.MultivariateNormal(posterior_mean, scale_tril=posterior_scale_tril))


def neg_loss(loss):
    def new_loss(*args, **kwargs):
        return (-a for a in loss(*args, **kwargs))

    return new_loss


def make_pk_model(w_loc, w_scale, obs_sd_add, obs_sd_mult, observation_label='y'):
    def pk_model(design):
        batch_shape = desgin.shape[:-1]
        batch_shape_ = batch_shape[1:]
        D = 400.
        with pyro.plate_stack("plate_stack", batch_shape_):
            w = pyro.sample("w", dist.LogNormal(w_loc, w_scale).to_event(1))
            
            new_size = torch.ones(len(w.shape))
            new_size[0] = batch_shape[0]
            new_size = tuple(new_size.int().tolist())
            w = w.repeat(new_size)
            w = w.reshape(batch_shape + w.shape[-1:])

            ka, ke, V = w[...,0], w[...,1], w[...,2]
            design_ = design.squeeze(-1)

            ysi = (D / V) * (ka / (ka - ke)) * (torch.exp(-ke*design_) - torch.exp(-ka*design_))
            ysi = ysi.unsqueeze(-1)

            obs_sd = torch.sqrt(ysi.detach()**2*obs_sd_mult**2 + obs_sd_add**2)
            y = pyro.sample(observation_label, dist.Normal(ysi, obs_sd).to_event(1))
            return y

    return pk_model



def main(name, num_inner_samples, num_outer_samples, device, n, p):

    # fname = output_dir + name + ".pickle"
    # with open(fname, 'rb') as f:
    #     results = pickle.load(f)

    # xi_history = results['xi_history']
    # design = xi_history[-1].to(device)
    # print(design.shape, design.max(), design.min())
    # num_parallel = design.shape[0]

    xi = torch.zeros((num_parallel, n, p), device=device)

    w_prior_loc = torch.zeros(p, device=device)
    w_prior_scale = torch.ones(p, device=device)

    model = make_regression_model(
        w_prior_loc, w_prior_scale, sigma_prior_scale)

    guide = PosteriorGuide(n, p, (num_parallel,)).to(device)
    targets = ["w", "sigma"]
    eig_loss = _ace_eig_loss(model, guide, 10, ["y"], targets)
    loss = neg_loss(eig_loss)
    optimizer = pyro.optim.Adam({"lr": 0.001})

    # Train guide
    print("Training")
    opt_eig_ape_loss(design, loss, num_samples=10, num_steps=20000, optim=optimizer)

    # Evaluate
    print("Evaluation")
    lower_loss = _ace_eig_loss(model, guide, num_inner_samples, "y", targets)  # isn't that an annoying API difference?
    upper_loss = _vnmc_eig_loss(model, guide, "y", targets)
    lower, upper = 0., 0.
    max_samples = 10000
    n_per_batch = max_samples // num_inner_samples
    n_batches = num_inner_samples * num_outer_samples // max_samples
    for i in range(n_batches):
        print(i)
        lower += lower_loss(design, n_per_batch, evaluation=True)[1].detach().cpu()
        upper += upper_loss(design, (n_per_batch, num_inner_samples), evaluation=True)[1].detach().cpu()

    results['final_upper_bound'] = upper.cpu() / n_batches
    results['final_lower_bound'] = lower.cpu() / n_batches

    print(results['final_lower_bound'], results['final_upper_bound'])

    with open(fname, 'wb') as f:
        pickle.dump(results, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Use ACE/VNMC to evaluate docking designs")
    parser.add_argument("--name", default="", type=str)
    parser.add_argument("--num-inner-samples", default=2500, type=int)
    parser.add_argument("--num-outer-samples", default=100000, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("-n", default=20, type=int)
    parser.add_argument("-p", default=20, type=int)
    parser.add_argument("--scale", default=1., type=float)
    args = parser.parse_args()

    main(args.name, args.num_inner_samples, args.num_outer_samples, args.device, args.n, args.p, args.scale)


# def make_regression_model(w_loc, w_scale, sigma_scale, observation_label="y"):
#     def regression_model(design):
#         design = design / design.norm(dim=-1, p=1, keepdim=True)
#         if is_bad(design):
#             raise ArithmeticError("bad design, contains nan or inf")
#         batch_shape = design.shape[:-2]
#         with pyro.plate_stack("plate_stack", batch_shape):
#             # `w` is shape p, the prior on each component is independent
#             w = pyro.sample("w", dist.Laplace(w_loc, w_scale).to_event(1))
#             # `sigma` is scalar
#             sigma = 1e-6 + pyro.sample("sigma", dist.Exponential(sigma_scale)).unsqueeze(-1)
#             mean = rmv(design, w)
#             sd = sigma
#             y = pyro.sample(observation_label, dist.Normal(mean, sd).to_event(1))
#             return y

#     return regression_model