import torch
import math
import warnings

import pyro
from pyro import poutine
from pyro.infer.autoguide.utils import mean_field_entropy
from pyro.contrib.oed.search import Search
from pyro.infer import EmpiricalMarginal, Importance, SVI
from pyro.util import torch_isnan, torch_isinf
from pyro.contrib.util import lexpand
from pyro.optim import optim
# from autograd_minimize import minimize
# from torchmin import minimize
from scipy.optimize import minimize
import scipy as sc
import numpy as np
import matplotlib.pyplot as plt

from scipy import stats
__all__ = [
    "laplace_eig",
    "vi_eig",
    "nmc_eig",
    "donsker_varadhan_eig",
    "posterior_eig",
    "marginal_eig",
    "lfire_eig",
    "vnmc_eig",
    "ace_eig"
]


def laplace_eig(model, design, observation_labels, target_labels, guide, loss, optim, num_steps,
                final_num_samples, y_dist=None, eig=True, **prior_entropy_kwargs):
    """
    Estimates the expected information gain (EIG) by making repeated Laplace approximations to the posterior.

    :param function model: Pyro stochastic function taking `design` as only argument.
    :param torch.Tensor design: Tensor of possible designs.
    :param list observation_labels: labels of sample sites to be regarded as observables.
    :param list target_labels: labels of sample sites to be regarded as latent variables of interest, i.e. the sites
        that we wish to gain information about.
    :param function guide: Pyro stochastic function corresponding to `model`.
    :param loss: a Pyro loss such as `pyro.infer.Trace_ELBO().differentiable_loss`.
    :param optim: optimizer for the loss
    :param int num_steps: Number of gradient steps to take per sampled pseudo-observation.
    :param int final_num_samples: Number of `y` samples (pseudo-observations) to take.
    :param y_dist: Distribution to sample `y` from- if `None` we use the Bayesian marginal distribution.
    :param bool eig: Whether to compute the EIG or the average posterior entropy (APE). The EIG is given by
        `EIG = prior entropy - APE`. If `True`, the prior entropy will be estimated analytically,
        or by Monte Carlo as appropriate for the `model`. If `False` the APE is returned.
    :param dict prior_entropy_kwargs: parameters for estimating the prior entropy: `num_prior_samples` indicating the
        number of samples for a MC estimate of prior entropy, and `mean_field` indicating if an analytic form for
        a mean-field prior should be tried.
    :return: EIG estimate
    :rtype: torch.Tensor
    """

    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if target_labels is not None and isinstance(target_labels, str):
        target_labels = [target_labels]

    ape = _laplace_vi_ape(model, design, observation_labels, target_labels, guide, loss, optim, num_steps,
                          final_num_samples, y_dist=y_dist)
    return _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs)


def _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs):
    mean_field = prior_entropy_kwargs.get("mean_field", True)
    if eig:
        if mean_field:
            try:
                prior_entropy = mean_field_entropy(model, [design], whitelist=target_labels)
            except NotImplemented:
                prior_entropy = monte_carlo_entropy(model, design, target_labels, **prior_entropy_kwargs)
        else:
            prior_entropy = monte_carlo_entropy(model, design, target_labels, **prior_entropy_kwargs)
        return prior_entropy - ape
    else:
        return ape


def _laplace_vi_ape(model, design, observation_labels, target_labels, guide, loss, optim, num_steps,
                    final_num_samples, y_dist=None):

    def posterior_entropy(y_dist, design):
        # Important that y_dist is sampled *within* the function
        y = pyro.sample("conditioning_y", y_dist)
        if len(observation_labels) == 1:
            y = y.unsqueeze(0)
        y_dict = {label: y[i, ...] for i, label in enumerate(observation_labels)}
        conditioned_model = pyro.condition(model, data=y_dict)
        # Here just using SVI to run the MAP optimization
        guide.train()
        SVI(conditioned_model, guide=guide, loss=loss, optim=optim, num_steps=num_steps, num_samples=1).run(design)
        # Recover the entropy
        with poutine.block():
            final_loss = loss(conditioned_model, guide, design)
            guide.finalize(final_loss, target_labels)
            entropy = mean_field_entropy(guide, [design], whitelist=target_labels)
        return entropy

    if y_dist is None:
        y_dist = EmpiricalMarginal(Importance(model, num_samples=final_num_samples).run(design),
                                   sites=observation_labels)

    # Calculate the expected posterior entropy under this distn of y
    loss_dist = EmpiricalMarginal(Search(posterior_entropy).run(y_dist, design))
    ape = loss_dist.mean

    return ape


# Deprecated
def vi_eig(model, design, observation_labels, target_labels, vi_parameters, is_parameters, y_dist=None,
           eig=True, **prior_entropy_kwargs):
    """Estimates the expected information gain (EIG) using variational inference (VI).

    The APE is defined as

        :math:`APE(d)=E_{Y\\sim p(y|\\theta, d)}[H(p(\\theta|Y, d))]`

    where :math:`H[p(x)]` is the `differential entropy
    <https://en.wikipedia.org/wiki/Differential_entropy>`_.
    The APE is related to expected information gain (EIG) by the equation

        :math:`EIG(d)=H[p(\\theta)]-APE(d)`

    in particular, minimising the APE is equivalent to maximising EIG.

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param dict vi_parameters: Variational inference parameters which should include:
        `optim`: an instance of :class:`pyro.Optim`, `guide`: a guide function
        compatible with `model`, `num_steps`: the number of VI steps to make,
        and `loss`: the loss function to use for VI
    :param dict is_parameters: Importance sampling parameters for the
        marginal distribution of :math:`Y`. May include `num_samples`: the number
        of samples to draw from the marginal.
    :param pyro.distributions.Distribution y_dist: (optional) the distribution
        assumed for the response variable :math:`Y`
    :param bool eig: Whether to compute the EIG or the average posterior entropy (APE). The EIG is given by
        `EIG = prior entropy - APE`. If `True`, the prior entropy will be estimated analytically,
        or by Monte Carlo as appropriate for the `model`. If `False` the APE is returned.
    :param dict prior_entropy_kwargs: parameters for estimating the prior entropy: `num_prior_samples` indicating the
        number of samples for a MC estimate of prior entropy, and `mean_field` indicating if an analytic form for
        a mean-field prior should be tried.
    :return: EIG estimate
    :rtype: `torch.Tensor`

    """

    warnings.warn("`vi_eig` is deprecated in favour of the amortized version: `posterior_eig`.", DeprecationWarning)

    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if target_labels is not None and isinstance(target_labels, str):
        target_labels = [target_labels]

    ape = _vi_ape(model, design, observation_labels, target_labels, vi_parameters, is_parameters, y_dist=y_dist)
    return _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs)


def _vi_ape(model, design, observation_labels, target_labels, vi_parameters, is_parameters, y_dist=None):

    def posterior_entropy(y_dist, design):
        # Important that y_dist is sampled *within* the function
        y = pyro.sample("conditioning_y", y_dist)
        y_dict = {label: y[i, ...] for i, label in enumerate(observation_labels)}
        conditioned_model = pyro.condition(model, data=y_dict)
        SVI(conditioned_model, **vi_parameters).run(design)
        # Recover the entropy
        with poutine.block():
            guide = vi_parameters["guide"]
            entropy = mean_field_entropy(guide, [design], whitelist=target_labels)
        return entropy

    if y_dist is None:
        y_dist = EmpiricalMarginal(Importance(model, **is_parameters).run(design),
                                   sites=observation_labels)

    # Calculate the expected posterior entropy under this distn of y
    loss_dist = EmpiricalMarginal(Search(posterior_entropy).run(y_dist, design))
    loss = loss_dist.mean

    return loss

def nmc_eig_light(model, design, observation_labels, target_labels=None,
            N1=10, N2 = 10, M=10, M_prime=None, independent_priors=False, N_seq=1, robust = False):
    """
    N2 = prior
    N1 = likelihood
    M = nested prior
    """

    """
   Nested Monte Carlo estimate of the expected information
    gain (EIG). The estimate is, when there are not any random effects,

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N \\log p(y_n | \\theta_n, d) -
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^M p(y_n | \\theta_m, d)\\right)

    The estimate is, in the presence of random effects,

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N  \\log \\left(\\frac{1}{M'}\\sum_{m=1}^{M'}
        p(y_n | \\theta_n, \\widetilde{\\theta}_{nm}, d)\\right)-
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^{M}
        p(y_n | \\theta_m, \\widetilde{\\theta}_{m}, d)\\right)

    The latter form is used when `M_prime != None`.

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int N: Number of outer expectation samples.
    :param int M: Number of inner expectation samples for `p(y|d)`.
    :param int M_prime: Number of samples for `p(y | theta, d)` if required.
    :param bool independent_priors: Only used when `M_prime` is not `None`. Indicates whether the prior distributions
        for the target variables and the nuisance variables are independent. In this case, it is not necessary to
        sample the targets conditional on the nuisance variables.
    :return: EIG estimate
    :rtype: `torch.Tensor`
    """

    # import pdb
    # pdb.set_trace()
    result = []
    D=400
    for i in range(24):
        design_check = design[0,i]
        print(design_check)
        expanded_design = lexpand(design_check, N1, N2) # N1 copies of the likelihood
        trace = poutine.trace(model).get_trace(expanded_design)
        trace.compute_log_prob()
        conditional_lp = sum(trace.nodes[l]["log_prob"] for l in observation_labels)
        y_dict = {l: lexpand(trace.nodes[l]["value"], 1, M) for l in observation_labels}    

        conditional_model = pyro.condition(model, data=y_dict)
        reexpanded_design = lexpand(design_check, 1, M, N1, N2)  # sample M theta
        retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
        retrace.compute_log_prob()
        
        # design_ = reexpanded_design.squeeze(-1)
        # ka, ke, V = retrace.nodes['w']['value'][...,0], retrace.nodes['w']['value'][...,1], retrace.nodes['w']['value'][...,2]
        # ysi = (D / V) * (ka / (ka - ke)) * (torch.exp(-ke*design_check) - torch.exp(-ka*design_check))
        # sd = torch.sqrt(ysi**2*0.01**2 + 0.1**2)
        # checking = torch.distributions.Normal(ysi,sd)
        # checking1 = checking.log_prob(retrace.nodes['y']['value'].squeeze(-1))
        # marginal_lp = checking1.logsumexp((0,1)) - math.log(M)
        
        marginal_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp((0,1)) \
        - math.log(M)

        intmed = conditional_lp - marginal_lp
        result.append(intmed.unsqueeze(-1))
    

    import pdb
    pdb.set_trace()
    checking = torch.cat(result, dim =-1)
    result_final = torch.mean(checking, (0,1))
    plt.plot(result_final)
    plt.show()
    # checking = torch.distributions.Normal(ysi,sd)
    # checking1 = checking.log_prob(retrace.nodes['y']['value'])
    import pdb
    pdb.set_trace()

def nmc_eig(model, design, observation_labels, target_labels=None,
            N1=10, N2 = 10, M=10, M_prime=None, independent_priors=False, N_seq=1, robust = False):
    """
    N2 = prior
    N1 = likelihood
    M = nested prior
    """

    """
   Nested Monte Carlo estimate of the expected information
    gain (EIG). The estimate is, when there are not any random effects,

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N \\log p(y_n | \\theta_n, d) -
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^M p(y_n | \\theta_m, d)\\right)

    The estimate is, in the presence of random effects,

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N  \\log \\left(\\frac{1}{M'}\\sum_{m=1}^{M'}
        p(y_n | \\theta_n, \\widetilde{\\theta}_{nm}, d)\\right)-
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^{M}
        p(y_n | \\theta_m, \\widetilde{\\theta}_{m}, d)\\right)

    The latter form is used when `M_prime != None`.

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int N: Number of outer expectation samples.
    :param int M: Number of inner expectation samples for `p(y|d)`.
    :param int M_prime: Number of samples for `p(y | theta, d)` if required.
    :param bool independent_priors: Only used when `M_prime` is not `None`. Indicates whether the prior distributions
        for the target variables and the nuisance variables are independent. In this case, it is not necessary to
        sample the targets conditional on the nuisance variables.
    :return: EIG estimate
    :rtype: `torch.Tensor`
    """

    if N_seq > 1:
        s = 0.
        for i in range(N_seq):
            s += nmc_eig(model, design, observation_labels, target_labels, N1=N1, N2=N2, M=M, M_prime=M_prime,
                         independent_priors=independent_priors, N_seq=1, robust=robust)
        return s / N_seq

    if isinstance(observation_labels, str):  # list of strings instead of strings
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    # Take N samples of the model
    expanded_design = lexpand(design, N1, N2) # N1 copies of the likelihood
    trace = poutine.trace(model).get_trace(expanded_design)
    trace.compute_log_prob()
    
    if M_prime is not None:
        y_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in observation_labels}
        theta_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in target_labels}
        theta_dict.update(y_dict)
        # Resample M values of u and compute conditional probabilities
        # WARNING: currently the use of condition does not actually sample
        # the conditional distribution!
        # We need to use some importance weighting
        conditional_model = pyro.condition(model, data=theta_dict)
        if independent_priors:
            reexpanded_design = lexpand(design, M_prime, 1)
        else:
            # Not acceptable to use (M_prime, 1) here - other variables may occur after
            # theta, so need to be sampled conditional upon it
            reexpanded_design = lexpand(design, M_prime, N)
        retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
        retrace.compute_log_prob()
        conditional_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(0) \
            - math.log(M_prime)
    else:
        # This assumes that y are independent conditional on theta
        # Furthermore assume that there are no other variables besides theta
        conditional_lp = sum(trace.nodes[l]["log_prob"] for l in observation_labels)
    
    y_dict = {l: lexpand(trace.nodes[l]["value"], 1, M) for l in observation_labels}
    conditional_model = pyro.condition(model, data=y_dict)

    reexpanded_design = lexpand(design, 1, M, 1, 1)  # sample M theta
    retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
    retrace.compute_log_prob()
    
    # marginal_lp = checking_.logsumexp((0,1)) - math.log(M)
    marginal_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp((0,1)) \
        - math.log(M)

    terms = conditional_lp - marginal_lp

    terms1 = terms.detach()
    nonnan = (~torch.isnan(terms)).sum((0,1)).type_as(terms)
    terms[torch.isnan(terms)] = 0.
    original_result = terms.sum((0,1))/nonnan
    # plt.plot(original_result[0])
    # plt.show()
    # import pdb
    # pdb.set_trace()
    nonnan1 = (~torch.isnan(terms1)).sum((0)).type_as(terms1)
    mean_y = torch.squeeze(terms1.sum(0)/nonnan1)

    result_01 =[]
    result_01_whole = []
    for i in range(len(mean_y[0])):
        opt_result = lambda_cal_scipy(mean_y[:,i], 0.1)
        result_01_whole.append(opt_result)
        result_01.append(-opt_result.fun)

    result_001 = []
    result_001_whole = []
    for i in range(len(mean_y[0])):
        opt_result = lambda_cal_scipy(mean_y[:,i], 0.01)
        result_001_whole.append(opt_result)
        result_001.append(-opt_result.fun)

    result_0001 =[]
    result_0001_whole = []
    for i in range(len(mean_y[0])):
        opt_result = lambda_cal_scipy(mean_y[:,i], 0.001)
        result_0001_whole.append(opt_result)
        result_0001.append(-opt_result.fun)

    result_00001 =[]
    result_00001_whole = []
    for i in range(len(mean_y[0])):
        opt_result = lambda_cal_scipy(mean_y[:,i], 0.0001)
        result_00001_whole.append(opt_result)
        result_00001.append(-opt_result.fun)

    plt.plot(original_result[0], label = 'nmc_eig_prior')
    # plt.plot(true_result[0], 'r', label = 'true_result')
    # plt.plot(result_01, 'k', label = 'robust 0.1')
    plt.plot(result_001, 'g', label = 'robust 0.01')
    plt.plot(result_0001, 'b', label = 'robust 0.001')
    plt.plot(result_00001, 'c', label = 'robust 0.0001')

    plt.legend(loc = 'upper right')
    plt.show()
    ## lambda ambiguity set ##
    import pdb
    pdb.set_trace()
    return torch.sum(terms,(0,1))/nonnan
    # return torch.tensor(result_0001)
    # return torch.tensor(result).reshape(1,11)


# trace = poutine.trace(model).get_trace(expanded_design2)
    # trace.compute_log_prob()
    # import pdb
    # pdb.set_trace()
    # D = 400.
    # design_ = expanded_design.squeeze(-1)
    # ka1, ke1, V1 = trace.nodes['w']['value'][...,0], trace.nodes['w']['value'][...,1], trace.nodes['w']['value'][...,2]
    # ysi = (D / V1) * (ka1 / (ka1 - ke1)) * (torch.exp(-ke1*design_) - torch.exp(-ka1*design_))
    # sd = torch.sqrt(ysi**2*0.01 + 0.1)
    # for i in range(24):
    #     checking = torch.distributions.Normal(ysi[...,i],sd[...,i])
    #     checking1 = checking.log_prob(trace.nodes['y']['value'][...,i,0])
    #     print(torch.norm(trace.nodes['y']['log_prob'][...,i] - checking1))
    #     print(torch.max(trace.nodes['y']['log_prob'][...,i] - checking1))

def lambda_cal_scipy(intmed, epsilon, max_bounds = 1e10):
    intmed = -intmed.numpy()
    max_intmed = max(intmed)
    intmed= intmed - max_intmed
    def lambda_scipy_curry(lam):
        return lam* epsilon + lam*np.log(np.sum(np.exp(intmed/lam))/len(intmed)) + max_intmed
    lam = np.array(1.4)
    bnds = ((1e-32,max_bounds),)
    result = minimize(lambda_scipy_curry, lam, method='Nelder-Mead', bounds=bnds)
    return result 

def lambda_cal_max_scipy(intmed, epsilon, max_bounds = 1e10):
    intmed = intmed.numpy()
    max_intmed = max(intmed)
    intmed= intmed - max_intmed
    def lambda_scipy_curry(lam):
        return lam* epsilon + lam*np.log(np.sum(np.exp(intmed/lam))/len(intmed)) + max_intmed
    lam = np.array(1.4)
    bnds = ((1e-32,max_bounds),)
    result = minimize(lambda_scipy_curry, lam, method='Nelder-Mead', bounds=bnds)
    return result 


def nmc_eig_jd(model, design, observation_labels, target_labels=None,
            N=100, M=10, M_prime=None, independent_priors=False, N_seq=1, robust = False):
    """
   Nested Monte Carlo estimate of the expected information
    gain (EIG). The estimate is, when there are not any random effects,

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N \\log p(y_n | \\theta_n, d) -
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^M p(y_n | \\theta_m, d)\\right)

    The estimate is, in the presence of random effects,

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N  \\log \\left(\\frac{1}{M'}\\sum_{m=1}^{M'}
        p(y_n | \\theta_n, \\widetilde{\\theta}_{nm}, d)\\right)-
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^{M}
        p(y_n | \\theta_m, \\widetilde{\\theta}_{m}, d)\\right)

    The latter form is used when `M_prime != None`.

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int N: Number of outer expectation samples.
    :param int M: Number of inner expectation samples for `p(y|d)`.
    :param int M_prime: Number of samples for `p(y | theta, d)` if required.
    :param bool independent_priors: Only used when `M_prime` is not `None`. Indicates whether the prior distributions
        for the target variables and the nuisance variables are independent. In this case, it is not necessary to
        sample the targets conditional on the nuisance variables.
    :return: EIG estimate
    :rtype: `torch.Tensor`
    """

    if N_seq > 1:
        s = 0.
        for i in range(N_seq):
            s += nmc_eig(model, design, observation_labels, target_labels, N=N, M=M, M_prime=M_prime,
                         independent_priors=independent_priors, N_seq=1, robust=robust)
        return s / N_seq

    if isinstance(observation_labels, str):  # list of strings instead of strings
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    # Take N samples of the model
    expanded_design = lexpand(design, N)  # N copies of the model
    trace = poutine.trace(model).get_trace(expanded_design)
    trace.compute_log_prob()

    if M_prime is not None:
        y_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in observation_labels}
        theta_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in target_labels}
        theta_dict.update(y_dict)
        # Resample M values of u and compute conditional probabilities
        # WARNING: currently the use of condition does not actually sample
        # the conditional distribution!
        # We need to use some importance weighting
        conditional_model = pyro.condition(model, data=theta_dict)
        if independent_priors:
            reexpanded_design = lexpand(design, M_prime, 1)
        else:
            # Not acceptable to use (M_prime, 1) here - other variables may occur after
            # theta, so need to be sampled conditional upon it
            reexpanded_design = lexpand(design, M_prime, N)
        retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
        retrace.compute_log_prob()
        conditional_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(0) \
            - math.log(M_prime)
    else:
        # This assumes that y are independent conditional on theta
        # Furthermore assume that there are no other variables besides theta
        conditional_lp = sum(trace.nodes[l]["log_prob"] for l in observation_labels)
    
    y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
    # Resample M values of theta and compute conditional probabilities
    conditional_model = pyro.condition(model, data=y_dict)
    # Using (M, 1) instead of (M, N) - acceptable to re-use thetas between ys because
    # theta comes before y in graphical model
    reexpanded_design = lexpand(design, M, 1)  # sample M theta
    retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
    retrace.compute_log_prob()
    marginal_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(0) \
        - math.log(M)

    terms = conditional_lp - marginal_lp
    nonnan = (~torch.isnan(terms)).sum(0).type_as(terms)
    terms[torch.isnan(terms)] = 0.
    original_result = terms.sum(0)/nonnan

    intmed = conditional_lp.detach() - marginal_lp.detach()
    # import pdb
    # pdb.set_trace()
 

    result_001 = []
    result_001_whole = []
    for i in range(len(intmed[0])):
        opt_result = lambda_cal_torch(intmed[:,i], 0.01)
        # opt_result = lambda_cal_scipy(intmed[:,i], 0.1)
        result_001_whole.append(opt_result)
        result_001.append(opt_result.fun)
    result_001 = -torch.tensor(result_001).reshape(1,20)

    result_0001 =[]
    result_0001_whole = []
    for i in range(len(intmed[0])):
        opt_result = lambda_cal_torch(intmed[:,i], 0.001)
        # opt_result = lambda_cal_scipy(intmed[:,i], 0.00)
        result_0001_whole.append(opt_result)
        result_0001.append(opt_result.fun)
    result_0001 = -torch.tensor(result_0001).reshape(1,11)

    result_00001 =[]
    result_00001_whole = []
    for i in range(len(intmed[0])):
        opt_result = lambda_cal_torch(intmed[:,i], 0.0001)
        # opt_result = lambda_cal_scipy(intmed[:,i], 00001)
        result_00001_whole.append(opt_result)
        result_00001.append(opt_result.fun)
    result_00001 = -torch.tensor(result_00001).reshape(1,11)

    result_0 =[]
    result_0_whole = []
    for i in range(len(intmed[0])):
        opt_result = lambda_cal_torch(intmed[:,i], 0)
        # opt_result = lambda_cal_scipy(intmed[:,i], 00001)
        result_0_whole.append(opt_result)

        result_0.append(opt_result)

    result_0 = torch.tensor(result_0)    

    true_result = torch.tensor([[1.7640, 4.0205, 4.3078, 4.4455, 4.5153, 4.5402, 4.5267, 4.4715, 4.3578,
         4.1317, 3.4544]])

    plt.plot(original_result[0], label = 'nmc_eig')
    plt.plot(true_result[0], 'r', label = 'true_result')
    plt.plot(result_0[0], 'm', label = 'epsilon = 0')
    plt.plot(result_01[0], 'k', label = 'robust 0.1')
    plt.plot(result_001[0], 'g', label = 'robust 0.01')
    plt.plot(result_0001[0], 'b', label = 'robust 0.001')
    plt.plot(result_00001[0], 'c', label = 'robust 0.0001')
    plt.legend(loc = 'upper right')
    plt.show()
    # import pdb
    # pdb.set_trace()
    return terms.sum(0)/nonnan
    # return torch.tensor(result).reshape(1,11)

def lambda_cal_torch(intmed, epsilon):
    import pdb
    pdb.set_trace()
    intmed = torch.tensor(clean_list(intmed))
    if epsilon == 0:
        return torch.mean(intmed)
    def lambda_scipy_curry(lam):
        return lam* epsilon + lam*torch.log(torch.sum(torch.exp(intmed/lam*-1.))/len(intmed))
    lam = torch.tensor(2.)
    result = minimize(lambda_scipy_curry, lam, method='l-bfgs')
    return result 

def clean_list(intmed):
    intmed2 = [value for value in intmed if value <= 50] #and value >= -20]
    return intmed2

def nmc_eig_orig(model, design, observation_labels, target_labels=None,
            N=100, M=10, M_prime=None, independent_priors=False, N_seq=1):
    """
   Nested Monte Carlo estimate of the expected information
    gain (EIG). The estimate is, when there are not any random effects,
    .. math::
        \\frac{1}{N}\\sum_{n=1}^N \\log p(y_n | \\theta_n, d) -
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^M p(y_n | \\theta_m, d)\\right)
    The estimate is, in the presence of random effects,
    .. math::
        \\frac{1}{N}\\sum_{n=1}^N  \\log \\left(\\frac{1}{M'}\\sum_{m=1}^{M'}
        p(y_n | \\theta_n, \\widetilde{\\theta}_{nm}, d)\\right)-
        \\frac{1}{N}\\sum_{n=1}^N \\log \\left(\\frac{1}{M}\\sum_{m=1}^{M}
        p(y_n | \\theta_m, \\widetilde{\\theta}_{m}, d)\\right)
    The latter form is used when `M_prime != None`.
    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int N: Number of outer expectation samples.
    :param int M: Number of inner expectation samples for `p(y|d)`.
    :param int M_prime: Number of samples for `p(y | theta, d)` if required.
    :param bool independent_priors: Only used when `M_prime` is not `None`. Indicates whether the prior distributions
        for the target variables and the nuisance variables are independent. In this case, it is not necessary to
        sample the targets conditional on the nuisance variables.
    :return: EIG estimate
    :rtype: `torch.Tensor`
    """

    if N_seq > 1:
        s = 0.
        for i in range(N_seq):
            s += nmc_eig(model, design, observation_labels, target_labels, N=N, M=M, M_prime=M_prime,
                         independent_priors=independent_priors, N_seq=1)
        return s / N_seq

    if isinstance(observation_labels, str):  # list of strings instead of strings
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    # Take N samples of the model
    expanded_design = lexpand(design, N)  # N copies of the model
    trace = poutine.trace(model).get_trace(expanded_design)
    trace.compute_log_prob()

    import pdb
    pdb.set_trace()
    if M_prime is not None:
        y_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in observation_labels}
        theta_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in target_labels}
        theta_dict.update(y_dict)
        # Resample M values of u and compute conditional probabilities
        # WARNING: currently the use of condition does not actually sample
        # the conditional distribution!
        # We need to use some importance weighting
        conditional_model = pyro.condition(model, data=theta_dict)
        if independent_priors:
            reexpanded_design = lexpand(design, M_prime, 1)
        else:
            # Not acceptable to use (M_prime, 1) here - other variables may occur after
            # theta, so need to be sampled conditional upon it
            reexpanded_design = lexpand(design, M_prime, N)
        retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
        retrace.compute_log_prob()
        conditional_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(0) \
            - math.log(M_prime)
    else:
        # This assumes that y are independent conditional on theta
        # Furthermore assume that there are no other variables besides theta
        conditional_lp = sum(trace.nodes[l]["log_prob"] for l in observation_labels)

    y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
    # Resample M values of theta and compute conditional probabilities
    conditional_model = pyro.condition(model, data=y_dict)
    # Using (M, 1) instead of (M, N) - acceptable to re-use thetas between ys because
    # theta comes before y in graphical model
    reexpanded_design = lexpand(design, M, 1)  # sample M theta
    retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
    retrace.compute_log_prob()
    marginal_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(0) \
        - math.log(M)

    import pdb
    pdb.set_trace()

    terms = conditional_lp - marginal_lp
    nonnan = (~torch.isnan(terms)).sum(0).type_as(terms)
    terms[torch.isnan(terms)] = 0.
    return terms.sum(0)/nonnan

def donsker_varadhan_eig(model, design, observation_labels, target_labels,
                         num_samples, num_steps, T, optim, return_history=False,
                         final_design=None, final_num_samples=None):
    """
    Donsker-Varadhan estimate of the expected information gain (EIG).

    The Donsker-Varadhan representation of EIG is

    .. math::

        \\sup_T E_{p(y, \\theta | d)}[T(y, \\theta)] - \\log E_{p(y|d)p(\\theta)}[\\exp(T(\\bar{y}, \\bar{\\theta}))]

    where :math:`T` is any (measurable) function.

    This methods optimises the loss function over a pre-specified class of
    functions `T`.

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int num_samples: Number of samples per iteration.
    :param int num_steps: Number of optimisation steps.
    :param function or torch.nn.Module T: optimisable function `T` for use in the
        Donsker-Varadhan loss function.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param int final_num_samples: The number of samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :return: EIG estimate, optionally includes full optimisatio history
    :rtype: `torch.Tensor` or `tuple`
    """
    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]
    loss = _donsker_varadhan_loss(model, T, observation_labels, target_labels)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim, return_history,
                            final_design, final_num_samples)


def posterior_eig(model, design, observation_labels, target_labels, num_samples, num_steps, guide, optim,
                  return_history=False, final_design=None, final_num_samples=None, eig=True, prior_entropy_kwargs={},
                  *args, **kwargs):
    """
    Posterior estimate of expected information gain (EIG) computed from the average posterior entropy (APE)
    using `EIG = prior entropy - APE`. See [1] for full details.

    The posterior representation of APE is

        :math:`sup_{q}E_{p(y, \\theta | d)}[\\log q(\\theta | y, d)]`

    where :math:`q` is any distribution on :math:`\\theta`.

    This method optimises the loss over a given guide family `guide`
    representing :math:`q`.

    [1] Foster, Adam, et al. "Variational Bayesian Optimal Experimental Design." arXiv preprint arXiv:1903.05480 (2019).

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int num_samples: Number of samples per iteration.
    :param int num_steps: Number of optimisation steps.
    :param function guide: guide family for use in the (implicit) posterior estimation.
        The parameters of `guide` are optimised to maximise the posterior
        objective.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param int final_num_samples: The number of samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :param bool eig: Whether to compute the EIG or the average posterior entropy (APE). The EIG is given by
        `EIG = prior entropy - APE`. If `True`, the prior entropy will be estimated analytically,
        or by Monte Carlo as appropriate for the `model`. If `False` the APE is returned.
    :param dict prior_entropy_kwargs: parameters for estimating the prior entropy: `num_prior_samples` indicating the
        number of samples for a MC estimate of prior entropy, and `mean_field` indicating if an analytic form for
        a mean-field prior should be tried.
    :return: EIG estimate, optionally includes full optimisation history
    :rtype: `torch.Tensor` or `tuple`
    """
    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    ape = _posterior_ape(model, design, observation_labels, target_labels, num_samples, num_steps, guide, optim,
                         return_history=return_history, final_design=final_design, final_num_samples=final_num_samples,
                         *args, **kwargs)
    return _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs)


def _posterior_ape(model, design, observation_labels, target_labels,
                   num_samples, num_steps, guide, optim, return_history=False,
                   final_design=None, final_num_samples=None, *args, **kwargs):

    loss = _posterior_loss(model, guide, observation_labels, target_labels, *args, **kwargs)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim, return_history,
                            final_design, final_num_samples)


def marginal_eig(model, design, observation_labels, target_labels,
                 num_samples, num_steps, guide, optim, return_history=False,
                 final_design=None, final_num_samples=None):
    """Estimate EIG by estimating the marginal entropy :math:`p(y|d)`. See [1] for full details.

    The marginal representation of EIG is

        :math:`inf_{q}E_{p(y, \\theta | d)}\\left[\\log \\frac{p(y | \\theta, d)}{q(y | d)} \\right]`

    where :math:`q` is any distribution on :math:`y`.

    .. warning :: this method does **not** estimate the correct quantity in the presence of random effects.

    [1] Foster, Adam, et al. "Variational Bayesian Optimal Experimental Design." arXiv preprint arXiv:1903.05480 (2019).

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int num_samples: Number of samples per iteration.
    :param int num_steps: Number of optimisation steps.
    :param function guide: guide family for use in the marginal estimation.
        The parameters of `guide` are optimised to maximise the log-likelihood objective.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param int final_num_samples: The number of samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :return: EIG estimate, optionally includes full optimisation history
    :rtype: `torch.Tensor` or `tuple`
    """

    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]
    loss = _marginal_loss(model, guide, observation_labels, target_labels)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim, return_history,
                            final_design, final_num_samples)


def marginal_likelihood_eig(model, design, observation_labels, target_labels,
                            num_samples, num_steps, marginal_guide, cond_guide, optim,
                            return_history=False, final_design=None, final_num_samples=None):
    """Estimates EIG by estimating the marginal entropy, that of :math:`p(y|d)`,
    *and* the conditional entropy, of :math:`p(y|\\theta, d)`, both via Gibbs' Inequality. See [1] for full details.

    [1] Foster, Adam, et al. "Variational Bayesian Optimal Experimental Design." arXiv preprint arXiv:1903.05480 (2019).

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int num_samples: Number of samples per iteration.
    :param int num_steps: Number of optimisation steps.
    :param function marginal_guide: guide family for use in the marginal estimation.
        The parameters of `guide` are optimised to maximise the log-likelihood objective.
    :param function cond_guide: guide family for use in the likelihood (conditional) estimation.
        The parameters of `guide` are optimised to maximise the log-likelihood objective.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param int final_num_samples: The number of samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :return: EIG estimate, optionally includes full optimisation history
    :rtype: `torch.Tensor` or `tuple`
    """

    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]
    loss = _marginal_likelihood_loss(model, marginal_guide, cond_guide, observation_labels, target_labels)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim, return_history,
                            final_design, final_num_samples)


def lfire_eig(model, design, observation_labels, target_labels,
              num_y_samples, num_theta_samples, num_steps, classifier, optim, return_history=False,
              final_design=None, final_num_samples=None):
    """Estimates the EIG using the method of Likelihood-Free Inference by Ratio Estimation (LFIRE) as in [1].
    LFIRE is run separately for several samples of :math:`\\theta`.

    [1] Kleinegesse, Steven, and Michael Gutmann. "Efficient Bayesian Experimental Design for Implicit Models."
    arXiv preprint arXiv:1810.09912 (2018).

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param int num_y_samples: Number of samples to take in :math:`y` for each :math:`\\theta`.
    :param: int num_theta_samples: Number of initial samples in :math:`\\theta` to take. The likelihood ratio
                                   is estimated by LFIRE for each sample.
    :param int num_steps: Number of optimisation steps.
    :param function classifier: a Pytorch or Pyro classifier used to distinguish between samples of :math:`y` under
                                :math:`p(y|d)` and samples under :math:`p(y|\\theta,d)` for some :math:`\\theta`.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param int final_num_samples: The number of samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :return: EIG estimate, optionally includes full optimisation history
    :rtype: `torch.Tensor` or `tuple`
    """
    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    # Take N samples of the model
    expanded_design = lexpand(design, num_theta_samples)
    trace = poutine.trace(model).get_trace(expanded_design)

    theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}
    cond_model = pyro.condition(model, data=theta_dict)

    loss = _lfire_loss(model, cond_model, classifier, observation_labels, target_labels)
    out = opt_eig_ape_loss(expanded_design, loss, num_y_samples, num_steps, optim, return_history,
                           final_design, final_num_samples)
    if return_history:
        return out[0], out[1].sum(0) / num_theta_samples
    else:
        return out.sum(0) / num_theta_samples


def ace_eig(model, design, observation_labels, target_labels,
             num_samples, num_steps, guide, optim, return_history=False,
             final_design=None, final_num_samples=None):
    """Estimates the EIG using Variational Nested Monte Carlo (VNMC). The VNMC estimate [1] is

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N \\left[ \\log p(y_n | \\theta_n, d) -
         \\log \\left(\\frac{1}{M}\\sum_{m=1}^M \\frac{p(\\theta_{mn})p(y_n | \\theta_{mn}, d)}
         {q(\\theta_{mn} | y_n)} \\right) \\right]

    where :math:`q(\\theta | y)` is the learned variational posterior approximation and
    :math:`\\theta_n, y_n \\sim p(\\theta, y | d)`, :math:`\\theta_{mn} \\sim q(\\theta|y=y_n)`.

    As :math:`N \\to \\infty` this is an upper bound on EIG. We minimise this upper bound by stochastic gradient
    descent.

    [1] Foster, Adam, et al. "Variational Bayesian Optimal Experimental Design." arXiv preprint arXiv:1903.05480 (2019).

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param tuple num_samples: Number of (:math:`N, M`) samples per iteration.
    :param int num_steps: Number of optimisation steps.
    :param function guide: guide family for use in the posterior estimation.
        The parameters of `guide` are optimised to minimise the VNMC upper bound.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param tuple final_num_samples: The number of (:math:`N, M`) samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :return: EIG estimate, optionally includes full optimisation history
    :rtype: `torch.Tensor` or `tuple`
    """
    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]
    eig_loss = _ace_eig_loss(model, guide, observation_labels, target_labels)
    loss = neg_loss(eig_loss)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim, return_history,
                            final_design, final_num_samples)

def neg_loss(loss):
    def new_loss(*args, **kwargs):
        return (-a for a in loss(*args, **kwargs))

    return new_loss


def vnmc_eig(model, design, observation_labels, target_labels,
             num_samples, num_steps, guide, optim, return_history=False,
             final_design=None, final_num_samples=None):
    """Estimates the EIG using Variational Nested Monte Carlo (VNMC). The VNMC estimate [1] is

    .. math::

        \\frac{1}{N}\\sum_{n=1}^N \\left[ \\log p(y_n | \\theta_n, d) -
         \\log \\left(\\frac{1}{M}\\sum_{m=1}^M \\frac{p(\\theta_{mn})p(y_n | \\theta_{mn}, d)}
         {q(\\theta_{mn} | y_n)} \\right) \\right]

    where :math:`q(\\theta | y)` is the learned variational posterior approximation and
    :math:`\\theta_n, y_n \\sim p(\\theta, y | d)`, :math:`\\theta_{mn} \\sim q(\\theta|y=y_n)`.

    As :math:`N \\to \\infty` this is an upper bound on EIG. We minimise this upper bound by stochastic gradient
    descent.

    [1] Foster, Adam, et al. "Variational Bayesian Optimal Experimental Design." arXiv preprint arXiv:1903.05480 (2019).

    :param function model: A pyro model accepting `design` as only argument.
    :param torch.Tensor design: Tensor representation of design
    :param list observation_labels: A subset of the sample sites
        present in `model`. These sites are regarded as future observations
        and other sites are regarded as latent variables over which a
        posterior is to be inferred.
    :param list target_labels: A subset of the sample sites over which the posterior
        entropy is to be measured.
    :param tuple num_samples: Number of (:math:`N, M`) samples per iteration.
    :param int num_steps: Number of optimisation steps.
    :param function guide: guide family for use in the posterior estimation.
        The parameters of `guide` are optimised to minimise the VNMC upper bound.
    :param pyro.optim.Optim optim: Optimiser to use.
    :param bool return_history: If `True`, also returns a tensor giving the loss function
        at each step of the optimisation.
    :param torch.Tensor final_design: The final design tensor to evaluate at. If `None`, uses
        `design`.
    :param tuple final_num_samples: The number of (:math:`N, M`) samples to use at the final evaluation, If `None,
        uses `num_samples`.
    :return: EIG estimate, optionally includes full optimisation history
    :rtype: `torch.Tensor` or `tuple`
    """
    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]
    loss = _vnmc_eig_loss(model, guide, observation_labels, target_labels)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim, return_history,
                            final_design, final_num_samples)


def elbo_learn(model, design, observation_labels, target_labels,
               num_samples, num_steps, guide, data, optim):

    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]
    loss = elbo(model, guide, data, observation_labels, target_labels)
    return opt_eig_ape_loss(design, loss, num_samples, num_steps, optim)


def opt_eig_ape_loss(design, loss_fn, num_samples, num_steps, optim, return_history=False,
                     final_design=None, final_num_samples=None):

    if final_design is None:
        final_design = design
    if final_num_samples is None:
        final_num_samples = num_samples

    params = None
    history = []
    for step in range(num_steps):
        if params is not None:
            pyro.infer.util.zero_grads(params)
        with poutine.trace(param_only=True) as param_capture:
            agg_loss, loss = loss_fn(design, num_samples, evaluation=return_history)
        params = set(site["value"].unconstrained()
                     for site in param_capture.trace.nodes.values())
        if torch.isnan(agg_loss):
            raise ArithmeticError("Encountered NaN loss in opt_eig_ape_loss")
        agg_loss.backward(retain_graph=True)
        if return_history:
            history.append(loss)
        optim(params)
        try:
            optim.step()
        except AttributeError:
            pass

    _, loss = loss_fn(final_design, final_num_samples, evaluation=True)
    if return_history:
        return torch.stack(history), loss
    else:
        return loss


def monte_carlo_entropy(model, design, target_labels, num_prior_samples=1000):
    """Computes a Monte Carlo estimate of the entropy of `model` assuming that each of sites in `target_labels` is
    independent and the entropy is to be computed for that subset of sites only.
    """

    if isinstance(target_labels, str):
        target_labels = [target_labels]

    expanded_design = lexpand(design, num_prior_samples)
    trace = pyro.poutine.trace(model).get_trace(expanded_design)
    trace.compute_log_prob()
    lp = sum(trace.nodes[l]["log_prob"] for l in target_labels)
    return -lp.sum(0) / num_prior_samples


def _donsker_varadhan_loss(model, T, observation_labels, target_labels):
    """DV loss: to evaluate directly use `donsker_varadhan_eig` setting `num_steps=0`."""

    ewma_log = EwmaLog(alpha=0.90)

    def loss_fn(design, num_particles, **kwargs):

        try:
            pyro.module("T", T)
        except AssertionError:
            pass

        expanded_design = lexpand(design, num_particles)

        # Unshuffled data
        unshuffled_trace = poutine.trace(model).get_trace(expanded_design)
        y_dict = {l: unshuffled_trace.nodes[l]["value"] for l in observation_labels}

        # Shuffled data
        # Not actually shuffling, resimulate for safety
        conditional_model = pyro.condition(model, data=y_dict)
        shuffled_trace = poutine.trace(conditional_model).get_trace(expanded_design)

        T_joint = T(expanded_design, unshuffled_trace, observation_labels, target_labels)
        T_independent = T(expanded_design, shuffled_trace, observation_labels, target_labels)

        joint_expectation = T_joint.sum(0)/num_particles

        A = T_independent - math.log(num_particles)
        s, _ = torch.max(A, dim=0)
        independent_expectation = s + ewma_log((A - s).exp().sum(dim=0), s)

        loss = joint_expectation - independent_expectation
        # Switch sign, sum over batch dimensions for scalar loss
        agg_loss = -loss.sum()
        return agg_loss, loss

    return loss_fn


def _posterior_loss(model, guide, observation_labels, target_labels, analytic_entropy=False):
    """Posterior loss: to evaluate directly use `posterior_eig` setting `num_steps=0`, `eig=False`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N1, N2 = num_particles
        expanded_design = lexpand(design, N1, N2)
        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict = {l: trace.nodes[l]["value"] for l in observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}

        # Run through q(theta | y, d)
        conditional_guide = pyro.condition(guide, data=theta_dict)
        cond_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, expanded_design, observation_labels, target_labels)
        cond_trace.compute_log_prob()
        if evaluation and analytic_entropy:
            import pdb
            pdb.set_trace()
            loss = mean_field_entropy(
                guide, [y_dict, expanded_design, observation_labels, target_labels],
                whitelist=target_labels).sum(0) / num_particles
            agg_loss = loss.sum()
        else:
            terms = -sum(cond_trace.nodes[l]["log_prob"] for l in target_labels)
            agg_loss, loss = _safe_mean_terms_2d(terms)
        if evaluation:
            import pdb
            pdb.set_trace()
        return agg_loss, loss

    return loss_fn


def _marginal_loss(model, guide, observation_labels, target_labels):
    """Marginal loss: to evaluate directly use `marginal_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        # import pdb
        # pdb.set_trace()
        N1, N2 = num_particles

        expanded_design = lexpand(design, N1, N2)

        # Sample from p(y | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict = {l: trace.nodes[l]["value"] for l in observation_labels}

        # Run through q(y | d)
        conditional_guide = pyro.condition(guide, data=y_dict)
        cond_trace = poutine.trace(conditional_guide).get_trace(
             expanded_design, observation_labels, target_labels)
        cond_trace.compute_log_prob()

        terms = -sum(cond_trace.nodes[l]["log_prob"] for l in observation_labels)
        # At eval time, add p(y | theta, d) terms
        if evaluation:
            trace.compute_log_prob()
            terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)

        return _safe_mean_terms_2d(terms)

    return loss_fn


def _marginal_likelihood_loss(model, marginal_guide, likelihood_guide, observation_labels, target_labels):
    """Marginal_likelihood loss: to evaluate directly use `marginal_likelihood_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):

        expanded_design = lexpand(design, num_particles)

        # Sample from p(y | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict = {l: trace.nodes[l]["value"] for l in observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}

        # Run through q(y | d)
        qyd = pyro.condition(marginal_guide, data=y_dict)
        marginal_trace = poutine.trace(qyd).get_trace(
             expanded_design, observation_labels, target_labels)
        marginal_trace.compute_log_prob()

        # Run through q(y | theta, d)
        qythetad = pyro.condition(likelihood_guide, data=y_dict)
        cond_trace = poutine.trace(qythetad).get_trace(
                theta_dict, expanded_design, observation_labels, target_labels)
        cond_trace.compute_log_prob()
        terms = -sum(marginal_trace.nodes[l]["log_prob"] for l in observation_labels)

        # At evaluation time, use the right estimator, q(y | theta, d) - q(y | d)
        # At training time, use -q(y | theta, d) - q(y | d) so gradients go the same way
        if evaluation:
            terms += sum(cond_trace.nodes[l]["log_prob"] for l in observation_labels)
        else:
            terms -= sum(cond_trace.nodes[l]["log_prob"] for l in observation_labels)

        return _safe_mean_terms(terms)

    return loss_fn


def _lfire_loss(model_marginal, model_conditional, h, observation_labels, target_labels):
    """LFIRE loss: to evaluate directly use `lfire_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):

        try:
            pyro.module("h", h)
        except AssertionError:
            pass

        expanded_design = lexpand(design, num_particles)
        model_conditional_trace = poutine.trace(model_conditional).get_trace(expanded_design)

        if not evaluation:
            model_marginal_trace = poutine.trace(model_marginal).get_trace(expanded_design)

            h_joint = h(expanded_design, model_conditional_trace, observation_labels, target_labels)
            h_independent = h(expanded_design, model_marginal_trace, observation_labels, target_labels)

            terms = torch.nn.functional.softplus(-h_joint) + torch.nn.functional.softplus(h_independent)
            return _safe_mean_terms(terms)

        else:
            h_joint = h(expanded_design, model_conditional_trace, observation_labels, target_labels)
            return _safe_mean_terms(h_joint)

    return loss_fn

def _ace_eig_loss(model, guide, observation_labels, target_labels):
    
    ### ace but change the name for now.
    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N1, N2, M1, M2 = num_particles
        expanded_design = lexpand(design, N1, N2)
      
        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict = {l: lexpand(trace.nodes[l]["value"], M1, M2) for l in observation_labels}
        y_dict_unexp = {l: trace.nodes[l]["value"] for l in observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}
        import pdb
        pdb.set_trace()
        trace.compute_log_prob()
        # prior + likelihood
        marginal_terms_cross = sum(trace.nodes[l]["log_prob"] for l in observation_labels)
        marginal_terms_cross += sum(trace.nodes[l]["log_prob"] for l in target_labels)
        
        
        reexpanded_design = lexpand(expanded_design, M1, M2)
        reguide_trace = poutine.trace(pyro.condition(guide, data=theta_dict)).get_trace(
            y_dict_unexp, expanded_design, observation_labels, target_labels
        )
        import pdb
        pdb.set_trace()
        reguide_trace.compute_log_prob()
        intmed = sum(reguide_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_cross -= torch.sum(intmed,-1)
        
        # Sample M times from q(theta | y, d) for each y
        conditional_guide = pyro.condition(guide, data=y_dict)
        
        guide_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels)

        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict)
        if torch.sum(guide_trace.nodes['w']['value']<0):
            import pdb
            pdb.set_trace()
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        modelp = pyro.condition(model, data=theta_y_dict)

        model_trace = poutine.trace(modelp).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        # - posterior distribution
        intmed1 = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal = torch.sum(intmed1, -1)
        # likelihood + # prior
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)

        marginal_terms = torch.cat([lexpand(marginal_terms_cross, 1, 1), marginal_terms_proposal], dim = 1)
        terms = -marginal_terms.logsumexp((0,1)) + math.log(M1*M2 + 1)
        if evaluation:
            import pdb
            pdb.set_trace()
            likelihood = sum(trace.nodes[l]["log_prob"] for l in observation_labels)
<<<<<<< HEAD
        
            ## ACE calculation
            terms += likelihood
            terms1 = terms.detach()
            nonnan1 = (~torch.isnan(terms1)).sum(0).type_as(terms1)
            mean_y = torch.squeeze(terms1.sum(0)/nonnan1)
            # true_eig = torch.mean(mean_y,0)
            ace_result = torch.mean(terms1, (0,1))

            ## VNMC calculation
            terms2 = -marginal_terms_proposal.detach().logsumexp((0,1)) + math.log(M1*M2) 
            terms2 += likelihood
            terms3 = terms2.detach()
            nonnan2 = (~torch.isnan(terms3)).sum(0).type_as(terms3)
            mean_y_ = torch.squeeze(terms3.sum(0)/nonnan2)

            vnmc_result = torch.mean(terms3, (0,1))

            ## ACE-REIG Upper bound
            result_01 =[]
            result_01_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_max_scipy(mean_y[:,i], 0.1)
                result_01_whole.append(opt_result)
                result_01.append(opt_result.fun)
=======

            ## ACE calculation
            terms += likelihood
            terms1 = terms.detach()
            # nonnan1 = (~torch.isnan(terms1)).sum(0).type_as(terms1)
            # mean_y_ = torch.squeeze(terms1.sum(0)/nonnan1)
            
            ## VNMC calculation
            terms2 = -marginal_terms_proposal.detach().logsumexp((0,1)) + math.log(M1*M2) 
            terms2 += likelihood
            # nonnan2 = (~torch.isnan(terms1)).sum(0).type_as(terms2)
            # terms3 = terms2.detach()
            # mean_y_vnmc = torch.squeeze(terms3.sum(0)/nonnan2)

            # 100 samples in posterior
            terms_100_ace = -marginal_terms[0,:101].detach().logsumexp(0) + math.log(101)
            terms_100_vnmc = -marginal_terms[0,1:101].detach().logsumexp(0) + math.log(100)
            terms_100_ace += likelihood
            terms_100_vnmc += likelihood
            
            ## 30 samples in posterior
            terms_30_ace = -marginal_terms[0,:31].detach().logsumexp(0) + math.log(31)
            terms_30_vnmc = -marginal_terms[0,1:31].detach().logsumexp(0) + math.log(30)
            terms_30_ace += likelihood
            terms_30_vnmc += likelihood

            ## 10 samples in posterior
            terms_10_ace = -marginal_terms[0,:11].detach().logsumexp(0) + math.log(11)
            terms_10_vnmc = -marginal_terms[0,1:11].detach().logsumexp(0) + math.log(10)
            terms_10_ace += likelihood
            terms_10_vnmc += likelihood

            nonnan1 = (~torch.isnan(terms_10_ace)).sum(0).type_as(terms_10_ace)
            nonnan2 = (~torch.isnan(terms_10_vnmc)).sum(0).type_as(terms_10_vnmc)
            mean_y_ = torch.squeeze(terms_10_ace.sum(0)/nonnan1)
            mean_y_vnmc = torch.squeeze(terms_10_vnmc.sum(0)/nonnan2)

            # nonnan1 = (~torch.isnan(terms_30_ace)).sum(0).type_as(terms_30_ace)
            # nonnan2 = (~torch.isnan(terms_30_vnmc)).sum(0).type_as(terms_30_vnmc)
            # mean_y_ = torch.squeeze(terms_30_ace.sum(0)/nonnan1)
            # mean_y_vnmc = torch.squeeze(terms_30_vnmc.sum(0)/nonnan2)


            ## ACE-REIG Lower bound
            # result_01 =[]
            # result_01_whole = []
            # for i in range(len(mean_y_[0])):
            #     opt_result = lambda_cal_scipy(mean_y_[:,i], 0.1)
            #     result_01_whole.append(opt_result)
            #     result_01.append(-opt_result.fun)
            
            # result_001 = []
            # result_001_whole = []
            # for i in range(len(mean_y_[0])):
            #     opt_result = lambda_cal_scipy(mean_y_[:,i], 0.01)
            #     result_001_whole.append(opt_result)
            #     result_001.append(-opt_result.fun)

            # result_0001 =[]
            # result_0001_whole = []
            # for i in range(len(mean_y_[0])):
            #     opt_result = lambda_cal_scipy(mean_y_[:,i], 0.001)
            #     result_0001_whole.append(opt_result)
            #     result_0001.append(-opt_result.fun)
            
            ## ACE-REIG Upper bound  
            aresult_01 =[]
            aresult_01_whole = []
            for i in range(len(mean_y_[0])):
                opt_result = lambda_cal_max_scipy(mean_y_[:,i], 0.1)
                aresult_01_whole.append(opt_result)
                aresult_01.append(opt_result.fun)

            aresult_001 = []
            aresult_001_whole = []
            for i in range(len(mean_y_[0])):
                opt_result = lambda_cal_max_scipy(mean_y_[:,i], 0.01)
                aresult_001_whole.append(opt_result)
                aresult_001.append(opt_result.fun)

            aresult_0001 =[]
            aresult_0001_whole = []
            for i in range(len(mean_y_[0])):
                opt_result = lambda_cal_max_scipy(mean_y_[:,i], 0.001)
                aresult_0001_whole.append(opt_result)
                aresult_0001.append(opt_result.fun)

>>>>>>> d61f6a0b0264a921b023db5e921cdf811fbc997a

            ## VNMC-REIG Lower bound
            min_result_01 =[]
            min_result_01_whole = []
            for i in range(len(mean_y_vnmc[0])):
                opt_result = lambda_cal_scipy(mean_y_vnmc[:,i], 0.1)
                min_result_01_whole.append(opt_result)
                min_result_01.append(-opt_result.fun)

<<<<<<< HEAD
=======
            min_result_001 = []
            min_result_001_whole = []
            for i in range(len(mean_y_vnmc[0])):
                opt_result = lambda_cal_scipy(mean_y_vnmc[:,i], 0.01)
                min_result_001_whole.append(opt_result)
                min_result_001.append(-opt_result.fun)

            min_result_0001 =[]
            min_result_0001_whole = []
            for i in range(len(mean_y_vnmc[0])):
                opt_result = lambda_cal_scipy(mean_y_vnmc[:,i], 0.001)
                min_result_0001_whole.append(opt_result)
                min_result_0001.append(-opt_result.fun)

         #    ## A/B test ref
         #    ## 5000,500 sample result with originaml prior
         #    true_eig = torch.tensor([1.7668, 4.0302, 4.2808, 4.4461, 4.5261, 4.5947, 4.5135, 4.4697, 4.3643,
         #     4.1199, 3.4486])
         #    perturbed_eig = torch.tensor([1.7593, 4.0319, 4.2752, 4.4523, 4.5263, 4.5801, 4.4870, 4.4549, 4.3309,
         # 4.0958, 3.4268])

            # True_eig = torch.tensor([[1.7308, 4.0252, 4.2819, 4.4811, 4.5368, 4.6070, 4.4755, 4.5393, 4.4076, 4.1519, 3.4439]])
          #   True_eig = torch.tensor([[ 8.1014e-02,  2.0885e-01,  3.9309e-01,  6.5651e-01,  1.0604e+00,
          # 1.4124e+00,  1.7497e+00,  1.9017e+00,  1.9256e+00,  1.7144e+00,
          # 1.1773e+00,  7.7583e-01,  4.0142e-01,  1.7357e-01,  6.9443e-02,
          # 2.4995e-02,  6.5971e-03,  1.0847e-02, -5.9164e-05,  1.5805e-05]])
         #    True_eig = torch.tensor([[2.3244, 2.2719, 2.1081, 1.6465, 1.0304, 1.0337, 1.6836, 2.0424, 2.2363,
         # 2.2740]])
            original_result = _safe_mean_terms_2d(terms)[1].detach()
            vnmc_result = _safe_mean_terms_2d(terms2)[1].detach()
            True_eig = (original_result + vnmc_result) / 2
            ace_100 = _safe_mean_terms_2d(terms_100_ace)[1].detach()
            vnmc_100 = _safe_mean_terms_2d(terms_100_vnmc)[1].detach()
            ace_10 = _safe_mean_terms_2d(terms_10_ace)[1].detach()
            vnmc_10 = _safe_mean_terms_2d(terms_10_vnmc)[1].detach()
            ace_30 = _safe_mean_terms_2d(terms_30_ace)[1].detach()
            vnmc_30 = _safe_mean_terms_2d(terms_30_vnmc)[1].detach()

            color_vnmc = 'green'
            color_ace = 'brown'
            fig, ax = plt.subplots(2, 2)

            ax[1,0].plot(True_eig[0].numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[1,0].plot(ace_10[0].numpy(), markersize=8, color=color_ace, label = 'ACE_10', marker = "x", linewidth=2, linestyle = 'dotted')
            ax[1,0].plot(ace_100[0].numpy(), markersize=8, color=color_ace, label = 'ACE_100', marker = "x", linewidth=2, linestyle='dashed')
            ax[1,0].plot(original_result[0].numpy(), markersize=8, color=color_ace, label = 'ACE_1000', marker = "x", linewidth=2, linestyle='dashdot')

            ax[0,0].plot(True_eig[0].numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[0,0].plot(vnmc_10[0].numpy(), markersize=8, color = color_vnmc, label = 'VNMC_10', marker = "o", linewidth=2, linestyle='dotted')
            ax[0,0].plot(vnmc_100[0].numpy(), markersize=8, color = color_vnmc, label = 'VNMC_100', marker = "o", linewidth=2, linestyle='dashed')
            ax[0,0].plot(vnmc_result[0].numpy(), markersize=8, color=color_vnmc, label = 'VNMC_1000', marker = "o", linewidth=2, linestyle='dashdot')

            ax[0,0].set_xlabel("Design", fontsize=25)
            ax[0,0].set_ylabel("EIG estimate", fontsize=25)
            ax[0,0].legend(loc = 'best', fontsize = 16)
            ax[1,0].set_xlabel("Design", fontsize=25)
            ax[1,0].set_ylabel("EIG estimate", fontsize=25)
            ax[1,0].legend(loc = 'best', fontsize = 16)

            ax[1,1].plot(True_eig[0].numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[1,1].plot(aresult_0001, markersize=8, color=color_ace, label = 'REIG_ACE_0.001', marker = "x", linewidth=2, linestyle='dashdot')
            ax[1,1].plot(aresult_001, markersize=8, color=color_ace, label = 'REIG_ACE_0.01', marker = "x", linewidth=2, linestyle='dashed')
            ax[1,1].plot(aresult_01, markersize=8, color=color_ace, label = 'REIG_ACE_0.1', marker = "x", linewidth=2, linestyle = 'dotted')
            ax[0,1].plot(True_eig[0].numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[0,1].plot(min_result_0001, markersize=8, color=color_vnmc, label = 'REIG_VNMC_0.001', marker = "o", linewidth=2, linestyle='dashdot')
            ax[0,1].plot(min_result_001, markersize=8, color = color_vnmc, label = 'REIG_VNMC_0.01', marker = "o", linewidth=2, linestyle='dashed')
            ax[0,1].plot(min_result_01, markersize=8, color = color_vnmc, label = 'REIG_VNMC_0.1', marker = "o", linewidth=2, linestyle='dotted')
            ax[0,1].set_xlabel("Design", fontsize=25)
            ax[0,1].set_ylabel("EIG estimate", fontsize=25)
            ax[0,1].legend(loc = 'best', fontsize = 16)
            ax[1,1].set_xlabel("Design", fontsize=25)
            ax[1,1].set_ylabel("EIG estimate", fontsize=25)
            ax[1,1].legend(loc = 'best', fontsize = 16)
            # ax[1,1].set_ylim([3, 6])
            # ax[0,1].set_ylim([3, 9])
            # ax[0,0].set_ylim([3, 9])
            # ax[1,0].set_ylim([3, 6])
            plt.show()
            pdist = torch.nn.PairwiseDistance(p=1)
        #     # return result_0001
>>>>>>> d61f6a0b0264a921b023db5e921cdf811fbc997a
            import pdb
            pdb.set_trace()

        #     return _safe_mean_terms_2d(-terms)
        return _safe_mean_terms_2d(terms)


    return loss_fn

def _vnmc_eig_loss(model, guide, observation_labels, target_labels):
    """VNMC loss: to evaluate directly use `vnmc_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        
        N1, N2, M1, M2 = num_particles
        expanded_design = lexpand(design, N1, N2)
        # import pdb
        # pdb.set_trace()
        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        # y_dict_unexp = {l: trace.nodes[l]["value"] for l in observation_labels}
        y_dict = {l: lexpand(trace.nodes[l]["value"], M1, M2) for l in observation_labels}

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M1, M2)
        conditional_guide = pyro.condition(guide, data=y_dict)
        guide_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels)
        
        # import pdb
        # pdb.set_trace()
        ### 
        # guide_trace = poutine.trace(guide).get_trace(
        #     y_dict_unexp, reexpanded_design, observation_labels, target_labels)
        try:
            theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        except:
            import pdb
            pdb.set_trace()
            print("here")
        theta_y_dict.update(y_dict)
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        modelp = pyro.condition(model, data=theta_y_dict)
        model_trace = poutine.trace(modelp).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        # posterior, prior, likelihood
        terms = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        terms += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        terms += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)
        # likelihood_int = sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)
        # terms += torch.squeeze(torch.squeeze(likelihood_int,0),0)
        terms = -terms.logsumexp((0,1)) + math.log(M1*M2)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            import pdb
            pdb.set_trace()
            trace.compute_log_prob()
            import pdb
            pdb.set_trace()
            likelihood = sum(trace.nodes[l]["log_prob"] for l in observation_labels)

            terms += likelihood

            terms1 = terms.detach()
            nonnan1 = (~torch.isnan(terms1)).sum(0).type_as(terms1)
            mean_y = torch.squeeze(terms1.sum(0)/nonnan1)

            result_01 =[]
            result_01_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.1)
                result_01_whole.append(opt_result)
                result_01.append(-opt_result.fun)

            result_001 = []
            result_001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.01)
                result_001_whole.append(opt_result)
                result_001.append(-opt_result.fun)

            result_0001 =[]
            result_0001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.001)
                result_0001_whole.append(opt_result)
                result_0001.append(-opt_result.fun)

            result_00001 =[]
            result_00001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.0001)
                result_00001_whole.append(opt_result)
                result_00001.append(-opt_result.fun)

            original_result = _safe_mean_terms_2d(terms)[1].detach()
            true_result = torch.tensor([[1.7640, 4.0205, 4.3078, 4.4455, 4.5153, 4.5402, 4.5267, 4.4715, 4.3578, 4.1317, 3.4544]])

            import pdb
            pdb.set_trace()

            plt.plot(original_result[0], label = 'vnmc_eig')
            plt.plot(true_result[0], 'r', label = 'true_result')
            plt.plot(result_01, 'k', label = 'robust 0.1')
            plt.plot(result_001, 'g', label = 'robust 0.01')
            plt.plot(result_0001, 'b', label = 'robust 0.001')
            plt.plot(result_00001, 'c', label = 'robust 0.0001')

            plt.legend(loc = 'upper right')
            plt.show()


        return _safe_mean_terms_2d(terms)

    return loss_fn

def _vnmc_eig_loss_old(model, guide, observation_labels, target_labels):
    """VNMC loss: to evaluate directly use `vnmc_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        
        N1, N2, M1, M2 = num_particles
        expanded_design = lexpand(design, N1, N2)
      
        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        # y_dict_unexp = {l: trace.nodes[l]["value"] for l in observation_labels}
        y_dict = {l: lexpand(trace.nodes[l]["value"], M1, M2) for l in observation_labels}
        # import pdb
        # pdb.set_trace()
        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M1, M2)
        conditional_guide = pyro.condition(guide, data=y_dict)
        guide_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels)
        # guide_trace = poutine.trace(guide).get_trace(
        #     y_dict_unexp, reexpanded_design, observation_labels, target_labels)
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict)
        # import pdb
        # pdb.set_trace()
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        modelp = pyro.condition(model, data=theta_y_dict)
        model_trace = poutine.trace(modelp).get_trace(reexpanded_design)
        # import pdb
        # pdb.set_trace()
        model_trace.compute_log_prob()
        # posterior, prior, likelihood
        intmed = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        intmed = torch.sum(intmed,-1)
        terms = - intmed
        terms += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        terms += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)
        # likelihood_int = sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)
        # terms += torch.squeeze(torch.squeeze(likelihood_int,0),0)
        terms = -terms.logsumexp((0,1)) + math.log(M1*M2)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            import pdb
            pdb.set_trace()
            trace.compute_log_prob()
            terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)
            
            ####################################################
            #### Ambiguity set near the prior distribution #####
            ####################################################

            terms1 = terms.detach()
            nonnan1 = (~torch.isnan(terms1)).sum(0).type_as(terms1)
            mean_y = torch.squeeze(terms1.sum(0)/nonnan1)

            result_01 =[]
            result_01_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.1)
                result_01_whole.append(opt_result)
                result_01.append(-opt_result.fun)

            result_001 = []
            result_001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.01)
                result_001_whole.append(opt_result)
                result_001.append(-opt_result.fun)

            result_0001 =[]
            result_0001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.001)
                result_0001_whole.append(opt_result)
                result_0001.append(-opt_result.fun)

            result_00001 =[]
            result_00001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y[:,i], 0.0001)
                result_00001_whole.append(opt_result)
                result_00001.append(-opt_result.fun)

            original_result = _safe_mean_terms_2d(terms)[1].detach()
        #     true_result = torch.tensor([ 9.4683e-02,  2.0685e-01,  3.8601e-01,  6.6473e-01,  7.2691e-01,
        #  3.3955e-01, -2.7518e+00, -1.3657e+01, -5.1344e+01, -2.9789e+02,
        # -5.7348e+02, -3.7537e+02, -3.6712e+02, -3.9280e+02, -4.3614e+02,
        # -4.9693e+02, -5.5162e+02, -5.9986e+02, -6.4529e+02, -6.8909e+02])
            # true_result = torch.tensor([[1.7640, 4.0205, 4.3078, 4.4455, 4.5153, 4.5402, 4.5267, 4.4715, 4.3578, 4.1317, 3.4544]])

            plt.plot(original_result[0], label = 'vnmc_eig')
            # plt.plot(true_result, 'r', label = 'true_result')
            plt.plot(result_01, 'k', label = 'robust 0.1')
            plt.plot(result_001, 'g', label = 'robust 0.01')
            plt.plot(result_0001, 'b', label = 'robust 0.001')
            plt.plot(result_00001, 'c', label = 'robust 0.0001')
            plt.legend(loc = 'upper right')
            plt.show()
            import pdb
            pdb.set_trace()
            ####################################################
            #### Ambiguity set near the joint distribution #####
            ####################################################
            # return result_0001
        return _safe_mean_terms_2d(terms)

    return loss_fn

def _vnmc_eig_loss_true(model, guide, observation_labels, target_labels):
    """VNMC loss: to evaluate directly use `vnmc_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N, M = num_particles
        expanded_design = lexpand(design, N)

        # Sample from p(y, theta | d)
        # import pdb
        # pdb.set_trace()
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
        y_dict_unexp = {l: trace.nodes[l]["value"] for l in observation_labels}

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M)
        # conditional_guide = pyro.condition(guide, data=y_dict)
        # guide_trace = poutine.trace(conditional_guide).get_trace(
        #     y_dict, reexpanded_design, observation_labels, target_labels)
        guide_trace = poutine.trace(guide).get_trace(
            y_dict_unexp, reexpanded_design, observation_labels, target_labels
        )
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict)
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        modelp = pyro.condition(model, data=theta_y_dict)
        model_trace = poutine.trace(modelp).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        # import pdb
        # pdb.set_trace()
        # posterior
        terms = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        
        # prior
        terms += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        # likelihood
        terms += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)
        

        terms_lb = -_safe_mean_terms(terms)[1]
        terms = -terms.logsumexp(0) + math.log(M)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            trace.compute_log_prob()
            # terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)

            # import pdb
            # pdb.set_trace()
            design_dim = terms.shape[-1]
            marg_y = -terms.detach().reshape(N,design_dim)
            like_y = trace.nodes['y']["log_prob"].detach().reshape(N,design_dim)
            intmed = like_y-marg_y
            marg_y_lb = -terms_lb.detach().reshape(N,design_dim)
            vnmc_result = _safe_mean_terms(intmed)[1]
            vnmc_result_lb = _safe_mean_terms(like_y-marg_y_lb)[1]
            
            result_001 =[]
            result_001_whole = []
            for i in range(len(intmed[0])):
                # import pdb
                # pdb.set_trace()
                # opt_result = lambda_cal_torch(intmed[:,i], 0.01)
                opt_result = lambda_cal_scipy(intmed[:,i], 0.01)
                result_001_whole.append(opt_result)
                result_001.append(opt_result.fun)
            # import pdb
            # pdb.set_trace()
            result_001 = - np.nan_to_num(np.array(result_001, dtype=float)).T
            # result_001 = -torch.tensor(result_001).reshape(1,design_dim)

            result_0001 =[]
            result_0001_whole = []
            for i in range(len(intmed[0])):
                # opt_result = lambda_cal_torch(intmed[:,i], 0.001)
                opt_result = lambda_cal_scipy(intmed[:,i], 0.001)
                result_0001_whole.append(opt_result)
                result_0001.append(opt_result.fun)
            # import pdb
            # pdb.set_trace()
            result_0001 = - np.nan_to_num(np.array(result_0001, dtype=float)).T
            # result_0001 = -torch.tensor(result_0001).reshape(1,design_dim)

            result_00001 =[]
            result_00001_whole = []
            for i in range(len(intmed[0])):
                # opt_result = lambda_cal_torch(intmed[:,i], 0.0001)
                opt_result = lambda_cal_scipy(intmed[:,i], 0.0001)
                result_00001_whole.append(opt_result)
                result_00001.append(opt_result.fun)
            result_00001 = - np.nan_to_num(np.array(result_00001, dtype=float)).T    
            # result_00001 = -torch.tensor(result_00001).reshape(1,design_dim)

            result_01 =[]
            result_01_whole = []
            for i in range(len(intmed[0])):
                # opt_result = lambda_cal_torch(intmed[:,i], 0.1)
                opt_result = lambda_cal_scipy(intmed[:,i], 0.1)
                result_01_whole.append(opt_result)
                result_01.append(opt_result.fun)
            result_01 = - np.nan_to_num(np.array(result_01, dtype=float)).T
            # result_01 = -torch.tensor(result_01).reshape(1,design_dim)

            result_0 =[]
            result_0_whole = []
            for i in range(len(intmed[0])):
                opt_result = lambda_cal_scipy(intmed[:,i], 0)
                # opt_result = lambda_cal_scipy(intmed[:,i], 00001)
                result_0_whole.append(opt_result)

                result_0.append(opt_result.fun)

            # result_0 = torch.tensor(result_0)
            result_0 = np.nan_to_num(np.array(result_0))    

            # # a/btest
            # true_result = torch.tensor([[1.7640, 4.0205, 4.3078, 4.4455, 4.5153, 4.5402, 4.5267, 4.4715, 4.3578, 4.1317, 3.4544]])
            
            # # circle
            # true_result = torch.tensor([[2.3076, 2.2486, 2.0582, 1.6836, 1.0331, 1.0331, 1.6836, 2.0582, 2.2486, 2.3076]])

            plt.plot(vnmc_result, 'k', label = 'vnmc_eig')
            # import pdb
            # pdb.set_trace()
            plt.plot(vnmc_result_lb, 'r', label = 'vnmc_eig_lb')
            # plt.plot(true_result[0], 'r', label = 'true_result')
            plt.plot(result_01, 'm', label = 'robust 0.1')
            plt.plot(result_001, 'g', label = 'robust 0.01')
            plt.plot(result_0001, 'b', label = 'robust 0.001')
            plt.plot(result_00001, 'c', label = 'robust 0.0001')
            # plt.plot(-result_0, 'm', label = 'epsilon = 0')
            plt.legend(loc = 'upper right')
            import pdb
            pdb.set_trace()
            plt.show()

        return _safe_mean_terms(terms)

    return loss_fn

def elbo(model, guide, data, observation_labels, target_labels):

    def loss_fn(design, num_particles, **kwargs):

        y_dict = {l: lexpand(y, num_particles) for l, y in data.items()}

        expanded_design = lexpand(design, num_particles)

        # Sample from q(theta)
        trace = poutine.trace(guide).get_trace(expanded_design)
        theta_y_dict = {l: trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict)
        trace.compute_log_prob()

        # Run through p(theta)
        modelp = pyro.condition(model, data=theta_y_dict)
        model_trace = poutine.trace(modelp).get_trace(expanded_design)
        model_trace.compute_log_prob()

        terms = sum(trace.nodes[l]["log_prob"] for l in target_labels)
        terms -= sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        terms -= sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)

        return _safe_mean_terms(terms)

    return loss_fn


def _safe_mean_terms(terms):
    mask = torch.isnan(terms) | (terms == float('-inf')) | (terms == float('inf'))
    if terms.dtype is torch.float32:
        nonnan = (~mask).sum(0).float()
    elif terms.dtype is torch.float64:
        nonnan = (~mask).sum(0).double()
    terms[mask] = 0.
    loss = terms.sum(0) / nonnan
    agg_loss = loss.sum()
    return agg_loss, loss


def _safe_mean_terms_2d(terms):
    mask = torch.isnan(terms) | (terms == float('-inf')) | (terms == float('inf'))
    if terms.dtype is torch.float32:
        nonnan = (~mask).sum((0,1)).float()
    elif terms.dtype is torch.float64:
        nonnan = (~mask).sum((0,1)).double()
    terms[mask] = 0.
    loss = terms.sum((0,1)) / nonnan
    agg_loss = loss.sum()
    return agg_loss, loss


def xexpx(a):
    """Computes `a*exp(a)`.

    This function makes the outputs more stable when the inputs of this function converge to :math:`-\\infty`.

    :param torch.Tensor a:
    :return: Equivalent of `a*torch.exp(a)`.
    """
    mask = (a == float('-inf'))
    y = a*torch.exp(a)
    y[mask] = 0.
    return y


class _EwmaLogFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, ewma):
        ctx.save_for_backward(ewma)
        return input.log()

    @staticmethod
    def backward(ctx, grad_output):
        ewma, = ctx.saved_tensors
        return grad_output / ewma, None


_ewma_log_fn = _EwmaLogFn.apply


class EwmaLog(object):
    """Logarithm function with exponentially weighted moving average
    for gradients.

    For input `inputs` this function return :code:`inputs.log()`. However, it
    computes the gradient as

        :math:`\\frac{\\sum_{t=0}^{T-1} \\alpha^t}{\\sum_{t=0}^{T-1} \\alpha^t x_{T-t}}`

    where :math:`x_t` are historical input values passed to this function,
    :math:`x_T` being the most recently seen value.

    This gradient may help with numerical stability when the sequence of
    inputs to the function form a convergent sequence.
    """

    def __init__(self, alpha):
        self.alpha = alpha
        self.ewma = 0.
        self.n = 0
        self.s = 0.

    def __call__(self, inputs, s, dim=0, keepdim=False):
        """Updates the moving average, and returns :code:`inputs.log()`.
        """
        self.n += 1
        if torch_isnan(self.ewma) or torch_isinf(self.ewma):
            ewma = inputs
        else:
            ewma = inputs * (1. - self.alpha) / (1 - self.alpha**self.n) \
                    + torch.exp(self.s - s) * self.ewma \
                    * (self.alpha - self.alpha**self.n) / (1 - self.alpha**self.n)
        self.ewma = ewma.detach()
        self.s = s.detach()
        return _ewma_log_fn(inputs, ewma)

def normal_pdf(x, mean, sigma):
    return 1./sigma/np.sqrt(2*np.pi)

def log_normal_pdf(x, mean, sigma):
    return - np.log(x) -np.log(sigma) - np.log(np.sqrt(2*np.pi)) - (np.log(x) - mean)**2/(2*sigma*sigma)

def log_normal_pdf_(x):
    mean = np.array([1,0.1,20])
    sigma = np.array([0.2236,0.2236,0.2236])
    intmed = 0
    import pdb
    pdb.set_trace()
    for i in range(len(mean)):
        intmed += - np.log(x[i]) -np.log(sigma[i]) - np.log(np.sqrt(2*np.pi)) - (np.log(x[i]) - mean[i])**2/(2*sigma[i]*sigma[i])
    return intmed