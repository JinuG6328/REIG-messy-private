import torch
import math
import warnings
import logging

import pyro
from pyro import poutine
from pyro.contrib.autoguide import mean_field_entropy
from pyro.contrib.oed.search import Search
from pyro.infer import EmpiricalMarginal, Importance, SVI
from pyro.util import torch_isnan, torch_isinf
from pyro.contrib.util import lexpand

import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
# import matplotlib.pyplot as plt
__all__ = [
    "laplace_eig",
    "vi_eig",
    "nmc_eig",
    "donsker_varadhan_eig",
    "posterior_eig",
    "marginal_eig",
    "lfire_eig",
    "vnmc_eig"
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
            except NotImplementedError:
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


def nmc_eig(model, design, observation_labels, target_labels=None,
            N=100, M=10, M_prime=None, independent_priors=False, **kwargs):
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
    return terms.sum(0) / nonnan


def pce_eig(model, design, observation_labels, target_labels=None, N=100, M=10, **kwargs):
    if isinstance(observation_labels, str):  # list of strings instead of strings
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    # Take N samples of the model
    expanded_design = lexpand(design, N)  # N copies of the model
    trace = poutine.trace(model).get_trace(expanded_design)
    trace.compute_log_prob()
    conditional_lp = sum(trace.nodes[l]["log_prob"] for l in observation_labels)

    y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
    # Resample M values of theta and compute conditional probabilities
    conditional_model = pyro.condition(model, data=y_dict)
    # Using (M, 1) instead of (M, N) - acceptable to re-use thetas between ys because
    # theta comes before y in graphical model
    reexpanded_design = lexpand(design, M, 1)  # sample M theta
    retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
    retrace.compute_log_prob()
    marginal_log_probs = torch.cat([lexpand(conditional_lp, 1),
                                    sum(retrace.nodes[l]["log_prob"] for l in observation_labels)])
    marginal_lp = marginal_log_probs.logsumexp(0) - math.log(M+1)

    return _safe_mean_terms(conditional_lp - marginal_lp)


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
    baseline = 0.
    for step in range(num_steps):
        if params is not None:
            pyro.infer.util.zero_grads(params)
        with poutine.trace(param_only=True) as param_capture:
            agg_loss, loss = loss_fn(design, num_samples, evaluation=return_history, control_variate=baseline)
        params = set(site["value"].unconstrained()
                     for site in param_capture.trace.nodes.values())
        baseline = loss.detach()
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
        # print(pyro.param("xi").detach().squeeze())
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

        expanded_design = lexpand(design, num_particles)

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
            loss = mean_field_entropy(
                guide, [y_dict, expanded_design, observation_labels, target_labels],
                whitelist=target_labels).sum(0) / num_particles
            agg_loss = loss.sum()
        else:
            terms = -sum(cond_trace.nodes[l]["log_prob"] for l in target_labels)
            agg_loss, loss = _safe_mean_terms(terms)

        return agg_loss, loss

    return loss_fn


def _marginal_loss(model, guide, observation_labels, target_labels):
    """Marginal loss: to evaluate directly use `marginal_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):

        expanded_design = lexpand(design, num_particles)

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

        return _safe_mean_terms(terms)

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

def _ace_eig_loss_orig(model, guide, M, observation_labels, target_labels):

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N = num_particles
        expanded_design = lexpand(design, N)

        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict_exp = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
        y_dict = {l: trace.nodes[l]["value"] for l in observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}

        trace.compute_log_prob()
        marginal_terms_cross = sum(trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_cross += sum(trace.nodes[l]["log_prob"] for l in observation_labels)

        reguide_trace = poutine.trace(pyro.condition(guide, data=theta_dict)).get_trace(
            y_dict, expanded_design, observation_labels, target_labels
        )
        reguide_trace.compute_log_prob()
        marginal_terms_cross -= sum(reguide_trace.nodes[l]["log_prob"] for l in target_labels)

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M)
        guide_trace = poutine.trace(guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels
        )
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict_exp)
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        model_trace = poutine.trace(pyro.condition(model, data=theta_y_dict)).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        marginal_terms_proposal = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)

        marginal_terms = torch.cat([lexpand(marginal_terms_cross, 1), marginal_terms_proposal])
        terms = -marginal_terms.logsumexp(0) + math.log(M + 1)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)

        return _safe_mean_terms(terms)

    return loss_fn

def _ace_eig_loss(model, guide, observation_labels, target_labels):

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N1, N2, M1, M2 = num_particles
        expanded_design = lexpand(design, N1, N2)

        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict_exp = {l: lexpand(trace.nodes[l]["value"], M1, M2) for l in observation_labels}
        y_dict = {l: trace.nodes[l]["value"] for l in observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}

        trace.compute_log_prob()
        # import pdb
        # pdb.set_trace()
        marginal_terms_cross = sum(trace.nodes[l]["log_prob"] for l in observation_labels)
        marginal_terms_cross += sum(trace.nodes[l]["log_prob"] for l in target_labels)

        reguide_trace = poutine.trace(pyro.condition(guide, data=theta_dict)).get_trace(
            y_dict, expanded_design, observation_labels, target_labels
        )
        reguide_trace.compute_log_prob()
        marginal_terms_cross -= sum(reguide_trace.nodes[l]["log_prob"] for l in target_labels)

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M1, M2)
        guide_trace = poutine.trace(guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels
        )
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict_exp)
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        model_trace = poutine.trace(pyro.condition(model, data=theta_y_dict)).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        marginal_terms_proposal = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)

        marginal_terms = torch.cat([lexpand(marginal_terms_cross, 1,1), marginal_terms_proposal], dim = 1)
        terms = -marginal_terms.logsumexp((0,1)) + math.log(M1*M2 + 1)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            # terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)
            # terms1 = -marginal_terms_proposal.logsumexp((0,1)) + math.log(M1*M2)            
            # terms1 += sum(trace.nodes[l]["log_prob"] for l in observation_labels)
            
            likelihood = sum(trace.nodes[l]["log_prob"] for l in observation_labels).cpu()

            ## 30 samples in posterior
            terms_30_ace = -marginal_terms[0,:31].cpu().detach().logsumexp(0) + math.log(31)
            terms_30_vnmc = -marginal_terms[0,1:31].cpu().detach().logsumexp(0) + math.log(30)
            terms_30_ace += likelihood
            terms_30_vnmc += likelihood

            ## 100 samples in posterior
            terms_100_ace = -marginal_terms[0,:101].cpu().detach().logsumexp(0) + math.log(101)
            terms_100_vnmc = -marginal_terms[0,1:101].cpu().detach().logsumexp(0) + math.log(100)
            terms_100_ace += likelihood
            terms_100_vnmc += likelihood

            ace_30 = torch.mean(terms_30_ace, (0,1))
            vnmc_30 = torch.mean(terms_30_vnmc, (0,1))
            ace_100 = torch.mean(terms_100_ace, (0,1))
            vnmc_100 = torch.mean(terms_100_vnmc, (0,1))

            ## Change the optimization from 30 samples
            nonnan_30 = (~torch.isnan(terms_30_ace)).sum(0).type_as(terms_30_ace)
            mean_y = torch.squeeze(terms_30_ace.sum(0)/nonnan_30)
            nonnan_30_ = (~torch.isnan(terms_30_vnmc)).sum(0).type_as(terms_30_vnmc)
            mean_y_ = torch.squeeze(terms_30_vnmc.sum(0)/nonnan_30_)

            ## ACE calculation
            terms1 = terms.cpu().detach() + likelihood
            nonnan1 = (~torch.isnan(terms1)).sum(0).type_as(terms1)
            ace_result = torch.mean(terms1, (0,1))

            ## VNMC calculation
            terms2 = -marginal_terms_proposal.cpu().detach().logsumexp((0,1)) + math.log(M1*M2) +likelihood
            terms3 = terms2.detach()
            vnmc_result = torch.mean(terms3, (0,1))
            # nonnan2 = (~torch.isnan(terms3)).sum(0).type_as(terms3)
            # mean_y_ = torch.squeeze(terms3.sum(0)/nonnan2)
            # import pdb
            # pdb.set_trace()
            ## ACE-REIG Upper bound
            result_01 =[]
            result_01_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_max_scipy(mean_y[:,i], 0.1)
                result_01_whole.append(opt_result)
                result_01.append(opt_result.fun)

            result_001 = []
            result_001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_max_scipy(mean_y[:,i], 0.01)
                result_001_whole.append(opt_result)
                result_001.append(opt_result.fun)

            result_0001 =[]
            result_0001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_max_scipy(mean_y[:,i], 0.001)
                result_0001_whole.append(opt_result)
                result_0001.append(opt_result.fun)

            result_00001 =[]
            result_00001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_max_scipy(mean_y[:,i], 0.0001)
                result_00001_whole.append(opt_result)
                result_00001.append(opt_result.fun)

            ## VNMC-REIG Lower bound
            min_result_01 =[]
            min_result_01_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y_[:,i], 0.1)
                min_result_01_whole.append(opt_result)
                min_result_01.append(-opt_result.fun)

            min_result_001 = []
            min_result_001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y_[:,i], 0.01)
                min_result_001_whole.append(opt_result)
                min_result_001.append(-opt_result.fun)

            min_result_0001 =[]
            min_result_0001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y_[:,i], 0.001)
                min_result_0001_whole.append(opt_result)
                min_result_0001.append(-opt_result.fun)

            min_result_00001 =[]
            min_result_00001_whole = []
            for i in range(len(mean_y[0])):
                opt_result = lambda_cal_scipy(mean_y_[:,i], 0.0001)
                min_result_00001_whole.append(opt_result)
                min_result_00001.append(-opt_result.fun)

            # import pdb
            # pdb.set_trace()
            eig_list_10000 = np.load('eig_list_pk_10000.npy')
            eig_list_30000 = np.load('eig_list_pk_30000.npy')
            eig_list_50000 = np.load('eig_list_pk_50000.npy')

            reig_list_01 = np.load('reig_list_01_pk.npy')
            reig_list_001 = np.load('reig_list_001_pk.npy')
            reig_list_0001 = np.load('reig_list_0001_pk.npy')

            color_vnmc = 'green'
            color_ace = 'firebrick'
            color_minebed = 'dodgerblue'
            fig, ax = plt.subplots(3, 2)
            True_eig = torch.tensor([0.9360, 0.9091, 0.8787, 0.9027, 0.9349, 0.9614, 0.9851, 0.9891, 1.0544, 1.0585, 1.1140, 1.1236, 1.1474, 1.1079, 1.1736, 1.1937, 1.1920, 1.1580, 1.1558, 1.1471, 1.1056, 1.0578, 1.0472])
            
            # ace_30 = torch.tensor([0.9252, 0.9749, 0.8753, 0.8990, 0.8347, 0.9039, 0.8771, 0.9211, 1.0153, 1.1454, 1.0887, 1.1330, 1.1174, 1.1938, 1.1160, 1.1664, 1.1894, 1.1612, 1.1904, 1.2092, 1.0430, 1.1285, 1.1081])
            # ace_100 = torch.tensor([0.9392, 0.9852, 0.8826, 0.9057, 0.8425, 0.9154, 0.9013, 0.9390, 1.0267, 1.1564, 1.1013, 1.1521, 1.1392, 1.2071, 1.1467, 1.1919, 1.1995, 1.1720, 1.2055, 1.2282, 1.0615, 1.1454, 1.1194])
            # ace_result = torch.tensor([0.9442, 0.9891, 0.8868, 0.9117, 0.8466, 0.9199, 0.9175, 0.9508, 1.0359, 1.1615, 1.1092, 1.1570, 1.1426, 1.2117, 1.1611, 1.2011, 1.2039, 1.1723, 1.2059,1.2380, 1.0693, 1.1536, 1.1254 ])
            # vnmc_30 = torch.tensor([0.9649, 1.0003, 0.8944, 0.9197, 0.8568, 0.9469, 0.9611, 0.9960, 1.0720, 1.1932, 1.1299, 1.1773, 1.1710, 1.2527, 1.1938, 1.2173, 1.2300, 1.1954, 1.2297, 1.2645, 1.0942, 1.1839, 1.1681])
            # vnmc_100 = torch.tensor([0.9512, 0.9928, 0.8883, 0.9120, 0.8491, 0.9287, 0.9279, 0.9606, 1.0432, 1.1706, 1.1136, 1.1656, 1.1556, 1.2243, 1.1705, 1.2075, 1.2116, 1.1823, 1.2175, 1.2493, 1.0777, 1.1624, 1.1376 ])
            # vnmc_result = torch.tensor([0.9454, 0.9898, 0.8873, 0.9123, 0.8473, 0.9213, 0.9203, 0.9530, 1.0375, 1.1629, 1.1105, 1.1583, 1.1442, 1.2134, 1.1635, 1.2026, 1.2052, 1.1734, 1.2071, 1.2411, 1.0709, 1.1553, 1.1272])
            # result_0001 = torch.tensor([0.9507093525445014, 1.0012435766602503, 0.9023705638889954, 0.9281542288012181, 0.8581690041733769, 0.9295297957924293, 0.8997143985043259, 0.9446153721911599, 1.047391864357881, 1.1789866747232747, 1.1203756630245207, 1.1649104595987483, 1.147711713374226, 1.2235024984364355, 1.1423463538886112, 1.1970769253681883, 1.2207451766265454, 1.1860159704151632, 1.218601580467566, 1.2449920535041823, 1.064734310437003, 1.1574901869210494, 1.133106089628726])
            # result_001 = torch.tensor([1.0083040680578974, 1.060099881384958, 0.9632720642922097, 0.9943320628288248, 0.9118852930749584, 0.9873775237700464, 0.9502134514708094, 0.9978039242552001, 1.1206440100240362, 1.2551754449067154, 1.192933541802848, 1.2381953675790434, 1.2171276070287322, 1.290362161372831, 1.201755603088265, 1.266596913189176, 1.291524118523936, 1.2414727970560024, 1.282714598804498, 1.3269559637808488, 1.1131824742970577, 1.224332567740337, 1.1891408169307636])
            # result_01 = torch.tensor([1.2125115880540056, 1.2628268042989506, 1.176417919425059, 1.2308788237078798, 1.1081034906955307, 1.192693274175809, 1.1251699030737665, 1.1891221073381395, 1.3851115818712736, 1.529239333830216, 1.4591634680421324, 1.5079816182947883, 1.471621726919027, 1.5248878880645713, 1.4125427256417433, 1.5147847482624477, 1.541118303201074, 1.431597318705624, 1.5118671481480161, 1.6273834931847104, 1.279589164254919, 1.4750853905016648, 1.384514788534394])
            # min_result_0001 = torch.tensor([0.9398182029620294, 0.974120892092698, 0.8679991737557137, 0.8914109018100336, 0.8340308013451553, 0.9220364532916729, 0.9386544009129196, 0.9720611950693052, 1.0395090644927307, 1.1600687480604581, 1.0990657186965924, 1.1465296866922792, 1.1415875756548908, 1.2235250049896498, 1.1679763409350157, 1.1873337821675936, 1.1996602547661903, 1.1711295834255433, 1.2025478680575208, 1.2300094684348941, 1.0727091639654736, 1.1552664112203095, 1.1430826805687901])
            # min_result_001 = torch.tensor([0.8880840565264285, 0.9195139042937184, 0.8134364845936152, 0.8332081323541438, 0.7879282752357956, 0.8706514050913855, 0.8918572633469244, 0.9223831817737527, 0.9733941129067627, 1.0920019441380648, 1.0362241571398099, 1.084184839077972, 1.081815025058055, 1.1630689482014083, 1.1147322986152803, 1.1257117330635475, 1.1369305255531152, 1.1202846063293437, 1.1468199277520832, 1.1598088739298353, 1.0277086131513113, 1.096946500195319, 1.0908298686823654])
            # min_result_01 = torch.tensor([0.7448833103809218, 0.7634496009109382, 0.6627224046729848, 0.6750675788968679, 0.6672436414278531, 0.7290021591191626, 0.7589067526022334, 0.7808493788629505, 0.7988446810587378, 0.9058405064738093, 0.8675655528806605, 0.9189316282597817, 0.9224605632570103, 0.9947790028425654, 0.9671977989677919, 0.9568567819333, 0.9644242682815996, 0.9747931679414665, 0.9959662061926094, 0.9731312858246697, 0.8974067981388538, 0.9383990376129187, 0.9408066325152529])

            ace_30 = torch.tensor([0.8671, 0.8299, 0.8625, 0.9459, 0.8562, 0.8508, 1.0904, 1.0162, 1.0238, 1.1283, 1.1117, 1.1994, 1.3276, 1.1217, 1.1060, 1.1918, 1.1760, 1.2474, 1.0455, 1.2049, 1.1464, 1.0710, 1.0294])
            ace_100 = torch.tensor([0.8913, 0.8544, 0.8934, 0.9618, 0.8731, 0.8616, 1.1070, 1.0464, 1.0420, 1.1585, 1.1248, 1.2138, 1.3576, 1.1403, 1.1300, 1.2146, 1.1919, 1.2691, 1.0661, 1.2161,1.1724, 1.0951, 1.0558])
            ace_result = torch.tensor([0.9051, 0.8621, 0.9019, 0.9657, 0.8791, 0.8629, 1.1087, 1.0586, 1.0393, 1.1721, 1.1513, 1.2295, 1.3611, 1.1411, 1.1386, 1.2244, 1.2078, 1.2810, 1.0802, 1.2250, 1.1834, 1.1125, 1.0748])
            vnmc_30 = torch.tensor([0.9307, 0.9059, 0.9230, 1.0038, 0.9076, 0.8883, 1.1550, 1.0891, 1.0901, 1.2429, 1.2472, 1.2882, 1.4167, 1.1725, 1.1657, 1.2409, 1.2284, 1.3009, 1.1093, 1.2708, 1.2224, 1.1590, 1.1343])
            vnmc_100 = torch.tensor([0.9106, 0.8772, 0.9116, 0.9791, 0.8883, 0.8728, 1.1267, 1.0689, 1.0616, 1.1934, 1.1638, 1.2396, 1.3851, 1.1557, 1.1478, 1.2294, 1.2075, 1.2852, 1.0849, 1.2350,1.1944, 1.1198, 1.0846])
            vnmc_result = torch.tensor([0.9071, 0.8644, 0.9037, 0.9674, 0.8806, 0.8641, 1.1106, 1.0608, 1.0412, 1.1756, 1.1553, 1.2321, 1.3637, 1.1426, 1.1404, 1.2259, 1.2093, 1.2826, 1.0821, 1.2269, 1.1856, 1.1149, 1.0776])
            result_0001 = torch.tensor([0.8887390769857828, 0.8525243272395153, 0.888359444299379, 0.9722398975678215, 0.8825717764869316, 0.8765725913928577, 1.1212329200256903, 1.0480230704589673, 1.0538315290190035, 1.1551206726978887, 1.1366029917590144, 1.2370375233102004, 1.3659673555836287, 1.1561971814637193, 1.1308705093731177, 1.2307729972712211, 1.205173978529864, 1.2829695481828742, 1.0707792168451555, 1.2406284243021695, 1.174245864980005, 1.0980273335960273, 1.0577457873329936])
            result_001 = torch.tensor([0.9370492055169999, 0.9036724512018797, 0.9465908782480095, 1.0316128511602072, 0.942589462212664, 0.9346564172795633, 1.1911511886759518, 1.1200394725543372, 1.1220008572458071, 1.2155579258695273, 1.19220438508719, 1.3221130464064137, 1.4536275877668698, 1.2379595537374062, 1.1863454763244992, 1.3192830846264334, 1.272293662791022, 1.3642618587722906, 1.1273339598790395, 1.3248227919502265, 1.2365054542469984, 1.1603156310238427, 1.1219519061162635])
            reuslt_01 = torch.tensor([1.1035211870125206, 1.0850478612420829, 1.1509020574784858, 1.2393007325998666, 1.1572009195515252, 1.1392126240942448, 1.440899026006298, 1.3749156214206741, 1.3669153196363077, 1.4268670517149022, 1.3830896671281832, 1.62214611817685, 1.7729159598958226, 1.560593978365807, 1.3760320043248777, 1.635976179791086, 1.5219318991950295, 1.658391416268981, 1.3233929712710535, 1.6511524645798739, 1.4518833844290286, 1.391906555248692, 1.352633038117708])           
            min_result_0001 = torch.tensor([0.9087198002672862, 0.8835575085762867, 0.8969392292533985, 0.975886154045173, 0.8806289943401968, 0.8628760796008023, 1.1219175165582667, 1.055671439903218, 1.060532133978826, 1.2140487575671413, 1.2214721597535942, 1.249779589521568, 1.3763871892572905, 1.1399479354550266, 1.140522066518197, 1.2026134847689223, 1.2000918975230055, 1.2660745956028694, 1.0840368346276905, 1.2361978585689295, 1.1938015345159352, 1.1306130437232005, 1.1020010921007573])
            min_result_001 = torch.tensor([0.862986652739635, 0.8377275194752982, 0.8429732071796275, 0.9183266047401623, 0.8256407132157292, 0.8100850069635456, 1.0546476550165118, 0.9870708054154309, 0.9998990024096898, 1.1548559359076367, 1.1678309184378652, 1.1708067089803973, 1.294697450567287, 1.0757730274572028, 1.087846089048286, 1.1241936076223051, 1.1427047432661457, 1.1953312214924896, 1.031426593842789, 1.167847330633592, 1.1343847864661951, 1.0730647566039653, 1.0361986344278087])
            min_result_01 = torch.tensor([0.733776685943927, 0.713482549685304, 0.6925408556535807, 0.760301663415485, 0.6804751269747261, 0.661218634828834, 0.8731041151428759, 0.8041396552139465, 0.8370317745658946, 0.9950904508046757, 1.0154760924030337, 0.9568310931167687, 1.078191444748414, 0.9107934507169704, 0.9368287938795785, 0.9138830322704177, 0.9898608057405686, 1.0107617575462653, 0.8816774861219832, 0.9977125606432342, 0.9684678511494828, 0.9195975773857992, 0.8536555068958822])

            import pdb
            pdb.set_trace()
            ax[1,0].plot(True_eig.numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[1,0].plot(ace_30.numpy(), markersize=8, color=color_ace, label = 'ACE_30', marker = "x", linewidth=2, linestyle = 'dotted')
            ax[1,0].plot(ace_100.numpy(), markersize=8, color=color_ace, label = 'ACE_100', marker = "x", linewidth=2, linestyle='dashed')
            ax[1,0].plot(ace_result.numpy(), markersize=8, color=color_ace, label = 'ACE_1000', marker = "x", linewidth=2, linestyle='dashdot')

            ax[0,0].plot(True_eig.numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[0,0].plot(vnmc_30.numpy(), markersize=8, color = color_vnmc, label = 'VNMC_30', marker = "o", linewidth=2, linestyle='dotted')
            ax[0,0].plot(vnmc_100.numpy(), markersize=8, color = color_vnmc, label = 'VNMC_100', marker = "o", linewidth=2, linestyle='dashed')
            ax[0,0].plot(vnmc_result.numpy(), markersize=8, color=color_vnmc, label = 'VNMC_1000', marker = "o", linewidth=2, linestyle='dashdot')

            ax[0,0].set_xlabel("Design", fontsize=12)
            ax[0,0].set_ylabel("EIG estimate", fontsize=25)
            ax[0,0].legend(loc = 'best', fontsize = 12)
            ax[1,0].set_xlabel("Design", fontsize=12)
            ax[1,0].set_ylabel("EIG estimate", fontsize=25)
            ax[1,0].legend(loc = 'best', fontsize = 12)

            ax[1,1].plot(True_eig.numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[1,1].plot(result_0001, markersize=8, color=color_ace, label = 'REIG_ACE_0.001_max', marker = "x", linewidth=2, linestyle='dashdot')
            ax[1,1].plot(result_001, markersize=8, color=color_ace, label = 'REIG_ACE_0.01_max', marker = "x", linewidth=2, linestyle='dashed')
            ax[1,1].plot(result_01, markersize=8, color=color_ace, label = 'REIG_ACE_0.1_max', marker = "x", linewidth=2, linestyle = 'dotted')

            ax[0,1].plot(True_eig.numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[0,1].plot(min_result_0001, markersize=8, color=color_vnmc, label = 'REIG_VNMC_0.001_min', marker = "o", linewidth=2, linestyle='dashdot')
            ax[0,1].plot(min_result_001, markersize=8, color = color_vnmc, label = 'REIG_VNMC_0.01_min', marker = "o", linewidth=2, linestyle='dashed')
            ax[0,1].plot(min_result_01, markersize=8, color = color_vnmc, label = 'REIG_VNMC_0.1_min', marker = "o", linewidth=2, linestyle='dotted')

            ax[0,1].set_xlabel("Design", fontsize=12)
            ax[0,1].set_ylabel("EIG estimate", fontsize=25)
            ax[0,1].legend(loc = 'best', fontsize = 12)
            ax[1,1].set_xlabel("Design", fontsize=12)
            ax[1,1].set_ylabel("EIG estimate", fontsize=25)
            ax[1,1].legend(loc = 'best', fontsize = 12)

            ax[2,0].plot(True_eig.numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[2,0].plot(eig_list_10000, markersize=8, color=color_minebed, label = 'MINEBED_10000', marker = "x", linewidth=2, linestyle='dashdot')
            ax[2,0].plot(eig_list_30000, markersize=8, color=color_minebed, label = 'MINEBED_30000', marker = "x", linewidth=2, linestyle='dashed')
            ax[2,0].plot(eig_list_50000, markersize=8, color=color_minebed, label = 'MINEBED_50000', marker = "x", linewidth=2, linestyle = 'dotted')

            ax[2,1].plot(True_eig.numpy(), markersize=8, color='k', label = 'True EIG', marker = "o", linewidth=4)
            ax[2,1].plot(reig_list_0001, markersize=8, color=color_minebed, label = 'REIG_MINEBED_0.001_max', marker = "o", linewidth=2, linestyle='dashdot')
            ax[2,1].plot(reig_list_001, markersize=8, color = color_minebed, label = 'REIG_MINEBED_0.01_max', marker = "o", linewidth=2, linestyle='dashed')
            ax[2,1].plot(reig_list_01, markersize=8, color = color_minebed, label = 'REIG_MINEBED_0.1_max', marker = "o", linewidth=2, linestyle='dotted')

            ax[2,1].set_xlabel("Design", fontsize=12)
            ax[2,1].set_ylabel("EIG estimate", fontsize=25)
            ax[2,1].legend(loc = 'best', fontsize = 12)
            ax[2,0].set_xlabel("Design", fontsize=12)
            ax[2,0].set_ylabel("EIG estimate", fontsize=25)
            ax[2,0].legend(loc = 'best', fontsize = 12)
            plt.savefig('pk_final.png')
            plt.show()

        #     # return result_0001
            import pdb
            pdb.set_trace()
        return _safe_mean_terms_2d(terms)

    return loss_fn


def _ace_eig_loss_working(model, guide, observation_labels, target_labels):

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N, M = num_particles
        expanded_design = lexpand(design, N)

        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict_exp = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
        y_dict = {l: trace.nodes[l]["value"] for l in observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}

        trace.compute_log_prob()
        marginal_terms_cross = sum(trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_cross += sum(trace.nodes[l]["log_prob"] for l in observation_labels)

        reguide_trace = poutine.trace(pyro.condition(guide, data=theta_dict)).get_trace(
            y_dict, expanded_design, observation_labels, target_labels
        )
        reguide_trace.compute_log_prob()
        marginal_terms_cross -= sum(reguide_trace.nodes[l]["log_prob"] for l in target_labels)

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M)
        guide_trace = poutine.trace(guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels
        )
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict_exp)
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        model_trace = poutine.trace(pyro.condition(model, data=theta_y_dict)).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        marginal_terms_proposal = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        marginal_terms_proposal += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)

        marginal_terms = torch.cat([lexpand(marginal_terms_cross, 1), marginal_terms_proposal])
        terms = -marginal_terms.logsumexp(0) + math.log(M + 1)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)
            terms1 = -marginal_terms_proposal.logsumexp(0) + math.log(M)            
            terms1 += sum(trace.nodes[l]["log_prob"] for l in observation_labels)
            import pdb
            pdb.set_trace()
        return _safe_mean_terms(terms)

    return loss_fn

def _vnmc_eig_loss(model, guide, observation_labels, target_labels):
    """VNMC loss: to evaluate directly use `vnmc_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        # import pdb
        # pdb.set_trace()
        N, M = num_particles
        expanded_design = lexpand(design, N)

        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        y_dict_unexp = {l: trace.nodes[l]["value"] for l in observation_labels}
        y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M)
        # conditional_guide = pyro.condition(guide, data=y_dict)
        guide_trace = poutine.trace(guide).get_trace(
            y_dict_unexp, reexpanded_design, observation_labels, target_labels)
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict)
        guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint
        modelp = pyro.condition(model, data=theta_y_dict)
        model_trace = poutine.trace(modelp).get_trace(reexpanded_design)
        model_trace.compute_log_prob()

        terms = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)
        terms += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)
        terms += sum(model_trace.nodes[l]["log_prob"] for l in observation_labels)
        terms = -terms.logsumexp(0) + math.log(M)

        # At eval time, add p(y | theta, d) terms
        if evaluation:
            trace.compute_log_prob()
            terms += sum(trace.nodes[l]["log_prob"] for l in observation_labels)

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
