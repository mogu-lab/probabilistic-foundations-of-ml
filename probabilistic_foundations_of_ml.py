###############################################################################
# Functions for Fitting NumPyro Models. DO NOT EDIT.
# Version 1
###############################################################################


import argparse
import dill

import jax
import jax.random as jrandom
import jax.numpy as jnp
import numpyro
import numpyro.handlers as H


def sample_generative_process(model, key, *args, num_samples=None, **kwargs):
    '''
    A function to sample from a simple numpyro model.

    Arguments:
        model: a function representing a numpyro model
        key: a random generator key
        num_samples: number of samples to draw from the model
        *args, **kwargs: captures all arguments your model takes in

    Note: 
        What are *args and **kwargs? See this tutorial:
        https://www.digitalocean.com/community/tutorials/how-to-use-args-and-kwargs-in-python-3
        
    Returns: A dictionary of samples    
    '''

    def sample_once(key):
        exec = H.trace(H.seed(model, key)).get_trace(*args, **kwargs)
        
        result = dict()
        for k, v in exec.items():
            if v['type'] == 'plate':
                continue
    
            result[k] = v['value']
    
        return result

    if num_samples is None:
        return sample_once(key)
        
    return jax.vmap(sample_once)(jrandom.split(key, num_samples))


def mle(model, optimizer, key, num_steps, *args, **kwargs):
    '''
    A function to perform MLE on a simple numpyro model.

    Arguments:
        model: a function representing a numpyro model
        optimizer: a numpyro optimizer (e.g. optimizer = numpyro.optim.Adam(step_size=0.01))
        key: a random generator key
        num_steps: the number of iterations of gradient descent 
        *args, **kwargs: captures all arguments your model takes in

    Note: 
        What are *args and **kwargs? See this tutorial:
        https://www.digitalocean.com/community/tutorials/how-to-use-args-and-kwargs-in-python-3
    
    Returns: An object containing,
        model_mle: The model with parameters fixed those that maximize the likelihood
        parameters: The values of the parameters that maximize the likelihood
        losses: the loss function for the MLE for every step of gradient descent
        log_likelihood: the log-likelihood of the model for every step of gradient descent
    '''

    guide = numpyro.infer.autoguide.AutoDelta(model)
        
    svi = numpyro.infer.SVI(
        model, guide, optimizer, loss=numpyro.infer.Trace_ELBO(),
    )

    svi_result = svi.run(key, num_steps, *args, **kwargs)
    print('Done.')
    
    params = svi_result.params    
    result = argparse.Namespace(
        model_mle=H.substitute(model, data=params), 
        parameters_mle=params,
        losses=svi_result.losses,
        log_likelihood=-svi_result.losses,        
    )

    return result


def bayesian_inference(model, key, num_warmup, num_samples, *args, **kwargs):
    '''
    A function that performs Bayesian inference on a given model

    Arguments:
        model: a function representing a numpyro model
        key: controls the randomness of the sampler
        num_warmup: number of iterations used for warming up the algorithm
        num_samples: number of samples to return
        *args, **kwargs: captures all arguments your model takes in

    Note: 
        What are *args and **kwargs? See this tutorial:
        https://www.digitalocean.com/community/tutorials/how-to-use-args-and-kwargs-in-python-3
    
    Returns:
        Posterior samples
    '''
    
    mcmc = numpyro.infer.MCMC(
        numpyro.infer.NUTS(
            model,
            max_tree_depth=10,
            target_accept_prob=0.6,
        ), 
        num_warmup=num_warmup, 
        num_samples=num_samples,
    )
    
    mcmc.run(key, *args, **kwargs)
    samples = mcmc.get_samples()

    return samples


def sample_predictive(model, key, posterior_samples, *args, **kwargs):
    '''
    A function that feeds samples from the posterior through the model again, useful for predictions

    Arguments:
        model: a function representing a numpyro model
        key: controls the randomness of the sampler
        posterior_samles: samples from the posterior
        *args, **kwargs: captures all arguments your model takes in

    Note: 
        What are *args and **kwargs? See this tutorial:
        https://www.digitalocean.com/community/tutorials/how-to-use-args-and-kwargs-in-python-3

    Returns:
        The model's joint data log-likelihood
    '''
    
    predictive = numpyro.infer.util.Predictive(
        model, 
        posterior_samples=posterior_samples,
        condition_deterministic=False,
    )
    
    return predictive(key, *args, **kwargs)
    

def joint_data_log_likelihood(model, *args, **kwargs):
    '''
    A function that computes a fitted model's joint data log-likelihood

    Arguments:
        model: a function representing a numpyro model
        *args, **kwargs: captures all arguments your model takes in

    Note: 
        What are *args and **kwargs? See this tutorial:
        https://www.digitalocean.com/community/tutorials/how-to-use-args-and-kwargs-in-python-3
    
    Returns:
        The model's joint data log-likelihood
    '''
    return numpyro.infer.util.log_density(model, args, kwargs, {})[0]    


def save_trained_numpyro_model(model, parameters, fname):
    '''
    A function to save a numpyro model to a file

    Arguments:
        model: a function representing a numpyro model
        parameters: a dictionary containing parameters of the fitted model
        fname: name of file for storing the model
    
    Returns: Nothing.
    '''
    with open(fname, 'wb') as f:
        dill.dump(dict(
            model=model,
            parameters=parameters,
        ), f)

        
def load_trained_numpyro_model(fname):
    '''
    A function to load a numpyro model from a file

    Arguments:
        fname: name of file for storing the model
    
    Returns: the model
    '''
    
    with open(fname, 'rb') as f:        
        r = dill.load(f)

    return H.substitute(r['model'], data=r['parameters'])


def mle_continuous_lvm(model, optimizer, key, num_steps, *args, **kwargs):
    '''
    A function to perform MLE on a numpyro model with continuous latent variables.
    Note: this function assumes NO DISCRETE latent variables.

    Arguments:
        model: a function representing a numpyro model
        optimizer: a numpyro optimizer (e.g. optimizer = numpyro.optim.Adam(step_size=0.01))
        key: a random generator key
        num_steps: the number of iterations of gradient descent 
        *args, **kwargs: captures all arguments your model takes in
    
    Returns: An object containing,
        model_mle: The model with parameters fixed those that maximize the likelihood
        parameters: The values of the parameters that maximize the likelihood
        losses: the loss function for the MLE for every step of gradient descent
        log_likelihood: the log-likelihood of the model for every step of gradient descent
    '''

    guide = numpyro.infer.autoguide.AutoNormal(model)
        
    svi = numpyro.infer.SVI(
        model, guide, optimizer, loss=numpyro.infer.Trace_ELBO(),
    )

    svi_result = svi.run(key, num_steps, *args, **kwargs)
    print('Done.')
    
    params = svi_result.params    
    result = argparse.Namespace(
        model_mle=H.substitute(model, data=params), 
        parameters_mle=params,
        losses=svi_result.losses,
        log_likelihood=-svi_result.losses,        
    )

    return result


def _discrete_lvm_log_joint(model, params, key, args, kwargs):
    '''
    Internal helper: computes log p(x_n, z_n = k) for every observation n, and every value k 
    in the support of the discrete latent variable. Returns an array of shape (K, N).
    '''

    model = H.substitute(H.seed(model, key), data=params)
    trace = H.trace(model).get_trace(*args, **kwargs)
    latent = [k for k, v in trace.items() if v['type'] == 'sample' and not v['is_observed']]
    
    if len(latent) != 1 or not trace[latent[0]]['fn'].support.is_discrete:
        raise ValueError(
            'Your model must have exactly one latent variable, and it must be discrete. '
            f'The variables in your model without observations are: {latent}. '
            'Did you forget to pass in the observed data?'
        )

    name = latent[0]
    z = trace[name]
    if z['value'].ndim != 1:
        raise ValueError(
            f'"{name}" must have one value per observation. Did you sample it inside of a plate?'
        )

    def log_joint(k):
        # Set the latent variable of every observation to k
        model_k = H.substitute(model, data={name: jnp.full_like(z['value'], k)})
        
        total = 0.0
        for site_name, site in H.trace(model_k).get_trace(*args, **kwargs).items():
            if site['type'] != 'sample':
                continue

            expected, actual = site['fn'].shape(), jnp.shape(site['value'])
            if expected != actual:
                raise ValueError(
                    f'The distribution of "{site_name}" has shape {expected}, but its value has '
                    f'shape {actual}. Check the shape of your data, and make sure you are not '
                    'using .to_event(1) with a D.MultivariateNormal.'
                )

            log_prob = site['fn'].log_prob(site['value'])
            if log_prob.shape != z['value'].shape:
                raise ValueError(
                    f'"{site_name}" must have one log-probability per observation, '
                    f'but its log-probability has shape {log_prob.shape}.'
                )
                
            total = total + log_prob
            
        return total

    support = z['fn'].enumerate_support(expand=False).reshape(-1)
    return jax.vmap(log_joint)(support)


class _DiscreteLVMLoss(numpyro.infer.elbo.ELBO):
    '''
    Internal helper: the negative log-likelihood, with the discrete latent variable summed out 
    using the law of total probability.
    '''

    def loss(self, key, params, model, guide, *args, **kwargs):
        log_joint = _discrete_lvm_log_joint(model, params, key, args, kwargs)
        return -jnp.sum(jax.nn.logsumexp(log_joint, axis=0))

    def loss_with_mutable_state(self, key, params, model, guide, *args, **kwargs):
        loss = self.loss(key, params, model, guide, *args, **kwargs)
        return dict(loss=loss, mutable_state=None)


def mle_discrete_lvm(model, optimizer, key, num_steps, *args, **kwargs):
    '''
    A function to perform MLE on a numpyro model with ONE DISCRETE latent variable per observation.
    Note: this function assumes NO CONTINUOUS latent variables.

    Arguments:
        model: a function representing a numpyro model
        optimizer: a numpyro optimizer (e.g. optimizer = numpyro.optim.Adam(step_size=0.01))
        key: a random generator key
        num_steps: the number of iterations of gradient descent 
        *args, **kwargs: captures all arguments your model takes in
    
    Returns: An object containing,
        model_mle: The model with parameters fixed those that maximize the likelihood
        parameters_mle: The values of the parameters that maximize the likelihood
        losses: the loss function for the MLE for every step of gradient descent
        log_likelihood: the log-likelihood of the model for every step of gradient descent
    '''

    # There's nothing to approximate, so the guide is empty
    def guide(*args, **kwargs):
        pass
        
    svi = numpyro.infer.SVI(model, guide, optimizer, loss=_DiscreteLVMLoss())

    svi_result = svi.run(key, num_steps, *args, **kwargs)
    print('Done.')
    
    params = svi_result.params    
    result = argparse.Namespace(
        model_mle=H.substitute(model, data=params), 
        parameters_mle=params,
        losses=svi_result.losses,
        log_likelihood=-svi_result.losses,        
    )

    return result


def infer_p_z_given_x(model, *args, **kwargs):
    '''
    A function that computes the distribution of the discrete latent variable given the observed data,
    p(z_n | x_n), for each observation (e.g. the probability that it belongs to each cluster).

    Arguments:
        model: a fitted numpyro model (e.g. result.model_mle, returned by mle_discrete_lvm)
        *args, **kwargs: captures all arguments your model takes in
    
    Returns: An array of shape (N, K), in which element (n, k) is p(z_n = k | x_n). 
        Each row sums to 1.
    '''

    log_joint = _discrete_lvm_log_joint(model, {}, jrandom.PRNGKey(0), args, kwargs)
    return jax.nn.softmax(log_joint, axis=0).T
