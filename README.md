# Code for 'Variational Bayesian Optimal Experimental Design'

### Installation
We use three repo. you can follow the instructions how to install each repo.

You need to run in the VNMC environment.

### AB test
The following reproduces the REIG estimation for the A/B test.

    > python3 examples/contrib/oed/reig_estimation_benchmarking.py --case-tags=ab_test --seed=<seed> --name=<your filename without extension>

### Preference
The following reproduces the REIG estimation for the preference test.

    > python3 examples/contrib/oed/reig_estimation_benchmarking.py --case-tags=preference --seed=<seed> --name=<your filename without extension>


You need to run in the ACE environment.

### Pharacokinetic model
The following reproduces the REIG estimation for the preference test.

    > python3 examples/contrib/oed/reig_estimation_benchmarking.py --case-tags=preference --seed=<seed> --name=<your filename without extension>


If you want to check the MINE , you can run the experiments at the MINEBED environment. When you install MINE you can use

    > pip install -e .

