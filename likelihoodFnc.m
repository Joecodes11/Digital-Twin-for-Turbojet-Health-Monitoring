function lik = likelihoodFnc(measurements, surrogateOutput, SigmaInv)
% Gaussian log-likelihood of the measured features, given the surrogate output.
% Same idea as likelihoodFnc.m from Practice 07, but for 10 features at once:
% instead of one noise std it uses the inverse covariance of the sensor
% errors (SigmaInv), because the per-run offset and gain errors make the
% features correlated. The constant term is left out because it cancels in
% the acceptance ratio.
d = measurements(:) - surrogateOutput(:);
lik = -0.5 * d' * SigmaInv * d;
end
