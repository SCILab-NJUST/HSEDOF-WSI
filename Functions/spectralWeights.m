function [lambda, weights] = spectralWeights(spectrum)
% spectralWeights  Trapezoidal weights D_c(lambda) dLambda in RGB order.
% The first column is vacuum wavelength in nm. Supply either three signed
% D_c columns or LED powers (R,G,B) and Bayer QE in percent (B,G1,G2,R).
nm = spectrum(:,1);
assert(~isempty(nm) && all(isfinite(spectrum(:))) && all(nm > 0) && ...
    all(diff(nm) > 0), 'Use finite data and increasing positive wavelengths.');

% Trapezoidal quadrature also supports irregular wavelength sampling.
dl = 1;
if numel(nm) > 1
    step = diff(nm);
    dl = ([0; step] + [step; 0]) / 2;
end

if size(spectrum,2) == 4
    D = spectrum(:,2:4);
else
    assert(size(spectrum,2) == 8 && all(spectrum(:,2:end) >= 0, 'all'), ...
        'Expected wavelength, three LED spectra and four Bayer QE curves.');
    E = spectrum(:,2:4);
    R = nm .* (spectrum(:,5:8) / 100); % Common 1/(hc) factor cancels.
    power = dl.' * E;
    assert(all(power > 0), 'Each LED band must have positive power.');
    W = (R.' * (dl .* E)) ./ power;  % Note 7, columns ordered R,G,B here.
    assert(rank(W) == 3, 'The Bayer mixing matrix must have rank three.');
    D = sum(E,2) .* (R * pinv(W).'); % Note 2, Eq. (93). Keep signed weights.
end

lambda = nm / 1000;                 % nm to um for CalculatePSF
weights = dl .* D;
end
