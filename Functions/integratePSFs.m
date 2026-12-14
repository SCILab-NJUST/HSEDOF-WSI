function [PSFR, PSFG, PSFB] = integratePSFs(fx, fy, fz, opt, useGPU, gpuPrecision)
% integratePSFs  Add the signed spectral responses before the inverse FFT.
[lambda, weights] = spectralWeights(opt.spectrum);
Nx = numel(fx);
Ny = numel(fy);

% The annular AOTF depends only on lateral radius and axial frequency.
% Integrate on that grid so no full Ny x Nx x Nz volume is needed.
radius = hypot(fy(:), fx);
dr = min(fx(2)-fx(1), fy(2)-fy(1)) / 4;
% Keep exact radii near the origin, where the response changes rapidly.
r = (0:ceil(max(radius(:))/dr)).' * dr;
r = unique([r; radius(radius < 64*dr)]);
idx = interp1(r, (1:numel(r)).', radius, 'linear', numel(r));
[eta, rhoxy] = meshgrid(fz, r);
rho = hypot(rhoxy, eta);
H = zeros(numel(r), numel(fz), 3);
for k = 1:numel(lambda)
    AOTF = CalculatePSF(opt.NA, rhoxy, eta, lambda(k) / opt.n_m, rho, ...
                        opt.outer_diameter, opt.inner_diameter, true);
    H = H + real(AOTF) .* reshape(weights(k,:), 1, 1, 3);
end

% Split the original 3D inverse FFT into axial and lateral transforms.
% Retain CalculatePSF's non-negative axial summation and 203-pixel support.
Hz = real(ifft(ifftshift(H, 2), [], 2));
if useGPU
    idx = gpuArray(cast(idx, gpuPrecision));
    Hz = gpuArray(cast(Hz, gpuPrecision));
end
lo = floor(idx);
fraction = idx - lo;
hi = min(lo + 1, numel(r));
PSF = cell(1,3);
for c = 1:3
    P = zeros(Ny, Nx, 'like', Hz);
    for iz = 1:numel(fz)
        h = Hz(:,iz,c);
        plane = h(lo) + fraction .* (h(hi) - h(lo));
        P = P + max(real(ifft2(ifftshift(plane))), 0);
    end
    P = fftshift(P);
    if useGPU
        P = gather(P);
    end
    % Match the original crop and psf2otf/otf2psf padding convention.
    sy = min(101, floor(Ny/2)-1);
    sx = min(101, floor(Nx/2)-1);
    rows = floor(Ny/2) + (-sy:sy);
    cols = floor(Nx/2) + (-sx:sx);
    kernel = double(P(rows,cols));
    assert(all(isfinite(kernel(:))) && sum(kernel(:)) > 0, ...
        'Invalid channel PSF. Check the spectral calibration.');
    PSF{c} = zeros(Ny,Nx);
    PSF{c}(rows+1,cols+1) = kernel / sum(kernel(:));
end
[PSFR, PSFG, PSFB] = deal(PSF{:});
end
