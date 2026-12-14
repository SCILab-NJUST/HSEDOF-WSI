function [PSFR, PSFG, PSFB] = loadOrComputePSFs(Nx, Ny, opt, forceRecomputePSF, useGPU, gpuPrecision)
% loadOrComputePSFs  Load precomputed RGB PSFs or recompute them from optics.

computePSF = forceRecomputePSF || ...
             exist("PSFR.mat", "file") ~= 2 || ...
             exist("PSFG.mat", "file") ~= 2 || ...
             exist("PSFB.mat", "file") ~= 2;

% A cached monochromatic PSF or a different input spectrum must not be reused.
psfKey = struct('size', [Ny Nx], 'opt', opt);
if ~computePSF
    for file = ["PSFR.mat", "PSFG.mat", "PSFB.mat"]
        if ~ismember('psfKey', who('-file', file))
            computePSF = true;
            break
        end
        cache = load(file, "psfKey");
        if ~isequal(cache.psfKey, psfKey)
            computePSF = true;
            break
        end
    end
end

if ~computePSF
    data = load("PSFR.mat", "PSFR");
    PSFR = data.PSFR;
    data = load("PSFG.mat", "PSFG");
    PSFG = data.PSFG;
    data = load("PSFB.mat", "PSFB");
    PSFB = data.PSFB;
    return
end

delta_x = 1 / (opt.pixelsize * Nx);
delta_y = 1 / (opt.pixelsize * Ny);
delta_z = 1 / (opt.z_step * opt.Nz);

fx = (-fix(Nx / 2):fix((Nx - 1) / 2)) * delta_x;
fy = (-fix(Ny / 2):fix((Ny - 1) / 2)) * delta_y;
fz = (-fix(opt.Nz / 2):fix((opt.Nz - 1) / 2)) * delta_z;

if isfield(opt, 'spectrum')
    fprintf('Integrating RGB PSFs over %d wavelength samples...\n', size(opt.spectrum, 1));
    [PSFR, PSFG, PSFB] = integratePSFs(fx, fy, fz, opt, useGPU, gpuPrecision);
else
    % Original single-wavelength configuration.
    if useGPU
        fx = gpuArray(cast(fx, gpuPrecision));
        fy = gpuArray(cast(fy, gpuPrecision));
        fz = gpuArray(cast(fz, gpuPrecision));
    end

    [rhox, rhoy, eta] = meshgrid(fx, fy, fz);
    rhoxy = sqrt(rhox .^ 2 + rhoy .^ 2);
    rho = sqrt(rhoxy .^ 2 + eta .^ 2);

    PSFR = CalculatePSF(opt.NA, rhoxy, eta, opt.lambdaR, rho, ...
                        opt.outer_diameter, opt.inner_diameter);
    PSFG = CalculatePSF(opt.NA, rhoxy, eta, opt.lambdaG, rho, ...
                        opt.outer_diameter, opt.inner_diameter);
    PSFB = CalculatePSF(opt.NA, rhoxy, eta, opt.lambdaB, rho, ...
                        opt.outer_diameter, opt.inner_diameter);

    PSFR = PSFR / sum(PSFR(:));
    PSFG = PSFG / sum(PSFG(:));
    PSFB = PSFB / sum(PSFB(:));

    if useGPU
        PSFR = gather(PSFR);
        PSFG = gather(PSFG);
        PSFB = gather(PSFB);
    end
end

save("PSFR.mat", "PSFR", "psfKey")
save("PSFG.mat", "PSFG", "psfKey")
save("PSFB.mat", "PSFB", "psfKey")

end
