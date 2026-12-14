function spectrum = readSISpectra(ledPowerRGB)
% readSISpectra  Read the LED and Bayer QE tables used in the SI figures.
% The plotted LEDs are normalised separately. Supply relative band powers
% in RGB order to place them on a common radiometric scale.
validateattributes(ledPowerRGB, {'numeric'}, {'real','finite','positive','numel',3});
dataDir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'Data');
led = readtable(fullfile(dataDir,'RGB_reference_points.csv'), 'TextType','string');
qe = readtable(fullfile(dataDir,'Emerald67M_QE_digitised.csv'));

nm = (400:700).';
E = zeros(numel(nm),3);
channels = ["Red","Green","Blue"];
for c = 1:3
    rows = led.Channel == channels(c);
    % Use the same coordinates as redraw_LED_spectra.m.
    x = led.DisplayWavelength_nm(rows);
    y = led.DisplayIntensity_norm(rows);
    assert(all(isfinite(x)) && all(isfinite(y)) && all(diff(x)>0), ...
        'Invalid wavelength or intensity in the LED table.');
    E(:,c) = max(interp1(x, y, nm, 'linear', 0), 0);
end
area = trapz(nm,E);
assert(all(area>0), 'Each LED band must have positive integrated intensity.');
E = E .* (reshape(ledPowerRGB,1,3) ./ area);

% Reorder by name to match the Bayer rows of W. Preserve relative QE.
Q = qe{:,{'B_QE_pct','G1_QE_pct','G2_QE_pct','R_QE_pct'}};
Q = interp1(qe.wavelength_nm, Q, nm, 'linear');
assert(all(isfinite(Q(:)) & Q(:)>=0 & Q(:)<=100), ...
    'The integration band requires all four Bayer QE curves in percent.');
spectrum = [nm, E, Q];
end
