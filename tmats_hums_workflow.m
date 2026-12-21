%% T-MATS turbojet digital twin for HUMS: workflow for Ch1-Ch4
% Run it SECTION BY SECTION (Ctrl+Enter on each %% block), not with F5.
%
%   0  setup (always run first)
%   1  Ch1: sensor response to each fault          (5 simulations)
%   2  Ch1: dataset of 61 runs (about 3 min)        -> dataset_clean.mat
%   3  Ch1: sensor errors and features              -> ch1_features.mat
%   4  Ch2: detection and classification            -> ch2_results.mat
%   5  Ch3: efficiency-only runs (about 7 min)      -> dataset_eff.mat
%   6  Ch3: ANN surrogate                           -> ch3_surrogate.mat
%   7  Ch4: MCMC for one engine (about 4 min)       -> ch4_mcmc.mat
%   8  Ch4: repeat for 30 engines (about 16 min)    -> ch4_repeat.mat
%   9  report figures                               -> figs/*.png
% Section 8 needs the workspace of section 7. The other sections only need
% section 0 and the saved .mat files.
%
% Needs: T-MATS (Install_TMATS), Engine_Work.slx (a saved copy of the dynamic
% template) in the folder below, likelihoodFnc.m in the same folder,
% Statistics and Machine Learning Toolbox, Deep Learning Toolbox.
%
% Assumptions to justify in the report:
%   - sensor errors: white noise + one offset and one gain error per run,
%     sizes in section 3 are assumed (not from a datasheet)
%   - one operating point (sea level, 10000 -> 9000 rpm) and one healthy engine
%   - faults are applied from t = 0, so features use only t >= 2 s

%% 0. Setup
exampleDir = 'C:\Users\joyle\PoliMi(Acads)\Sem_3\DT_for_HUMS\REPORT\T-MATS-master\Trunk\TMATS_Examples\Example_GasTurbine_Dyn';
cd(exampleDir)
GasTurbine_Dyn_setup_everything          % creates MWS (the engine parameters)
mdl = 'Engine_Work';                     % our copy of the model; the original template is not changed
load_system(mdl)
MWS0 = MWS;                              % healthy parameters, used to reset MWS after every faulty run

%% 1. Ch1: sensor response to a 2 % loss of each fault parameter
% f = [HPC efficiency, HPT efficiency, HPC flow capacity, HPT flow capacity] loss
sensNames5 = {'Wf','Pt3','Tt3','Pt5','Tt5'};
D = zeros(4,5);
MWS = MWS0;
sim(mdl);
m = Wf.Time >= 2 & Wf.Time <= 5;         % steady window
y0 = [mean(Wf.Data(m)) mean(s3.Pt.Data(m)) mean(s3.Tt.Data(m)) mean(s5.Pt.Data(m)) mean(s5.Tt.Data(m))];
for j = 1:4
    f = zeros(1,4);  f(j) = 0.02;
    MWS = MWS0;
    MWS.HPC.s_eff = MWS0.HPC.s_eff * (1 - f(1));
    MWS.HPT.s_eff = MWS0.HPT.s_eff * (1 - f(2));
    MWS.HPC.s_Wc  = MWS0.HPC.s_Wc  * (1 - f(3));
    MWS.HPT.s_Wc  = MWS0.HPT.s_Wc  * (1 - f(4));
    sim(mdl);
    y = [mean(Wf.Data(m)) mean(s3.Pt.Data(m)) mean(s3.Tt.Data(m)) mean(s5.Pt.Data(m)) mean(s5.Tt.Data(m))];
    D(j,:) = 100*(y - y0)./y0;           % % change from healthy
end
MWS = MWS0;
faultNames = {'HPC eff','HPT eff','HPC flow','HPT flow'};
disp(array2table(D, 'VariableNames', sensNames5, 'RowNames', faultNames))

% similarity of the fault patterns (1 = same pattern, so hard to tell apart)
Sim = zeros(4,4);
for i = 1:4
    for j = 1:4
        Sim(i,j) = dot(D(i,:), D(j,:)) / (norm(D(i,:)) * norm(D(j,:)));
    end
end
disp(array2table(Sim, 'VariableNames', faultNames, 'RowNames', faultNames))

%% 2. Ch1: generate the dataset (about 3 min) -> dataset_clean.mat
% Row 1 = healthy. Then 15 severities (0.5-5 %) for each of the 4 faults.
sensNames = {'Wf','Fnet','Pt3','Tt3','Pt5','Tt5','Nmech'};
sev = linspace(0.005, 0.05, 15)';
Theta = zeros(61,4);  label = zeros(61,1);
for j = 1:4
    rows = 1 + (j-1)*15 + (1:15);
    Theta(rows,j) = sev;  label(rows) = j;
end

N = size(Theta,1);  ok = false(N,1);  itMax = zeros(N,1);
tic
for n = 1:N
    f = Theta(n,:);
    MWS = MWS0;
    MWS.HPC.s_eff = MWS0.HPC.s_eff * (1 - f(1));
    MWS.HPT.s_eff = MWS0.HPT.s_eff * (1 - f(2));
    MWS.HPC.s_Wc  = MWS0.HPC.s_Wc  * (1 - f(3));
    MWS.HPT.s_Wc  = MWS0.HPT.s_Wc  * (1 - f(4));
    try
        sim(mdl);
        y = [Wf.Data(:) Fnet.Data(:) s3.Pt.Data(:) s3.Tt.Data(:) s5.Pt.Data(:) s5.Tt.Data(:) Nmech.Data(:)];
        if n == 1, t = Wf.Time; Y = zeros(numel(t), 7, N); end
        Y(:,:,n) = y;  ok(n) = true;  itMax(n) = max(Iterations.Data(:));
    catch ME
        fprintf('run %d failed: %s\n', n, ME.message);
    end
end
MWS = MWS0;
toc
fprintf('%d of %d runs succeeded; runs that hit the solver limit (200 iterations): %d\n', sum(ok), N, sum(itMax >= 200));
save dataset_clean t Y Theta label ok itMax sensNames

%% 3. Ch1: add sensor errors and extract features -> ch1_features.mat
% Sensors used: Wf, Pt3, Tt3, Pt5, Tt5.
%   Fnet is left out: thrust is not measured on an aircraft in flight.
%   Nmech is left out: the speed controller holds it constant.
% Features: mean over the steady window (2-5 s) and over the deceleration
% (6-9.5 s) -> 5 sensors x 2 windows = 10 features, as fraction of the healthy value.
load dataset_clean
rng(2)
u = [1 3 4 5 6];                                          % columns of Y used: Wf Pt3 Tt3 Pt5 Tt5
relNoise = [0.005 0.003 0.003 0.003 0.003];               % white noise std (fraction of healthy mean), assumed
relBias  = [0.005 0.003 0.003 0.003 0.003];               % offset std, one value per run, assumed
relGain  = [0.005 0.003 0.003 0.003 0.003];               % gain error std, one value per run, assumed
base  = Y(:,u,1);                                         % clean healthy run
sigma = relNoise .* mean(base);                           % noise std in sensor units
sigB  = relBias  .* mean(base);                           % offset std in sensor units
iSS = t>=2 & t<=5;  iRamp = t>=6 & t<=9.5;

% feature = mean of each sensor in the two windows
feat = @(y) [mean(y(iSS,:)), mean(y(iRamp,:))];
% sensor errors: gain (same % in both windows) + offset (same value in both windows) + white noise
addnoise = @(y) y.*(1 + randn(1,5).*relGain) + randn(1,5).*sigB + randn(size(y)).*sigma;
f0 = feat(base);                                          % healthy, noise-free features
featNames = {'Wf_ss','Pt3_ss','Tt3_ss','Pt5_ss','Tt5_ss','Wf_ramp','Pt3_ramp','Tt3_ramp','Pt5_ramp','Tt5_ramp'};

X = [];  cls = [];  Th = [];  rid = [];
for r = 1:1000                                            % healthy: 1000 noisy copies of the healthy run
    X(end+1,:) = (feat(addnoise(base)) - f0)./f0;
    cls(end+1,1) = 0;  Th(end+1,:) = Theta(1,:);  rid(end+1,1) = 1;
end
for n = find(label >= 1)'                                 % faults: 20 noisy copies of each run
    for r = 1:20
        X(end+1,:) = (feat(addnoise(Y(:,u,n))) - f0)./f0;
        cls(end+1,1) = label(n);  Th(end+1,:) = Theta(n,:);  rid(end+1,1) = n;
    end
end
save ch1_features X cls Th rid featNames u relNoise relBias relGain sigma sigB f0

figure; scatter(100*X(:,3), 100*X(:,1), 10, cls, 'filled'); colorbar;
xlabel('Tt3 steady change [%]'); ylabel('Wf steady change [%]'); title('Classes 0 (healthy) to 4');

%% 4. Ch2: anomaly detection (Mahalanobis distance), then fault classification (ANN) -> ch2_results.mat
load ch1_features
rng(3)
ci = 0.99
ih   = find(cls == 0);
trnH = ih(1:500);  tstH = ih(501:end);                    % healthy: used for the baseline / unseen
sevv = max(Th, [], 2);                                    % fault severity of each row (0 = healthy)
sevList = unique(sevv(cls > 0));                          % the 15 severities 0.5 ... 5 %
tstSev  = sevList(2:3:end);                               % hold out every third severity for testing
tstF = cls > 0 & ismember(sevv, tstSev);
trnF = cls > 0 & ~tstF;

% Step 1 - detection: Mahalanobis distance from the healthy baseline
mH    = mean(X(trnH,:));
SHinv = inv(cov(X(trnH,:)));
MD = zeros(size(X,1),1);
for i = 1:size(X,1)
    d = X(i,:) - mH;
    MD(i) = sqrt(d * SHinv * d');
end
s = sort(MD(trnH));
thrMD = s(ceil(ci*numel(s)));                           % threshold: 99th percentile of the healthy baseline
fprintf('MD threshold %.2f\n', thrMD);

fprintf('False alarm rate on unseen healthy data: %.1f%%\n', 100*mean(MD(tstH) > thrMD));
edges = [0 0.01 0.02 0.03 0.0501];
for c = 1:4
    for b = 1:4
        rows = cls == c & sevv > edges(b) & sevv <= edges(b+1);
        fprintf('fault %d, severity %.0f-%.0f%%: detected %3.0f%%\n', c, 100*edges(b), 100*edges(b+1), 100*mean(MD(rows) > thrMD));
    end
end

% Step 2 - classification: ANN trained on fault data only (step 1 decides "healthy or not")
trI = find(trnF);  teI = find(tstF);
T = zeros(4, numel(trI));                                 % targets: 1 in the row of the true class
for i = 1:numel(trI)
    T(cls(trI(i)), i) = 1;
end
net = patternnet(10);                                     % 10 features -> 10 hidden neurons -> 4 classes
net.trainParam.showWindow = false;
net.divideParam.trainRatio = 0.85;  net.divideParam.valRatio = 0.15;  net.divideParam.testRatio = 0;
netC = train(net, X(trI,:)', T);
[~, predF] = max(netC(X(teI,:)'));                        % class = output with the highest value
predF = predF';
fprintf('Classifier accuracy on held-out severities: %.1f%%\n', 100*mean(predF == cls(teI)));

% Whole chain on unseen data: no alarm -> 0 (healthy); alarm -> class from the ANN
tst = [tstH; teI];
[~, c] = max(netC(X(tst,:)'));
pred = zeros(numel(tst),1);
for i = 1:numel(tst)
    if MD(tst(i)) > thrMD
        pred(i) = c(i);
    end
end
fprintf('Whole chain accuracy (detection + classification): %.1f%%\n', 100*mean(pred == cls(tst)));
figure; confusionchart(cls(tst), pred);
save ch2_results netC mH SHinv thrMD MD tstH tst pred

%% 5. Ch3: simulate efficiency-only faults for the surrogate (about 7 min) -> dataset_eff.mat
% The surrogate only needs the two unknowns of Ch4: HPC and HPT efficiency loss [%].
% Training points: 11 x 11 grid, 0-5 % each. Test points: 30 random pairs.
[g1, g2] = meshgrid(0:0.5:5);
rng(4)
ThEff  = [g1(:) g2(:); 5*rand(30,2)];
isTest = [false(121,1); true(30,1)];
nE = size(ThEff,1);  okE = false(nE,1);  itE = zeros(nE,1);
tic
for n = 1:nE
    MWS = MWS0;
    MWS.HPC.s_eff = MWS0.HPC.s_eff * (1 - ThEff(n,1)/100);
    MWS.HPT.s_eff = MWS0.HPT.s_eff * (1 - ThEff(n,2)/100);
    try
        sim(mdl);
        y = [Wf.Data(:) s3.Pt.Data(:) s3.Tt.Data(:) s5.Pt.Data(:) s5.Tt.Data(:)];   % Wf Pt3 Tt3 Pt5 Tt5
        if n == 1, tE = Wf.Time; YE = zeros(numel(tE), 5, nE); end
        YE(:,:,n) = y;  okE(n) = true;  itE(n) = max(Iterations.Data(:));
    catch ME
        fprintf('run %d failed: %s\n', n, ME.message);
    end
end
MWS = MWS0;
toc
fprintf('%d of %d runs succeeded; runs that hit the solver limit: %d\n', sum(okE), nE, sum(itE >= 200));
save dataset_eff tE YE ThEff isTest okE

%% 6. Ch3: ANN surrogate (2 efficiency losses -> 10 features) -> ch3_surrogate.mat
load dataset_eff
nE = size(YE,3);
load ch1_features f0 featNames X cls
iSS = tE>=2 & tE<=5;  iRamp = tE>=6 & tE<=9.5;
feat = @(y) [mean(y(iSS,:)), mean(y(iRamp,:))];
FE = zeros(nE,10);
for n = 1:nE
    FE(n,:) = 100*(feat(YE(:,:,n)) - f0)./f0;             % noise-free features [% change from healthy]
end
trn = find(~isTest & okE);  tst = find(isTest & okE);

% try 5, 10 and 15 hidden neurons, 3 random starts each; keep the lowest validation error
rng(5)
best = Inf;
for h = [5 10 15]
    for rep = 1:3
        net = fitnet(h);                                  % 2 inputs -> h hidden neurons -> 10 outputs
        net.trainParam.showWindow = false;
        net.divideParam.trainRatio = 0.8;  net.divideParam.valRatio = 0.2;  net.divideParam.testRatio = 0;
        [net, tr] = train(net, ThEff(trn,:)', FE(trn,:)');
        fprintf('%2d neurons, start %d: validation MSE %.2e\n', h, rep, tr.best_vperf);
        if tr.best_vperf < best
            best = tr.best_vperf;  netS = net;  hBest = h;
        end
    end
end
fprintf('Chosen: %d hidden neurons\n', hBest);

% test on the 30 random points, compared with the scatter caused by sensor errors
err  = netS(ThEff(tst,:)')' - FE(tst,:);
rmse = sqrt(mean(err.^2));
sdMeas = std(100*X(cls==0,:));
disp(table(featNames', rmse', sdMeas', 'VariableNames', {'feature','surrogate_RMSE_pct','sensor_std_pct'}))
tic;  for i = 1:100, netS([2.5; 2.5]); end
fprintf('One surrogate call: %.1f ms (one Simulink run: about 2.7 s)\n', 1000*toc/100);
save ch3_surrogate netS hBest featNames FE ThEff tst rmse sdMeas

%% 7. Ch4: model updating by MCMC-MH for one engine -> ch4_mcmc.mat
% Unknowns x = [HPC efficiency loss, HPT efficiency loss] in %.
% "Measurements": a real Simulink run at xTrue + sensor errors (not the surrogate).
load ch1_features
load ch3_surrogate
rng(6)
xTrue = [3.0 1.5];                               % hidden from the MCMC
MWS = MWS0;
MWS.HPC.s_eff = MWS0.HPC.s_eff * (1 - xTrue(1)/100);
MWS.HPT.s_eff = MWS0.HPT.s_eff * (1 - xTrue(2)/100);
sim(mdl);
MWS = MWS0;
ytrue = [Wf.Data(:) s3.Pt.Data(:) s3.Tt.Data(:) s5.Pt.Data(:) s5.Tt.Data(:)];
tt = Wf.Time;  iSS = tt>=2 & tt<=5;  iRamp = tt>=6 & tt<=9.5;
feat = @(y) [mean(y(iSS,:)), mean(y(iRamp,:))];
addnoise = @(y) y.*(1 + randn(1,5).*relGain) + randn(1,5).*sigB + randn(size(y)).*sigma;   % same as section 3
measurements = 100*(feat(addnoise(ytrue)) - f0)./f0;      % 10 measured features [%]

% likelihood: Gaussian with the covariance of the healthy features (= sensor errors)
SigmaInv = inv(cov(100*X(cls==0,:)));
prior = @(x) double(all(x >= 0 & x <= 5));       % uniform prior: each loss between 0 and 5 %

% (a) choose the proposal step by trial: too small / good / too big
proposalSTDs = [0.02 0.2 1];  nTry = 3000;  trial = zeros(nTry,2,3);
for s = 1:3
    x = [2.5 2.5];
    prior_x = log(prior(x));
    likelihood_x = likelihoodFnc(measurements, netS(x'), SigmaInv);
    accepted = 0;
    for i = 1:nTry
        xNew = x + proposalSTDs(s)*randn(1,2);
        prior_xNew = log(prior(xNew));
        likelihood_xNew = likelihoodFnc(measurements, netS(xNew'), SigmaInv);
        logAlpha = likelihood_xNew - likelihood_x + prior_xNew - prior_x;
        if log(rand) < logAlpha
            x = xNew;  prior_x = prior_xNew;  likelihood_x = likelihood_xNew;  accepted = accepted + 1;
        end
        trial(i,:,s) = x;
    end
    fprintf('Proposal std %.2f: acceptance %.0f%%\n', proposalSTDs(s), 100*accepted/nTry);
end
proposalSTD = 0.2;                               % chosen: acceptance about 20-40 %, trace moves well

% (b) main run: 4 chains from different starting points
starts = [0.5 0.5; 4.5 4.5; 0.5 4.5; 4.5 0.5];
numberOfSamples = 10000;  nBurn = 2000;  thin = 10;
chain = zeros(numberOfSamples,2,4);  acceptance = zeros(1,4);
tic
for c = 1:4
    x = starts(c,:);
    prior_x = log(prior(x));
    likelihood_x = likelihoodFnc(measurements, netS(x'), SigmaInv);
    accepted = 0;
    for i = 1:numberOfSamples
        xNew = x + proposalSTD*randn(1,2);       % symmetric random-walk proposal
        prior_xNew = log(prior(xNew));
        likelihood_xNew = likelihoodFnc(measurements, netS(xNew'), SigmaInv);
        logAlpha = likelihood_xNew - likelihood_x + prior_xNew - prior_x;
        if log(rand) < logAlpha
            x = xNew;  prior_x = prior_xNew;  likelihood_x = likelihood_xNew;  accepted = accepted + 1;
        end
        chain(i,:,c) = x;
    end
    acceptance(c) = accepted/numberOfSamples;
end
toc
fprintf('Acceptance per chain: %s %%\n', mat2str(round(100*acceptance)));

% remove the burn-in, keep every 10th sample (thinning), put the 4 chains together
samples = [];
for c = 1:4
    samples = [samples; chain(nBurn+1:thin:end,:,c)];
end
q = quantile(samples, [0.025 0.5 0.975]);
fprintf('HPC eff loss: true %.2f | median %.2f | 95%% interval [%.2f, %.2f]\n', xTrue(1), q(2,1), q(1,1), q(3,1));
fprintf('HPT eff loss: true %.2f | median %.2f | 95%% interval [%.2f, %.2f]\n', xTrue(2), q(2,2), q(1,2), q(3,2));
qs = quantile(sum(samples,2), [0.025 0.5 0.975]);
fprintf('HPC + HPT:    true %.2f | median %.2f | 95%% interval [%.2f, %.2f]\n', sum(xTrue), qs(2), qs(1), qs(3));
r = corrcoef(samples);
fprintf('Correlation between the two losses: %.2f\n', r(1,2));

figure; tiledlayout(1,2);
nexttile; plot(chain(:,1,1)); hold on; plot(chain(:,1,2)); plot(chain(:,1,3)); plot(chain(:,1,4));
xline(nBurn,'k--'); yline(xTrue(1),'k:'); title('HPC eff loss, 4 chains'); xlabel('sample');
nexttile; scatter(samples(:,1), samples(:,2), 6, 'filled'); hold on;
plot(xTrue(1), xTrue(2), 'kp', 'MarkerFaceColor','y', 'MarkerSize',12);
xlabel('HPC eff loss [%]'); ylabel('HPT eff loss [%]'); title('Posterior samples');
save ch4_mcmc chain trial proposalSTDs proposalSTD xTrue measurements acceptance samples nBurn thin

%% 8. Ch4: repeat for 30 engines with random true losses (about 16 min) -> ch4_repeat.mat
% Needs the section 7 workspace. If the 95 % intervals are right, about
% 95 % of them (28-29 of 30) should contain the true value.
rng(7)
nRep = 30;  nIt = 6000;  nB = 1000;
xT = 0.5 + 4*rand(nRep,2);                       % random true losses [%]
lo = zeros(nRep,2);  med = zeros(nRep,2);  hi = zeros(nRep,2);
tic
for k = 1:nRep
    MWS = MWS0;
    MWS.HPC.s_eff = MWS0.HPC.s_eff * (1 - xT(k,1)/100);
    MWS.HPT.s_eff = MWS0.HPT.s_eff * (1 - xT(k,2)/100);
    sim(mdl);
    yk = [Wf.Data(:) s3.Pt.Data(:) s3.Tt.Data(:) s5.Pt.Data(:) s5.Tt.Data(:)];
    measurements = 100*(feat(addnoise(yk)) - f0)./f0;

    x = [2.5 2.5];
    prior_x = log(prior(x));
    likelihood_x = likelihoodFnc(measurements, netS(x'), SigmaInv);
    ch = zeros(nIt,2);
    for i = 1:nIt
        xNew = x + proposalSTD*randn(1,2);
        prior_xNew = log(prior(xNew));
        likelihood_xNew = likelihoodFnc(measurements, netS(xNew'), SigmaInv);
        logAlpha = likelihood_xNew - likelihood_x + prior_xNew - prior_x;
        if log(rand) < logAlpha
            x = xNew;  prior_x = prior_xNew;  likelihood_x = likelihood_xNew;
        end
        ch(i,:) = x;
    end
    qk = quantile(ch(nB+1:thin:end,:), [0.025 0.5 0.975]);
    lo(k,:) = qk(1,:);  med(k,:) = qk(2,:);  hi(k,:) = qk(3,:);
end
MWS = MWS0;
toc
inside = xT >= lo & xT <= hi;
fprintf('True value inside the 95%% interval: HPC %d of %d, HPT %d of %d\n', sum(inside(:,1)), nRep, sum(inside(:,2)), nRep);
save ch4_repeat xT lo med hi inside

%% 9. Report figures (300 dpi, light theme) -> figs/*.png
% Only needs the saved .mat files.
if ~exist('figs','dir'), mkdir figs, end
D1 = load('dataset_clean');  D2 = load('ch1_features');  D3 = load('ch2_results');
D4 = load('ch3_surrogate');  D5 = load('ch4_mcmc');      D6 = load('ch4_repeat');
t = D1.t;  Y = D1.Y;  sensNames = D1.sensNames;
faultNames = {'HPC efficiency','HPT efficiency','HPC flow capacity','HPT flow capacity'};
iSS = t>=2 & t<=5;
idx = [9 24 39 54];                              % runs with 2.75 % severity of fault 1, 2, 3, 4

% Fig 1 (Ch1): time histories of the 5 used sensors and the shaft speed
figure('Position',[100 100 1100 600]); theme(gcf,'light'); tiledlayout(2,3);
for s = [1 3 4 5 6 7]
    nexttile; plot(t, Y(:,s,1), 'k', 'LineWidth',1.5); hold on;
    for j = 1:4, plot(t, Y(:,s,idx(j))); end
    title(sensNames{s}); xlabel('t [s]'); grid on;
end
legend([{'healthy'} faultNames], 'Location','best');
exportgraphics(gcf, 'figs/fig_ch1_timehistories.png', 'Resolution', 300)

% Fig 2 (Ch1): steady-state change of each used sensor for each fault
u = D2.u;  S = zeros(4,5);
for j = 1:4
    S(j,:) = 100*(mean(Y(iSS,u,idx(j))) - mean(Y(iSS,u,1)))./mean(Y(iSS,u,1));
end
figure; theme(gcf,'light'); bar(S'); set(gca,'XTickLabel',sensNames(u)); ylabel('steady-state change [%]');
legend(faultNames,'Location','best'); title('Sensor response to a 2.75 % fault'); grid on;
exportgraphics(gcf, 'figs/fig_ch1_sensitivity.png', 'Resolution', 300)

% Fig 3 (Ch1): features with sensor errors (Tt3 and Pt3 against Wf, steady window)
X = D2.X;  cls = D2.cls;
figure('Position',[100 100 1000 420]); theme(gcf,'light'); tiledlayout(1,2);
nexttile; hold on;
for c = 0:4, scatter(100*X(cls==c,3), 100*X(cls==c,1), 8, 'filled'); end
xlabel('Tt3 steady change [%]'); ylabel('Wf steady change [%]'); grid on;
legend([{'healthy'} faultNames], 'Location','best');
nexttile; hold on;
for c = 0:4, scatter(100*X(cls==c,2), 100*X(cls==c,1), 8, 'filled'); end
xlabel('Pt3 steady change [%]'); ylabel('Wf steady change [%]'); grid on;
exportgraphics(gcf, 'figs/fig_ch1_featurespace.png', 'Resolution', 300)

% Fig 4 (Ch2): detection rate versus severity
MD = D3.MD;  thrMD = D3.thrMD;  rid = D2.rid;
figure; theme(gcf,'light'); hold on;
for j = 1:4
    runs = find(D1.label == j)';
    sv = zeros(size(runs));  dr = zeros(size(runs));
    for k = 1:numel(runs)
        sv(k) = 100*D1.Theta(runs(k), j);
        dr(k) = 100*mean(MD(rid == runs(k)) > thrMD);
    end
    plot(sv, dr, '-o');
end
far = 100*mean(MD(D3.tstH) > thrMD);
yline(far, 'k--', sprintf('false alarms on unseen healthy data: %.1f %%', far));
xlabel('fault severity [%]'); ylabel('detection rate [%]'); ylim([0 105]); grid on;
legend(faultNames, 'Location','east'); title('Anomaly detection (Mahalanobis distance)');
exportgraphics(gcf, 'figs/fig_ch2_detection.png', 'Resolution', 300)

% Fig 5 (Ch2): ROC curve for small faults (severity up to 1 %)
small = cls > 0 & max(D2.Th,[],2) <= 0.01;
thr = linspace(0, max(MD), 400);  POD = zeros(size(thr));  FAR = zeros(size(thr));
for k = 1:numel(thr)
    POD(k) = mean(MD(small) > thr(k));
    FAR(k) = mean(MD(D3.tstH) > thr(k));
end
figure; theme(gcf,'light'); plot(100*FAR, 100*POD); hold on;
plot(100*mean(MD(D3.tstH) > thrMD), 100*mean(MD(small) > thrMD), 'ko', 'MarkerFaceColor','y');
xlabel('false alarm rate [%]'); ylabel('probability of detection [%]'); grid on;
legend('ROC, faults up to 1 %','chosen threshold','Location','southeast'); title('ROC curve, small faults');
exportgraphics(gcf, 'figs/fig_ch2_roc.png', 'Resolution', 300)

% Fig 6 (Ch2): confusion chart of the whole chain on unseen data
figure; theme(gcf,'light'); confusionchart(cls(D3.tst), D3.pred);
title('Detection + classification, unseen data (0 = healthy)');
exportgraphics(gcf, 'figs/fig_ch2_confusion.png', 'Resolution', 300)

% Fig 7 (Ch3): surrogate error compared with sensor error, per feature
figure('Position',[100 100 900 450]); theme(gcf,'light'); bar([D4.sdMeas; D4.rmse]');
set(gca,'YScale','log','XTick',1:10,'XTickLabel',D4.featNames,'TickLabelInterpreter','none');
ylim([0.5*min(D4.rmse) 2*max(D4.sdMeas)]);
ylabel('[%]'); legend('sensor error (std)','surrogate RMSE (test points)','Location','best'); grid on;
title('Surrogate error compared with sensor error');
exportgraphics(gcf, 'figs/fig_ch3_surrogate_error.png', 'Resolution', 300)

% Fig 8 (Ch3): surrogate against Simulink on the 30 test points
Fs = D4.netS(D4.ThEff(D4.tst,:)')';
figure('Position',[100 100 900 420]); theme(gcf,'light'); tiledlayout(1,2);
for j = [1 3]
    nexttile; plot(D4.FE(D4.tst,j), Fs(:,j), 'o'); hold on; plot(xlim, xlim, 'k');
    xlabel('Simulink [%]'); ylabel('surrogate [%]'); title(D4.featNames{j}, 'Interpreter','none'); grid on;
end
exportgraphics(gcf, 'figs/fig_ch3_fit.png', 'Resolution', 300)

% Fig 9 (Ch4): choice of the proposal step
figure('Position',[100 100 1100 330]); theme(gcf,'light'); tiledlayout(1,3);
for s = 1:3
    nexttile; plot(D5.trial(:,1,s)); grid on; ylim([0 5]);
    title(sprintf('proposal std %.2f', D5.proposalSTDs(s))); xlabel('sample'); ylabel('HPC eff loss [%]');
end
exportgraphics(gcf, 'figs/fig_ch4_stepsize.png', 'Resolution', 300)

% Fig 10 (Ch4): traces of the 4 chains and the posterior
ch = D5.chain;  smp = D5.samples;  xTrue = D5.xTrue;
figure('Position',[100 100 1100 600]); theme(gcf,'light'); tiledlayout(2,2);
nexttile; plot(squeeze(ch(:,1,:))); xline(D5.nBurn,'k--','burn-in'); yline(xTrue(1),'k:');
title('HPC eff loss [%], 4 chains'); xlabel('sample');
nexttile; plot(squeeze(ch(:,2,:))); xline(D5.nBurn,'k--','burn-in'); yline(xTrue(2),'k:');
title('HPT eff loss [%], 4 chains'); xlabel('sample');
nexttile; scatter(smp(:,1), smp(:,2), 6, 'filled'); hold on;
plot(xTrue(1), xTrue(2), 'kp', 'MarkerFaceColor','y', 'MarkerSize',12);
xlabel('HPC eff loss [%]'); ylabel('HPT eff loss [%]'); title('Joint posterior'); grid on;
nexttile; histogram(smp(:,1),40,'Normalization','pdf'); hold on;
histogram(smp(:,2),40,'Normalization','pdf'); histogram(sum(smp,2),40,'Normalization','pdf');
xline(xTrue(1),'--'); xline(xTrue(2),'--'); xline(sum(xTrue),'--');
legend('HPC','HPT','HPC + HPT'); xlabel('efficiency loss [%]'); title('Posterior (dashed: true values)');
exportgraphics(gcf, 'figs/fig_ch4_posterior.png', 'Resolution', 300)

% Fig 11 (Ch4): 30 engines, median and 95 % interval against the true value
figure('Position',[100 100 1000 420]); theme(gcf,'light'); tiledlayout(1,2);
for p = 1:2
    nexttile; errorbar(D6.xT(:,p), D6.med(:,p), D6.med(:,p) - D6.lo(:,p), D6.hi(:,p) - D6.med(:,p), 'o');
    hold on; plot([0 5], [0 5], 'k-');
    xlabel('true loss [%]'); ylabel('posterior median [%]'); grid on;
    title(sprintf('%s: %d of 30 inside', faultNames{p}, sum(D6.inside(:,p))));
end
exportgraphics(gcf, 'figs/fig_ch4_repeat.png', 'Resolution', 300)
disp('Figures written to ./figs')
