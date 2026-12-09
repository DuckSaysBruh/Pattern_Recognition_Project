function expRoot = run_full_experiments(stages, trainPath)
% Full-pipeline experiments: every model is built by main_train(cfg) and
% evaluated by main_test(model, folder, labelCSV) on persons never trained on.
%   E0  person-disjoint split: 10 persons/class held out (40 images)
%   E1  baseline: all four methods, train pool -> clean holdout
%   E2  robustness: same final models -> perturbed holdout copies
%   E3  learning curve: 5/10/20/40 persons per class, 3 random draws
%   E4  LDA ridge_relative sweep under small/full data, clean + perturbed
%   E5  per-image standardization (cfg.preprocess.per_image_standardize)
% Usage: run_full_experiments            (all stages)
%        run_full_experiments({'E1','E2'})
projectRoot=fileparts(fileparts(mfilename('fullpath'))); addpath(genpath(projectRoot));
if nargin<1 || isempty(stages), stages={'E1','E2','E3','E4','E5'}; end
if nargin<2 || isempty(trainPath), trainPath=fullfile(projectRoot,'train'); end
base=config_project();
expRoot=create_run_dir(base.output_root,'full_experiments');
diary(fullfile(expRoot,'experiment_log.txt')); c=onCleanup(@() diary('off')); %#ok<NASGU>
fprintf('Experiment root: %s\n',expRoot);

%% E0 split
rng(7,'twister');
files=dir(fullfile(trainPath,'*.png'));
names={files.name}'; tok=regexp(names,'^(man|woman)_(\d+)_(\d+)\.png$','tokens','once');
assert(all(~cellfun(@isempty,tok)),'Unexpected training filename.');
cls=cellfun(@(t) t{1},tok,'UniformOutput',false); pid=cellfun(@(t) str2double(t{2}),tok);
person=strcat(cls,'_',string(pid)); label=double(strcmp(cls,'woman'));
holdPersons=strings(0,1);
for c0={'man','woman'}
    p=unique(pid(strcmp(cls,c0{1}))); p=p(randperm(numel(p)));
    holdPersons=[holdPersons; c0{1}+"_"+string(p(1:10))]; %#ok<AGROW>
end
isHold=ismember(person,holdPersons);
dataDir=fullfile(expRoot,'data');
poolDir=fullfile(dataDir,'train_pool'); copy_files(trainPath,names(~isHold),poolDir);
holdClean=fullfile(dataDir,'holdout_clean'); copy_files(trainPath,names(isHold),holdClean);
labelCSV=fullfile(dataDir,'holdout_labels.csv');
writetable(table(names(isHold),label(isHold),'VariableNames',{'File','Label'}),labelCSV);
poolNames=names(~isHold); poolPerson=person(~isHold); poolCls=cls(~isHold);
fprintf('E0: pool=%d images, holdout=%d images (%d persons)\n', ...
    numel(poolNames),sum(isHold),numel(holdPersons));

%% Perturbed holdout copies
perts=perturbation_list();
testSets=struct('name',{'clean'},'dir',{holdClean});
for i=1:numel(perts)
    d=fullfile(dataDir,['holdout_' perts(i).name]); mkdir(d);
    rng(100+i,'twister');
    for j=find(isHold)'
        I=im2double(imread(fullfile(trainPath,names{j})));
        J=min(max(perts(i).fn(I),0),1);
        imwrite(J,fullfile(d,names{j}));
    end
    testSets(end+1)=struct('name',perts(i).name,'dir',d); %#ok<AGROW>
end
allMethods={'pca_bayes','lda_bayes','pca_mlp','lda_mlp'};
rows={};

%% E1 + E2
if any(ismember({'E1','E2'},stages))
    cfg=base; cfg.methods=allMethods; cfg.train_path=poolDir;
    cfg.output_root=fullfile(expRoot,'E1_E2');
    runDir=main_train(cfg);
    sets=testSets; if ~ismember('E2',stages), sets=sets(1); end
    rows=[rows; evaluate_run(runDir,allMethods,sets,labelCSV,'E1_E2',40,NaN,1)];
    save_rows(expRoot,rows);
end

%% E3 learning curve
if ismember('E3',stages)
    hard={'clean','noise_0.10','bright_-0.15','lowres_40'};
    sets=testSets(ismember({testSets.name},hard));
    for n=[5 10 20 40]
        nRep=3; if n==40, nRep=1; end
        for rep=1:nRep
            subDir=subset_dir(dataDir,poolDir,poolNames,poolPerson,poolCls,n,rep);
            cfg=base; cfg.methods=allMethods; cfg.train_path=subDir;
            cfg.pca.n_dims=min(base.pca.n_dims,small_pca_dims(n,base.cv.num_folds));
            cfg.output_root=fullfile(expRoot,'E3_learning_curve');
            runDir=main_train(cfg);
            rows=[rows; evaluate_run(runDir,allMethods,sets,labelCSV,'E3',n,NaN,rep)]; %#ok<AGROW>
            save_rows(expRoot,rows);
        end
    end
end

%% E4 ridge sweep (3 random person subsets for small n)
if ismember('E4',stages)
    for n=[5 10 40]
        nRep=3; if n==40, nRep=1; end
        for rep=1:nRep
            subDir=subset_dir(dataDir,poolDir,poolNames,poolPerson,poolCls,n,rep);
            for v=[0.001 0.01 0.1 1 10]
                cfg=base; cfg.methods={'lda_bayes','lda_mlp'}; cfg.train_path=subDir;
                cfg.lda.ridge_relative=v;
                cfg.output_root=fullfile(expRoot,'E4_ridge');
                runDir=main_train(cfg);
                rows=[rows; evaluate_run(runDir,cfg.methods,testSets,labelCSV,'E4',n,v,rep)]; %#ok<AGROW>
                save_rows(expRoot,rows);
            end
        end
    end
end

%% E5 per-image standardization: E1/E2 and small-n draws with the flag on
if ismember('E5',stages)
    for n=[40 5 10]
        nRep=3; if n==40, nRep=1; end
        for rep=1:nRep
            if n==40, subDir=poolDir;
            else, subDir=subset_dir(dataDir,poolDir,poolNames,poolPerson,poolCls,n,rep); end
            cfg=base; cfg.methods=allMethods; cfg.train_path=subDir;
            cfg.preprocess.per_image_standardize=true;
            cfg.pca.n_dims=min(base.pca.n_dims,small_pca_dims(n,base.cv.num_folds));
            cfg.output_root=fullfile(expRoot,'E5_per_image');
            runDir=main_train(cfg);
            rows=[rows; evaluate_run(runDir,allMethods,testSets,labelCSV,'E5',n,NaN,rep)]; %#ok<AGROW>
            save_rows(expRoot,rows);
        end
    end
end
T=save_rows(expRoot,rows); disp(T);
fprintf('\nAll stages finished: %s\n',expRoot);
end

function perts=perturbation_list()
perts=struct('name',{},'fn',{});
add=@(p,n,f) [p, struct('name',n,'fn',f)];
perts=add(perts,'bright_+0.15',@(I) I+0.15);
perts=add(perts,'bright_-0.15',@(I) I-0.15);
perts=add(perts,'gamma_0.6',@(I) I.^0.6);
perts=add(perts,'gamma_1.6',@(I) I.^1.6);
perts=add(perts,'contrast_0.6',@(I) 0.5+0.6*(I-0.5));
perts=add(perts,'noise_0.03',@(I) I+0.03*randn(size(I)));
perts=add(perts,'noise_0.10',@(I) I+0.10*randn(size(I)));
perts=add(perts,'blur_2',@(I) gauss_blur(I,2));
perts=add(perts,'blur_6',@(I) gauss_blur(I,6));
perts=add(perts,'flip',@(I) fliplr(I));
perts=add(perts,'shift_32',@(I) shift_right(I,32,0.8));
perts=add(perts,'shift_64',@(I) shift_right(I,64,0.8));
perts=add(perts,'jpeg_q15',@jpeg_roundtrip);
perts=add(perts,'lowres_40',@(I) imresize(imresize(I,[40 40]),[640 640]));
end

function J=gauss_blur(I,sigma)
% Base-MATLAB Gaussian blur (no Image Processing Toolbox), replicate padding.
r=ceil(3*sigma); g=exp(-(-r:r).^2/(2*sigma^2)); g=g/sum(g); J=zeros(size(I));
for ch=1:size(I,3)
    A=I(:,:,ch); A=[repmat(A(:,1),1,r) A repmat(A(:,end),1,r)];
    A=[repmat(A(1,:),r,1); A; repmat(A(end,:),r,1)];
    J(:,:,ch)=conv2(g,g,A,'valid');
end
end

function J=shift_right(I,dx,fill)
J=fill*ones(size(I)); J(:,dx+1:end,:)=I(:,1:end-dx,:);
end

function J=jpeg_roundtrip(I)
f=[tempname '.jpg']; imwrite(I,f,'Quality',15); J=im2double(imread(f)); delete(f);
end

function k=small_pca_dims(nPersons,folds)
% Smallest CV training fold has (nPersons - ceil(nPersons/folds))*2*2 images.
nTrain=4*(nPersons-ceil(nPersons/folds)); k=nTrain-2;
end

function d=subset_dir(dataDir,poolDir,poolNames,poolPerson,poolCls,n,rep)
d=fullfile(dataDir,sprintf('pool_n%02d_rep%d',n,rep));
if exist(d,'dir'), return; end
rng(1000*n+rep,'twister'); keep=false(size(poolNames));
for c0={'man','woman'}
    p=unique(poolPerson(strcmp(poolCls,c0{1}))); p=p(randperm(numel(p)));
    keep=keep | ismember(poolPerson,p(1:n));
end
copy_files(poolDir,poolNames(keep),d);
end

function copy_files(src,names,dst)
if ~exist(dst,'dir'), mkdir(dst); end
for i=1:numel(names), copyfile(fullfile(src,names{i}),fullfile(dst,names{i})); end
end

function rows=evaluate_run(runDir,methods,sets,labelCSV,stage,n,ridge,rep)
rows={}; E=load(fullfile(runDir,'experiment.mat'),'summary'); S=E.summary; S.Method=string(S.Method);
for m=1:numel(methods)
    modelPath=fullfile(runDir,methods{m},'final_model.mat');
    cvAcc=S.AccuracyMean(S.Method==methods{m}); cvAUC=S.AUCMean(S.Method==methods{m});
    for s=1:numel(sets)
        testDir=main_test(modelPath,sets(s).dir,labelCSV);
        R=load(fullfile(testDir,'test_results.mat'),'P'); P=R.P;
        y=P.TrueLabel; p=min(max(P.FemaleScore,1e-12),1-1e-12);
        pc=y.*p+(1-y).*(1-p);
        [fpr,tpr]=compute_roc(y,P.FemaleScore);
        rows(end+1,:)={stage,methods{m},n,ridge,rep,sets(s).name,cvAcc,cvAUC, ...
            mean(P.Prediction==y),compute_auc(fpr,tpr),-mean(log(pc)),min(pc), ...
            mean(P.Prediction==1),runDir}; %#ok<AGROW>
    end
end
end

function T=save_rows(expRoot,rows)
T=cell2table(rows,'VariableNames',{'Stage','Method','PersonsPerClass','RidgeRelative', ...
    'Rep','TestSet','CVAccuracy','CVAUC','TestAccuracy','TestAUC','TestLogLoss', ...
    'WorstTrueClassScore','FractionPredictedFemale','RunDir'});
writetable(T,fullfile(expRoot,'all_results.csv'));
end
