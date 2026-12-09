function summary = sweep_lda_ridge(trainPath, ridgeValues)
% Sweep cfg.lda.ridge_relative with the same person-grouped folds as main_train.
% Usage: sweep_lda_ridge('train') or sweep_lda_ridge('train',[0.01 0.1 1])
projectRoot=fileparts(fileparts(mfilename('fullpath'))); addpath(genpath(projectRoot));
if nargin<1 || isempty(trainPath), trainPath=fullfile(projectRoot,'train'); end
if nargin<2, ridgeValues=[0.001 0.003 0.01 0.03 0.1 0.3 1 3 10]; end
cfg=config_project(); cfg.train_path=trainPath; cfg.timing.repeats=1;
methods={'lda_bayes','lda_mlp'};
runDir=create_run_dir(cfg.output_root,'sweep_lda_ridge');
diary(fullfile(runDir,'console_log.txt')); c=onCleanup(@() diary('off')); %#ok<NASGU>
[X,y,meta]=load_data(cfg.train_path,cfg,true);
foldID=make_folds(y,meta.person_id,cfg.cv);
rows=numel(ridgeValues)*numel(methods);
Method=cell(rows,1); RidgeRelative=zeros(rows,1); AccuracyMean=zeros(rows,1);
AccuracyStd=zeros(rows,1); AUCMean=zeros(rows,1); AUCStd=zeros(rows,1);
PooledOOFAUC=zeros(rows,1); PooledAccuracy=zeros(rows,1); k=0;
for v=ridgeValues
    for i=1:numel(methods)
        k=k+1; cfg.lda.ridge_relative=v;
        fprintf('\n===== %s | ridge_relative = %g =====\n',methods{i},v);
        r=cross_validate(X,y,meta,foldID,methods{i},cfg);
        Method{k}=methods{i}; RidgeRelative(k)=v;
        AccuracyMean(k)=mean(r.fold_table.Accuracy); AccuracyStd(k)=std(r.fold_table.Accuracy);
        AUCMean(k)=mean(r.fold_table.AUC); AUCStd(k)=std(r.fold_table.AUC);
        PooledOOFAUC(k)=r.pooled_auc; PooledAccuracy(k)=r.pooled_accuracy;
    end
end
summary=table(Method,RidgeRelative,AccuracyMean,AccuracyStd,AUCMean,AUCStd, ...
    PooledOOFAUC,PooledAccuracy);
disp(summary); writetable(summary,fullfile(runDir,'ridge_sweep.csv'));
fig=figure('Visible','off');
for i=1:numel(methods)
    ix=strcmp(Method,methods{i});
    subplot(1,2,1); semilogx(RidgeRelative(ix),100*AccuracyMean(ix),'-o'); hold on;
    subplot(1,2,2); semilogx(RidgeRelative(ix),AUCMean(ix),'-o'); hold on;
end
subplot(1,2,1); xlabel('ridge\_relative'); ylabel('Mean CV accuracy (%)'); grid on;
legend(methods,'Interpreter','none','Location','best');
subplot(1,2,2); xlabel('ridge\_relative'); ylabel('Mean CV AUC'); grid on;
saveas(fig,fullfile(runDir,'ridge_sweep.png')); close(fig);
fprintf('\nFinished: %s\n',runDir);
end
