"""Two-fold DML + frozen-structure MSE versus matched joint MSE."""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from data import DT,HORIZON
from models import (INITIAL,LOW,HIGH,NAMES,Structure,Background,Nuisance,
                    tokens,starts,arrays,labels,rollout,intervention)

DEVICE='cuda'


class Log:
    def __init__(self,path,append=False):self.stream=sys.stdout;self.file=path.open('a' if append else 'w',buffering=1)
    def write(self,value):self.stream.write(value);self.file.write(value)
    def flush(self):self.stream.flush();self.file.flush()


def row(path,values):
    exists=path.exists()
    with path.open('a',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=values)
        if not exists:writer.writeheader()
        writer.writerow(values)


def device(values):return {k:torch.as_tensor(v,device=DEVICE,dtype=torch.float32) for k,v in values.items()}
def subset(batch,ids):return {k:v[ids] for k,v in batch.items()}


@torch.no_grad()
def nuisance_predict(net,x):
    net.eval()
    return torch.cat([net(a) for a in x.split(128)]).cpu().numpy()


def fit_nuisance(net,x,y,vx,vy,scale,epochs,root,delta,round_id,fold,output_names=None):
    # Independent seeds prevent one fold's stopping time from changing another fit's randomness.
    torch.manual_seed(80000+round_id*7+fold)
    target=torch.tensor(y/scale,device=DEVICE)
    optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-3)
    best_loss=float(np.mean((nuisance_predict(net,vx)-vy/scale)**2))
    best=copy.deepcopy(net.state_dict());best_epoch=0
    for epoch in range(1,epochs+1):
        total=0.;net.train()
        for ids in torch.randperm(len(x),device=DEVICE).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=(net(x[ids])-target[ids]).square().mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite nuisance loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(ids)
        val=float(np.mean((nuisance_predict(net,vx)-vy/scale)**2))
        row(root/'training.csv',dict(stage=f'nuisance_dt{delta}',round=round_id,fold=fold,epoch=epoch,
                                    train=total/len(x),validation=val))
        if val>best_loss:break
        best_loss=val;best=copy.deepcopy(net.state_dict());best_epoch=epoch
    net.load_state_dict(best)
    prediction=nuisance_predict(net,vx)*scale
    rmse=np.sqrt(np.mean((prediction-vy)**2,0))
    names=output_names or ['residual_rmse','kappa_gradient_rmse','p_gradient_rmse','lambda_gradient_rmse']
    row(root/'nuisance.csv',dict(delta=delta,round=round_id,fold=fold,epochs_run=epoch,best_epoch=best_epoch,
        validation=best_loss,**dict(zip(names,map(float,rmse)))))
    return prediction


def fit_dml(traces,delta,epochs,rounds,target,root,temperature_history=True,update='practical',separate_nuisance=False,paper_lower=None):
    paper_lower=LOW if paper_lower is None else np.asarray(paper_lower)
    origins=[starts(t,'train',True) for t in traces]
    if update=='paper':
        count=min(map(len,origins));origins=[s[:count] for s in origins]
    def targets(trace,points,theta):
        values=labels(trace,points,theta,delta)
        if update=='paper':values[:,1:]/=theta[None,:]
        return values
    features=[torch.tensor(tokens(t,s,delta,temperature_history),device=DEVICE) for t,s in zip(traces,origins)]
    theta=INITIAL.copy();nets=[];scales=[]
    for fold in range(2):
        torch.manual_seed(41000+fold)
        if separate_nuisance:
            pair=[]
            for head,size in enumerate([1,3]):
                torch.manual_seed(41000+fold+10000*head)
                net=Nuisance();net.head[-1]=torch.nn.Linear(128,size)
                pair.append(net.cuda())
            nets.append(pair)
        else:nets.append(Nuisance().cuda())
        scales.append(np.maximum(targets(traces[fold],origins[fold],theta).std(0),.001))
    records=[]
    for iteration in range(1,rounds+1):
        outcomes=[targets(t,s,theta) for t,s in zip(traces,origins)]
        residuals=[];gradients=[]
        for fold in range(2):
            held=1-fold
            if separate_nuisance:
                parts=[]
                for head,(cols,name,names) in enumerate([
                        (slice(0,1),'epsilon',['residual_rmse']),
                        (slice(1,4),'gradient',['kappa_gradient_rmse','p_gradient_rmse','lambda_gradient_rmse'])]):
                    folder=target/name;folder.mkdir(exist_ok=True)
                    parts.append(fit_nuisance(nets[fold][head],features[fold],outcomes[fold][:,cols],
                        features[held],outcomes[held][:,cols],scales[fold][cols],epochs,folder,delta,iteration,fold,output_names=names))
                prediction=np.concatenate(parts,axis=1)
            else:
                prediction=fit_nuisance(nets[fold],features[fold],outcomes[fold],features[held],outcomes[held],
                                         scales[fold],epochs,root,delta,iteration,fold)
            residuals.append(outcomes[held][:,0]-prediction[:,0])
            gradients.append(-(outcomes[held][:,1:]-prediction[:,1:]))
            if iteration==rounds:
                np.savez_compressed(target/f'nuisance_fold{held}.npz',target=outcomes[held],prediction=prediction,
                                    origins=origins[held],theta=theta)
        residual=np.concatenate(residuals).astype(float);factor=np.concatenate(gradients).astype(float)
        score=np.mean(residual[:,None]*factor,0);matrix=factor.T@factor/len(factor)
        rms=np.sqrt(np.maximum(np.diag(matrix),1e-12));correlation=matrix/rms[:,None]/rms[None,:]
        condition=float(np.linalg.cond(correlation))
        if not np.isfinite(condition) or condition>1e8:raise RuntimeError(f'DML matrix nearly singular: {condition}')
        if update=='paper':
            ridge=delta**2/len(residual)
            step=np.linalg.solve(matrix+ridge*np.eye(3),score)
            theta=theta-step
        else:
            direction=np.linalg.solve(correlation+.02*np.eye(3),score/rms)/rms
            step=np.clip(.2*direction,-.25,.25)
            theta=np.exp(np.clip(np.log(theta)-step,np.log(LOW),np.log(HIGH)))
        record=dict(round=iteration,score=float(np.linalg.norm(score)),condition=condition,
                    raw_condition=float(np.linalg.cond(matrix)),step=float(np.linalg.norm(step)),
                    **{name:float(v) for name,v in zip(NAMES,theta)})
        row(target/'dml.csv',record);records.append(record)
        print(f'DML dt={delta} round={iteration}/{rounds} score={record["score"]:.5g} cond={condition:.3g} theta={theta}',flush=True)
        if update=='paper' and (np.any(theta<paper_lower) or np.any(theta>HIGH)):
            raise RuntimeError(f'Paper update left parameter domain (lower={paper_lower}): {theta}')
    fig,axes=plt.subplots(3,1,figsize=(9,9),layout='constrained')
    for ax,key in zip(axes[:2],['score','condition']):ax.semilogy([r['round'] for r in records],[r[key] for r in records]);ax.set_ylabel(key)
    for name in NAMES:axes[2].plot([r['round'] for r in records],[r[name] for r in records],label=name)
    axes[2].legend();axes[2].set_xlabel('Round')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(target/'dml.png',dpi=150);plt.close(fig)
    del nets,features;torch.cuda.empty_cache()
    return theta


@torch.no_grad()
def predict(f,g,batch,f_only=False):
    f.eval();g.eval()
    return torch.cat([rollout(f,g,subset(batch,slice(i,i+64)),f_only=f_only) for i in range(0,len(batch['initial']),64)]).cpu().numpy()


def fit_mse(theta,joint,train,validation,epochs,root,stage,record_losses=True,theta_file=None):
    torch.manual_seed(31415)
    f=Structure(theta).cuda();g=Background().cuda();f.log_theta.requires_grad_(joint)
    frozen=f.log_theta.detach().clone()
    groups=[dict(params=g.parameters(),lr=3e-4)]
    if joint:groups.append(dict(params=f.parameters(),lr=3e-3))
    optimizer=torch.optim.AdamW(groups,weight_decay=1e-3)
    best_loss=float('inf');best=None
    theta_file=theta_file or root/'mse_theta.csv'
    def record_theta(epoch):
        row(theta_file,dict(stage=stage,epoch=epoch,**dict(zip(NAMES,map(float,f.theta().detach().cpu())))))
    record_theta(0)
    if record_losses:
        initial_train=float(np.mean((predict(f,g,train)-train['target'].cpu().numpy())**2))
        initial_validation=float(np.mean((predict(f,g,validation)-validation['target'].cpu().numpy())**2))
        row(root/'training.csv',dict(stage=stage,round=0,fold=-1,epoch=0,train=initial_train,validation=initial_validation))
        print(f'{stage} epoch=0/{epochs} untrained train={initial_train:.5f} validation={initial_validation:.5f}',flush=True)
    for epoch in range(1,epochs+1):
        g.train();total=0.
        for ids in torch.randperm(len(train['initial']),device=DEVICE).split(64):
            optimizer.zero_grad(set_to_none=True);batch=subset(train,ids)
            loss=(rollout(f,g,batch)-batch['target']).square().mean()
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite {stage} loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(list(f.parameters())+list(g.parameters()),1.);optimizer.step()
            if joint:f.project()
            total+=float(loss.detach())*len(ids)
        val=float(np.mean((predict(f,g,validation)-validation['target'].cpu().numpy())**2))
        if record_losses:row(root/'training.csv',dict(stage=stage,round=0,fold=-1,epoch=epoch,train=total/len(train['initial']),validation=val))
        record_theta(epoch)
        if val<best_loss:best_loss=val;best=copy.deepcopy((f.state_dict(),g.state_dict()))
        print(f'{stage} epoch={epoch}/{epochs} train={total/len(train["initial"]):.5f} validation={val:.5f}',flush=True)
    f.load_state_dict(best[0]);g.load_state_dict(best[1])
    if not joint:assert torch.equal(frozen,f.log_theta)
    return f,g


def dataset(traces,split):
    parts=[arrays(t,starts(t,split)) for t in traces]
    return device({key:np.concatenate([p[key] for p in parts]) for key in parts[0]})


def plot_intervention(values,target,intervention_settings=None):
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    labels=['Fan .3 -> .8; supply20C','Supply20 ->24C; fan .6']
    if intervention_settings is not None:
        fan,supply=intervention_settings
        if fan.get('contextual'):
            labels=[f'Fan baseline +/- {fan["fan_delta"]}; supply held at origin',
                    f'Supply baseline +/- {supply["supply_delta"]}C; fan held at origin']
        else:
            labels=[f'Fan {fan["fan"][0]} -> {fan["fan"][1]}; supply {fan["supply"][0]}C',
                    f'Supply {supply["supply"][0]} -> {supply["supply"][1]}C; fan {supply["fan"][0]}']
    for kind,label in enumerate(labels):
        mean=values['true_effect'][kind].mean(0)
        axes[kind,0].plot(values['horizon'],mean,'k--',label='Simulator (paired noise cancels)',lw=2)
        for key,names,colors,style in [
                ('effect',['DML f+g','Joint MSE f+g'],['#15946b','#c53b48'],'-'),
                ('effect_f_only',['DML f-only','Joint MSE f-only'],['#2878b5','#ad7018'],'-.')]:
            if key not in values:continue
            for j in range(2):
                effect=values[key][kind,j].mean(0)
                width=2.6 if key=='effect' else 1.5
                axes[kind,0].plot(values['horizon'],effect,label=names[j],color=colors[j],ls=style,lw=width)
                axes[kind,1].plot(values['horizon'],abs(effect-mean),label=names[j],color=colors[j],ls=style,lw=width)
        axes[kind,0].set(title=label,ylabel='ATE (C)');axes[kind,1].set(ylabel='Absolute ATE error (C)')
    for ax in axes.flat:ax.set_xlabel('Minutes');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(target/'intervention.png',dpi=150);plt.close(fig)


def plot_mse_theta(root,filename,epochs,deltas=(2,5)):
    records=list(csv.DictReader(filename.open()))
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,layout='constrained')
    pure=[r for r in records if r['stage']=='joint_MSE']
    replay='replay' in filename.stem
    for ax,name in zip(axes,NAMES):
        ax.plot([int(r['epoch']) for r in pure],[float(r[name]) for r in pure],color='#c53b48',marker='.',label='Joint MSE'+(' (replay)' if replay else ''))
        for delta,color in zip(deltas,['#15946b','#2878b5','#ad7018','#8659a1']*len(deltas)):
            saved=torch.load(root/f'dt{delta}/models.pt',map_location='cpu',weights_only=True)
            ax.axhline(float(saved['theta_dml'][NAMES.index(name)]),color=color,ls='--',label=f'DML dt{delta} + MSE (frozen)')
        ax.set_ylabel(name);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_title('MSE-stage parameters'+('; pure MSE replayed with the original seed' if replay else ''))
    axes[-1].set(xlabel='Epoch (0 = initialization)',xticks=np.arange(0,epochs+1,2))
    fig.savefig(root/'mse_theta.png',dpi=150);plt.close(fig)


def evaluate(models,traces,config,truth,target):
    test=dataset(traces,'test');prediction=np.array([predict(f,g,test) for f,g in models])
    context_parts=[arrays(traces[i],np.array([origin])) for i,origin in config['contexts']]
    base=device({key:np.concatenate([p[key] for p in context_parts]) for key in context_parts[0]})
    effects=[];effects_f_only=[]
    for kind in range(2):
        control=intervention(base,kind,0,config['actuator_k_per_minute'])
        treated=intervention(base,kind,1,config['actuator_k_per_minute'])
        effects.append(np.array([predict(f,g,treated)-predict(f,g,control) for f,g in models]))
        effects_f_only.append(np.array([predict(f,g,treated,True)-predict(f,g,control,True) for f,g in models]))
    values=dict(prediction=prediction,target=test['target'].cpu().numpy(),true=test['true'].cpu().numpy(),
                initial=test['initial'].cpu().numpy(),controls=test['controls'].cpu().numpy(),
                effect=np.array(effects),effect_f_only=np.array(effects_f_only),true_effect=truth['true_effect'],horizon=np.arange(1,int(HORIZON/DT)+1)*DT)
    np.savez_compressed(target/'evaluation.npz',**values)
    colors=['#15946b','#c53b48'];names=['DML + MSE','Joint MSE'];metrics=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for j in range(2):
        rmse=np.sqrt(np.mean((prediction[j]-values['target'])**2,0))
        bg=np.sqrt(np.mean((prediction[j]-values['true'])**2,0))
        axes[0].plot(values['horizon'],rmse,label=names[j],color=colors[j]);axes[1].plot(values['horizon'],bg,label=names[j],color=colors[j])
        error=abs(values['effect'][:,j].mean(1)-values['true_effect'].mean(1))
        metrics.append(dict(method=names[j],prediction120=float(rmse[-1]),true_prediction120=float(bg[-1]),
                            prediction_all_horizons=float(np.sqrt(np.mean((prediction[j]-values['target'])**2))),
                            fan_error120=float(error[0,-1]),supply_error120=float(error[1,-1]),
                            fan_curve_rmse=float(np.sqrt(np.mean(error[0]**2))),supply_curve_rmse=float(np.sqrt(np.mean(error[1]**2))),
                            fan_individual_rmse120=float(np.sqrt(np.mean((values['effect'][0,j,:,-1]-values['true_effect'][0,:,-1])**2))),
                            supply_individual_rmse120=float(np.sqrt(np.mean((values['effect'][1,j,:,-1]-values['true_effect'][1,:,-1])**2)))))
    for ax,label in zip(axes,['Temperature sensor','Before measurement noise']):ax.set(title=label,xlabel='Minutes',ylabel='RMSE (C)');ax.legend();ax.grid(alpha=.2)
    fig.savefig(target/'prediction.png',dpi=150);plt.close(fig)
    plot_intervention(values,target)
    selected=np.linspace(0,len(values['target'])-1,24,dtype=int)
    def example(fig,index):
        grid=fig.add_gridspec(2,1,height_ratios=[3,1]);a=fig.add_subplot(grid[0]);b=fig.add_subplot(grid[1],sharex=a)
        a.plot(values['horizon'],values['target'][index],'k-',label='Measured temperature',lw=1)
        a.plot(values['horizon'],values['true'][index],'k--',label='Before noise',lw=1)
        for j in range(2):a.plot(values['horizon'],prediction[j,index],label=names[j],color=colors[j])
        a.set(title=f'Test sample {index}',ylabel='Temperature (C)');a.legend(fontsize=8);a.grid(alpha=.2)
        b.step(values['horizon'],values['controls'][index,:,0],label='Fan command',color='#2878b5')
        bb=b.twinx();bb.step(values['horizon'],values['controls'][index,:,1],label='Supply setpoint',color='#a5651a')
        b.set(xlabel='Minutes',ylabel='Fan fraction',ylim=(0,1));bb.set_ylabel('Supply setpoint (C)')
        b.legend(loc='upper left',fontsize=8);bb.legend(loc='upper right',fontsize=8);b.grid(alpha=.2)
    with PdfPages(target/'prediction_examples.pdf') as pdf:
        for index in selected:
            fig=plt.figure(figsize=(11,6),layout='constrained');example(fig,index);pdf.savefig(fig);plt.close(fig)
    fig=plt.figure(figsize=(13,11),layout='constrained')
    for panel,index in zip(fig.subfigures(2,2).flat,selected[[0,7,15,23]]):example(panel,index)
    fig.savefig(target/'prediction_examples.png',dpi=150);plt.close(fig)
    return metrics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--rounds',type=int,default=20)
    parser.add_argument('--phase',choices=['train','evaluate','all','diagnostics'],default='all')
    parser.add_argument('--no-nuisance-temperature',action='store_true')
    parser.add_argument('--deltas',type=float,nargs='+',default=[2,5])
    parser.add_argument('--update',choices=['practical','paper'],default='practical')
    parser.add_argument('--separate-nuisance',action='store_true')
    parser.add_argument('--paper-lower',type=float,nargs=3,default=None)
    args=parser.parse_args();root=args.output.resolve()
    args.deltas=[int(delta) if float(delta).is_integer() else delta for delta in args.deltas]
    sys.stdout=Log(root/'work/diagnostics.log' if args.phase=='diagnostics' else root/'training.log',args.phase=='evaluate');torch.set_num_threads(4)
    if args.phase in ('evaluate','diagnostics') and (root/'experiment_config.json').exists():
        previous=json.loads((root/'experiment_config.json').read_text())
        args.no_nuisance_temperature=not previous.get('nuisance_temperature_history',True)
        args.deltas=previous.get('deltas',args.deltas)
        args.update=previous.get('dml_update',args.update)
        args.separate_nuisance=previous.get('separate_nuisance',False)
        args.paper_lower=previous.get('paper_lower',args.paper_lower)
    if args.phase in ('train','all'):
        settings=json.loads((root/'experiment_config.json').read_text()) if (root/'experiment_config.json').exists() else {}
        settings.update(epochs=args.epochs,rounds=args.rounds,deltas=args.deltas,
                        nuisance_temperature_history=not args.no_nuisance_temperature,dml_update=args.update,
                        separate_nuisance=args.separate_nuisance,paper_lower=args.paper_lower,completed=False)
        (root/'experiment_config.json').write_text(json.dumps(settings,indent=2))
    p=np.load(root/'data.npz')
    traces=[{key:p[f'{key}{i}'] for key in ('signals','controls','y','x1','x2','flow_mid')} for i in range(2)]
    if args.phase in ('train','all'):
        train=dataset(traces,'train');validation=dataset(traces,'validation')
        print(f'Nuisance temperature history={not args.no_nuisance_temperature}; MSE history unchanged',flush=True)
        print(f'Train windows={len(train["initial"])}, validation={len(validation["initial"])}',flush=True)
        pure=fit_mse(INITIAL,True,train,validation,args.epochs,root,'joint_MSE')
        torch.save(dict(f=pure[0].state_dict(),g=pure[1].state_dict()),root/'joint_mse.pt')
        for delta in args.deltas:
            target=root/f'dt{delta}';target.mkdir(exist_ok=True)
            print(f'START DML dt={delta}',flush=True)
            theta=fit_dml(traces,delta,args.epochs,args.rounds,target,root,not args.no_nuisance_temperature,args.update,args.separate_nuisance,args.paper_lower)
            f,g=fit_mse(theta,False,train,validation,args.epochs,root,f'DML_dt{delta}_MSE')
            np.testing.assert_allclose(f.theta().detach().cpu().numpy(),theta,rtol=1e-6)
            torch.save(dict(f=f.state_dict(),g=g.state_dict(),theta_dml=torch.tensor(theta)),target/'models.pt')
            del f,g;torch.cuda.empty_cache()
        plot_mse_theta(root,root/'mse_theta.csv',args.epochs,args.deltas)
        if args.phase=='train':
            print('ALL TRAINING COMPLETED; evaluate after simulator counterfactuals finish',flush=True)
            return
    config=json.loads((root/'data_config.json').read_text())
    truth=np.load(root/'interventions.npz')
    def load_pair(filename):
        saved=torch.load(filename,map_location='cpu',weights_only=True)
        f=Structure().cuda();g=Background().cuda();f.load_state_dict(saved['f']);g.load_state_dict(saved['g'])
        return f,g
    pure=load_pair(root/'joint_mse.pt')
    if args.phase=='diagnostics':
        parts=[arrays(traces[i],np.array([origin])) for i,origin in config['contexts']]
        base=device({key:np.concatenate([p[key] for p in parts]) for key in parts[0]})
        for delta in args.deltas:
            target=root/f'dt{delta}';models=[load_pair(target/'models.pt'),pure]
            with np.load(target/'evaluation.npz') as saved:values={key:saved[key] for key in saved.files}
            effects=[]
            for kind in range(2):
                control=intervention(base,kind,0,config['actuator_k_per_minute'])
                treated=intervention(base,kind,1,config['actuator_k_per_minute'])
                effects.append(np.array([predict(f,g,treated,True)-predict(f,g,control,True) for f,g in models]))
                for j,(f,g) in enumerate(models):
                    actual=predict(f,g,treated)-predict(f,g,control)
                    np.testing.assert_allclose(actual,values['effect'][kind,j],atol=1e-5,rtol=1e-5)
            values['effect_f_only']=np.array(effects)
            np.savez_compressed(target/'evaluation.npz',**values);plot_intervention(values,target)
            print(f'REPLOTTED dt{delta}; original f+g curves verified unchanged',flush=True)
            print('120min ATE, rows fan/supply; columns DML/joint:',values['effect_f_only'].mean(2)[:,:,-1],flush=True)
        theta_file=root/'mse_theta_replay.csv'
        theta_file.unlink(missing_ok=True)
        f,g=fit_mse(INITIAL,True,dataset(traces,'train'),dataset(traces,'validation'),args.epochs,root,'joint_MSE',False,theta_file)
        for name,new,old in [('f',f,pure[0]),('g',g,pure[1])]:
            difference=max(float((v-old.state_dict()[k]).abs().max()) for k,v in new.state_dict().items())
            print(f'Replay selected checkpoint {name}: max absolute state difference={difference:.9g}',flush=True)
        plot_mse_theta(root,theta_file,args.epochs,args.deltas)
        print('DIAGNOSTICS COMPLETED; original checkpoints retained',flush=True)
        return
    results={}
    for delta in args.deltas:
        target=root/f'dt{delta}'
        f,g=load_pair(target/'models.pt')
        metrics=evaluate([(f,g),pure],traces,config,truth,target);results[f'dt{delta}']=metrics
        losses=list(csv.DictReader((root/'training.csv').open()))
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
        for stage in ['joint_MSE',f'DML_dt{delta}_MSE']:
            entries=[r for r in losses if r['stage']==stage]
            ax.plot([int(r['epoch']) for r in entries],[float(r['train']) for r in entries],label=stage+' train')
            ax.plot([int(r['epoch']) for r in entries],[float(r['validation']) for r in entries],'--',label=stage+' validation')
        ax.set(xlabel='Epoch',ylabel='MSE (C squared)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.savefig(target/'loss.png',dpi=150);plt.close(fig)
        lines=['# BESTEST AIR experiment','',
               'f = kappa * normalized_flow ** p * (supply - Y) + lambda * (outside - Y).',
               'Nonlinear learned parameters kappa,p,lambda. Explicit thermal feedback resides in f.',
               f'Nuisance observed temperature history included: {not args.no_nuisance_temperature}. Other nuisance inputs and all MSE inputs are unchanged.',
               f'DML update mode: {args.update}. Paper mode uses physical-parameter gradients, equal fold sizes, ridge=delta**2/N, and the direct update without damping or clipping.',
               f'Separate epsilon/G attention networks and independent early stopping: {args.separate_nuisance}.',
               f'Paper-update lower parameter bounds: {args.paper_lower if args.paper_lower is not None else LOW.tolist()}; upper bounds: {HIGH.tolist()}. MSE projection bounds are unchanged.',
               'Both DML integrals use the recorded observed path, with composite native 30-second quadrature over the full window. No DML rollout; this is not an exact continuous FMU integral.',
               'g uses strictly past observed histories and current exogenous measurements plus future clock; no post-origin treatment or predicted Y.',
               'Weather outside the origin is forecast by persistence; future actual weather/Y is not supplied to the predictor.',
               'Two independent control/noise trajectories, same fixed weather; observed temperature noise SD .03C. Split: warmup1/train14/validation2/test3 days.',
               'Nuisance uses opposite-trajectory early stopping at first validation rise, including epoch0. This is validation-on-held-fold, not strict theoretical cross-fitting.',
               'This is a high-fidelity ODE application with measurement noise, not a claim that the SDE assumptions hold exactly.','',
               '| Scale | Method | Sensor RMSE120 | True T RMSE120 | Fan ATE error120 | Supply ATE error120 | Fan curve RMSE | Supply curve RMSE |',
               '|---|---|---:|---:|---:|---:|---:|---:|']
        for scale,rows in results.items():
            for r in rows:lines.append(f"| {scale} | {r['method']} | {r['prediction120']:.4f} | {r['true_prediction120']:.4f} | {r['fan_error120']:.4f} | {r['supply_error120']:.4f} | {r['fan_curve_rmse']:.4f} | {r['supply_curve_rmse']:.4f} |")
        lines+=['','All errors in C. Intervention held for 2h within training dose/duration support. 32 test contexts; same full prior histories replayed for each arm.',
                '',json.dumps(results,indent=2)]
        (root/'REPORT.md').write_text('\n'.join(lines));print(f'DONE dt{delta}: {json.dumps(metrics)}',flush=True)
        del f,g;torch.cuda.empty_cache()
    diagnosis=['','## Parameter diagnostic','',
        'With fan held at 0.6, the two supply intervention arms share the same initial state and g. Their difference obeys a linear response with decay kappa*flow**p+lambda.',
        'After actuator settling, the limiting response to +4C supply is 4*kappa*0.6**p/(kappa*0.6**p+lambda). This diagnostic does not fit test labels.','',
        '| Model | kappa | p | lambda | Limiting +4C supply response |','|---|---:|---:|---:|---:|']
    parameter_sets=[('Joint MSE',pure[0].theta().detach().cpu().numpy())]
    for delta in args.deltas:
        saved=torch.load(root/f'dt{delta}/models.pt',map_location='cpu',weights_only=True)
        parameter_sets.append((f'DML dt{delta}',saved['theta_dml'].numpy()))
    for name,theta in parameter_sets:
        a,p,lam=theta;conductance=a*.6**p
        diagnosis.append(f'| {name} | {a:.6f} | {p:.6f} | {lam:.6f} | {4*conductance/(conductance+lam):.4f} |')
    diagnosis+=['','DML score convergence and a nonsingular matrix do not establish correct physical parameters. The finite-window estimator, nuisance accuracy, measurement error and omitted wall dynamics remain possible causes; this run does not separate them.',
        'The first-order structure is an approximation to the high-order FMU. Background wall heat exchange can react to post-origin controls, while the fitted background trajectory is held fixed between intervention arms.']
    with (root/'REPORT.md').open('a') as handle:handle.write('\n'.join(diagnosis)+'\n')
    settings=json.loads((root/'experiment_config.json').read_text()) if (root/'experiment_config.json').exists() else {}
    settings.update(dict(epochs=args.epochs,rounds=args.rounds,deltas=args.deltas,
        model='kappa*u_effective**p*(supply-Y)+lambda*(outside-Y)+g(H0,Z0,time)',
        predictor_weather='persistence',g_post_origin_Y_or_treatment=False,
        nuisance_temperature_history=not args.no_nuisance_temperature,dml_update=args.update,
        separate_nuisance=args.separate_nuisance,completed=True))
    (root/'experiment_config.json').write_text(json.dumps(settings,indent=2))
    print('ALL EXPERIMENTS COMPLETED',flush=True)


if __name__=='__main__':main()
