"""Scientific vector plots for the expanded probability/statistics explanations."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'ml-interview-book/diagrams'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#17364A','text.color':'#17364A','axes.titleweight':'bold',
                     'font.family':'DejaVu Sans','pdf.fonttype':42})


def save(fig,name):
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT/(name+'.pdf'),metadata={'Creator':'Original interview-reference figure'})
    plt.close(fig)


def main():
    fig,ax=plt.subplots(figsize=(7,3.3))
    ax.step([0,1,3,4],[1,.75,.375,.375],where='post',color='#156B79',linewidth=2)
    ax.scatter([2,4],[.75,.375],marker='+',s=100,color='#A64732',label='Censored: no survival drop')
    ax.scatter([1,3],[.75,.375],color='#156B79',label='Observed event')
    ax.annotate('Risk set 4; multiply by 3/4',(1,.75),xytext=(1.25,.9),arrowprops={'arrowstyle':'->','color':'#6B7780'})
    ax.annotate('Risk set 2; multiply by 1/2',(3,.375),xytext=(1.05,.14),arrowprops={'arrowstyle':'->','color':'#6B7780'})
    ax.set(xlabel='Time since observation began',ylabel='Estimated survival',ylim=(0,1.05),xlim=(-.1,4.5),title='Censoring changes risk sets; it is not a failure event')
    ax.legend(loc='upper right',fontsize=8);save(fig,'publication-survival')
    fig,axes=plt.subplots(1,2,figsize=(7,3.2))
    axes[0].bar([0,1],[.5,.5],color='#D9E9EB',label='Proposal Q')
    axes[0].bar([0,1],[.25,.75],width=.35,color='#156B79',label='Target P')
    axes[0].set(xticks=[0,1],xticklabels=['Value 0','Value 4'],ylim=(0,.9),ylabel='Probability',title='Different sampling laws');axes[0].legend(fontsize=8)
    axes[1].bar([0,1,2],[3,3,2],color=['#156B79','#156B79','#A64732'])
    axes[1].set(xticks=[0,1,2],xticklabels=['Target\nmean','Ordinary\nIS','SNIS\n(one draw)'],ylim=(0,3.6),ylabel='Expected estimate',title='Finite-sample bias is explicit')
    save(fig,'publication-importance-laws')
    fig,ax=plt.subplots(figsize=(7,3.1))
    ax.bar([1,2,3,4],[.25]*4,color=['#156B79']*3+['#A64732'])
    ax.axhline(.25,color='#6B7780',linewidth=.6)
    ax.text(2.5,.34,'Each test rank has probability 1/4',ha='center')
    ax.set(xlabel='Test score rank among 3 calibration scores plus test',ylabel='Probability',xticks=[1,2,3,4],ylim=(0,.41),title='A finite calibration maximum covers 3/4, not 90%')
    ax.text(2.5,.29,'For 90% with n = 3, the valid threshold is +infinity.',ha='center',fontsize=9)
    save(fig,'publication-conformal-ranks')
    fig,ax=plt.subplots(figsize=(7,3.2))
    h=np.logspace(-8,-1,100);trunc=h*h;roundoff=2e-16/h
    ax.loglog(h,trunc,label='Illustrative truncation term proportional to h squared',color='#156B79')
    ax.loglog(h,roundoff,label='Illustrative rounding term proportional to u / h',color='#A64732')
    ax.loglog(h,trunc+roundoff,label='Sum of illustrative errors',color='#17364A',linewidth=2)
    ax.set(xlabel='Finite-difference step h',ylabel='Error model (arbitrary common scale)',title='Smaller steps eventually make a gradient check worse')
    ax.legend(fontsize=8);save(fig,'publication-gradient-step')


    fig,axes=plt.subplots(1,2,figsize=(7,3.3))
    left=np.linspace(-.5,-.001,100);right=np.linspace(0,.5,100);h=.5
    axes[0].plot(left,2+3*left+2*left**2,color='#156B79',label='True conditional mean')
    axes[0].plot(right,4+3*right+8*right**2,color='#156B79')
    axes[0].plot(left,2-2*h*h/6+(3-2*h)*left,'--',color='#A64732',label='Local linear fits, h=0.5')
    axes[0].plot(right,4-8*h*h/6+(3+8*h)*right,'--',color='#A64732')
    axes[0].scatter([0,0],[2,4],color='#156B79',s=25)
    axes[0].axvline(0,color='#6B7780',linewidth=.7)
    axes[0].set(xlabel='Running variable',ylabel='Conditional outcome mean',title='The boundary target is a limit',ylim=(.5,8.5))
    axes[0].legend(fontsize=7,loc='upper left')
    widths=np.linspace(.1,1,100)
    axes[1].plot(widths,2-widths**2,color='#A64732',label='Mean local-linear contrast')
    axes[1].axhline(2,color='#156B79',linestyle='--',label='True jump = 2')
    axes[1].set(xlabel='Bandwidth h',ylabel='Jump or projection contrast',title='Fixed bandwidth retains bias',ylim=(.8,2.15))
    axes[1].legend(fontsize=7,loc='lower left')
    save(fig,'publication-rd-bandwidth')
    fig,ax=plt.subplots(figsize=(7,3.3))
    times=np.array([-3,-2,-1,0])
    ax.plot(times,[2,4,6,8],color='#B7C7CD',label='Donor A')
    ax.plot(times,[4,6,8,10],color='#798E99',label='Donor B')
    ax.plot(times,[3,5,7,9],'o--',color='#156B79',label='Synthetic: half A + half B')
    ax.plot(times,[3,5,7,12],'s-',color='#A64732',label='Observed treated unit')
    ax.axvline(-.5,color='#6B7780',linestyle=':',linewidth=1)
    ax.annotate('',xy=(.15,12),xytext=(.15,9),arrowprops={'arrowstyle':'<->','color':'#17364A'})
    ax.text(.22,10.4,'Gap 3',fontsize=9)
    ax.set(xlabel='Time (last observation is after treatment)',ylabel='Outcome',title='Exact pre-fit does not validate the post-period counterfactual',xlim=(-3.1,.7),ylim=(1,14.5))
    ax.legend(fontsize=8,loc='upper left',ncol=2)
    save(fig,'publication-synthetic-control')

    fig,ax=plt.subplots(figsize=(7,3.0))
    steps=[19963,19971,19975,20004]
    labels=['Rank-local loss anomaly','Collective entry skew','MFU alert','First timeout']
    for y,(step,label) in enumerate(zip(steps,labels)):
        ax.scatter(step,3-y,color='#156B79',s=50)
        ax.text(step+1,3-y+.12,label,fontsize=9)
    ax.axvline(20000,color='#A64732',linestyle='--',linewidth=1,label='Scheduled step 20,000')
    ax.set(xlim=(19958,20025),ylim=(-.5,3.7),yticks=[],xlabel='First observed global step',title='Alerts need not mark the causal onset')
    ax.legend(loc='lower left',fontsize=8)
    save(fig,'publication-incident-timeline')
    fig,axes=plt.subplots(1,2,figsize=(7,3.1))
    x=np.arange(4);labels=['Base','SFT','Preference','RL']
    axes[0].plot(x,[82,91,87,68],'o-',color='#156B79')
    axes[1].plot(x,[8,5,6,18],'o-',color='#A64732')
    for ax in axes:
        ax.set(xticks=x,xticklabels=labels,xlabel='Fixed-harness checkpoint ladder')
        ax.tick_params(axis='x',labelsize=8)
    axes[0].set(ylabel='Tool-task success (%)',ylim=(60,100),title='Localize the stage comparison')
    axes[1].set(ylabel='Benign false refusal (%)',ylim=(0,22),title='Stage attribution is not causality')
    save(fig,'publication-checkpoint-ladder')
    fig,ax=plt.subplots(figsize=(7,3.1))
    weights=np.r_[np.ones(99),500.];limits=[1,2,5,10,20,50,100,500]
    ess=[np.minimum(weights,c).sum()**2/np.sum(np.minimum(weights,c)**2) for c in limits]
    ax.semilogx(limits,ess,'o-',color='#156B79')
    ax.set(xlabel='Importance-weight clipping threshold',ylabel='Kish weight ESS',ylim=(0,105),title='A better weight diagnostic can come with more estimator bias')
    ax.annotate('99 weights of 1; one weight of 500',xy=(15,65),fontsize=9)
    save(fig,'publication-weight-concentration')
    fig,ax=plt.subplots(figsize=(7,3.1))
    labels=['Raw @100','Authorized','Reranked @10','Packed context'];values=[96,93,88,72]
    ax.barh(labels[::-1],values[::-1],color=['#A64732','#156B79','#156B79','#156B79'])
    for y,v in enumerate(values[::-1]):ax.text(v+1,y,str(v)+'%',va='center',fontsize=9)
    ax.set(xlim=(0,105),xlabel='Same 100 gold queries retaining sufficient evidence (%)',title='The largest cumulative loss occurs during context packing')
    save(fig,'publication-rag-funnel')

if __name__=='__main__':main()
