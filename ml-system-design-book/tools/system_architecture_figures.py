"""Original vector diagrams for the product and frontier-system design chapters."""
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'ml-system-design-book/diagrams'
WORK=ROOT/'tmp/pdfs/system-architecture-figures'
SPECS={
'recommendation-loop':(
 [('events','User actions\\nwith exposure IDs'),('state','As-of features\\nand catalog state'),('retrieve','Candidate retrieval\\nplus eligibility'),('rank','Calibrated ranker\\nand cost features'),('slate','Slate constraints\\nand exploration'),('expose','Delivered exposure\\npropensity log'),('labels','Delayed outcomes\\nand audit samples'),('train','Versioned training\\nand evaluation')],
 [('events','state','event/availability time'),('state','retrieve','request context'),('retrieve','rank','candidate IDs'),('rank','slate','scores and costs'),('slate','expose','eligible decisions'),('expose','labels','join by exposure'),('labels','train','observed labels'),('train','retrieve','released versions','dashed')],
 'Retrieval, ranking and the observation policy form one learning loop; exposure identity makes delayed outcomes interpretable.'),
'search-and-sponsored':(
 [('query','Query and caller\\ncontext'),('organic','Organic retrieval\\nand ranking'),('sponsored','Ad eligibility\\nand bids'),('auction','Auction, pacing\\nand quality rules'),('blend','Explicit blending\\nand constraints'),('serve','Result page\\nand disclosures'),('observe','Exposure, clicks\\nand conversions')],
 [('query','organic','organic intent'),('query','sponsored','sponsor eligibility'),('sponsored','auction','eligible candidates'),('organic','blend','organic utility'),('auction','blend','ad outcomes'),('blend','serve','ordered results'),('serve','observe','attributed events')],
 'Organic utility and sponsored decisions meet at an explicit blending policy; they are evaluated through the delivered exposures.'),
'ads-feedback-state':(
 [('request','Eligible ad request'),('features','Point-in-time\\nfeatures and labels'),('predict','CTR/CVR estimates\\nand calibration'),('policy','Auction and pacing\\nwith budget state'),('reserve','Budget reservation\\nand billing identity'),('exposure','Exposure and action\\nledger'),('outcome','Delayed conversion\\nand attribution')],
 [('request','features','decision context'),('features','predict','available features'),('predict','policy','probabilities'),('policy','reserve','proposed action'),('reserve','exposure','committed delivery'),('exposure','outcome','stable event IDs'),('outcome','features','mature outcomes','dashed')],
 'Predicted probabilities drive an auction only through budget and delivery state; conversion feedback arrives later.'),
'fraud-decision-learning':(
 [('request','Authorization request\\nand immutable ID'),('state','Velocity and graph\\nstate as of decision'),('score','Risk estimates\\nand calibration'),('action','Approve / step-up /\\nreview / decline'),('intervene','Intervention ledger\\nand user outcome'),('labels','Delayed and selective\\nfraud evidence'),('audit','Independent audit\\nand review allocation'),('learn','Policy evaluation\\nand retraining')],
 [('request','state','event context'),('state','score','available evidence'),('score','action','cost-aware decision'),('action','intervene','idempotent action'),('intervene','labels','what becomes observed'),('labels','learn','mature joins'),('audit','learn','selection-aware evidence'),('learn','score','validated version','dashed')],
 'The intervention changes which outcomes become observable. Audit sampling and delayed-label joins are part of the design.'),
'vector-index-manifest':(
 [('docs','Documents and\\ndeletions'),('encode','Document encoder\\nversion'),('build','Base and delta\\nindex segments'),('validate','Recall, deletion\\nand compatibility tests'),('manifest','Atomic serving\\nmanifest'),('query','Query encoder\\nmatching version'),('search','Version-pinned\\nsearch request'),('rerank','Reranking and\\nresult identities')],
 [('docs','encode','authorized content'),('encode','build','versioned vectors'),('build','validate','candidate index'),('validate','manifest','passed gates'),('manifest','query','compatible encoder'),('query','search','query vector'),('manifest','search','pinned segments'),('search','rerank','candidate IDs')],
 'A serving manifest binds encoder and index versions. Recall tests and deletion semantics precede an atomic release.'),
'graph-time-boundary':(
 [('events','Timestamped entities\\nand relationships'),('resolve','Entity resolution\\nand corrections'),('snapshot','As-of graph view\\nwith provenance'),('features','Bounded neighborhood\\nfeatures or embeddings'),('decision','Online decision\\nand action identity'),('labels','Later labels and\\nobservability state'),('train','Temporal training\\nand evaluation split')],
 [('events','resolve','source records'),('resolve','snapshot','versioned edges'),('snapshot','features','decision-time graph'),('features','decision','bounded features'),('decision','labels','joinable action'),('labels','train','eligible evidence'),('snapshot','train','historical graph view')],
 'Graph structure and labels have availability times. Training and online features must respect the same information boundary.'),
'forecast-to-commitment':(
 [('signals','Inventory, demand\\nand network state'),('forecast','Predictive distribution\\nfor the chosen horizon'),('calibrate','Calibration by region\\nand operational slice'),('optimize','Capacity and cost\\nconstrained optimization'),('reserve','Inventory / capacity\\nreservation'),('promise','Committed promise\\nor fallback'),('outcomes','Fulfillment outcomes\\nand delayed labels')],
 [('signals','forecast','available signals'),('forecast','calibrate','uncertain outcomes'),('calibrate','optimize','calibrated risks'),('signals','optimize','resource constraints'),('optimize','reserve','proposed commitment'),('reserve','promise','confirmed state'),('promise','outcomes','attributed decision'),('outcomes','forecast','mature feedback','dashed')],
 'A forecast becomes a customer commitment through resource constraints and a state reservation, not through a point prediction alone.'),
'federated-round-contract':(
 [('select','Round specification\\nand participant policy'),('clients','Client-local data\\nand training'),('updates','Bounded update\\nformat and validation'),('aggregate','Secure aggregation\\nunder its threat model'),('privacy','Configured privacy\\naccounting / noise'),('server','Server optimizer\\nand model version'),('evaluate','Slice evaluation\\nand release policy')],
 [('select','clients','version and task'),('clients','updates','local update'),('updates','aggregate','eligible contributions'),('aggregate','privacy','aggregate only'),('privacy','server','accounted update'),('server','evaluate','candidate model'),('evaluate','select','next released version','dashed')],
 'Federation, secure aggregation and differential privacy have separate contracts; the round records participation, update and release state.'),
'rag-evidence-pipeline':(
 [('sources','Versioned documents\\nand authorization state'),('ingest','Parsing, chunking\\nand stable source IDs'),('index','Encoder / index\\nmanifest'),('request','Question and caller\\nauthorization context'),('retrieve','Authorized retrieval\\nand evidence ranking'),('pack','Context packing\\nwith source versions'),('generate','Generation using\\nselected evidence'),('verify','Citation resolution\\nand delivered answer')],
 [('sources','ingest','content plus ACLs'),('ingest','index','traceable chunks'),('index','retrieve','pinned corpus view'),('request','retrieve','caller scope'),('retrieve','pack','eligible evidence'),('pack','generate','bounded context'),('generate','verify','claims and source IDs')],
 'Trace gold evidence through corpus, authorization, retrieval, packing, generation and citation resolution to localize a quality incident.'),
'inference-admission-kv':(
 [('request','Tokenized request\\nand tenant identity'),('admit','SLO and KV\\nreservation policy'),('prefill','Chunked prefill\\nqueue'),('kv','Versioned KV blocks\\nand ownership'),('decode','Fair decode\\nscheduling'),('stream','Token stream\\nand cancellation'),('metrics','Per-tenant TTFT,\\nTPOT and completions')],
 [('request','admit','declared work'),('admit','prefill','accepted request'),('prefill','kv','initialized state'),('kv','decode','owned live cache'),('decode','stream','generated tokens'),('stream','metrics','useful outcomes'),('stream','admit','release on completion / cancel','dashed')],
 'Admission reserves state before scheduling work. Completion and cancellation return ownership while latency is measured by workload and tenant.'),
'pretraining-artifact-flow':(
 [('raw','Untrusted raw data\\nand provenance'),('approved','Approved immutable\\ntraining mixture'),('loader','Sample / packing\\nand restart position'),('mesh','Model, optimizer\\nand process-group mesh'),('checkpoint','Consistent checkpoint\\nand recovery transaction'),('eval','Held-out quality\\nand integrity checks'),('release','Versioned candidate\\nrelease bundle')],
 [('raw','approved','curation and policy'),('approved','loader','dataset manifest'),('loader','mesh','ordered training work'),('mesh','checkpoint','coherent step state'),('checkpoint','eval','candidate checkpoint'),('eval','release','passed gates'),('checkpoint','loader','resume position','dashed')],
 'A training run binds data order, optimizer state and distributed ownership; recovery and evaluation consume consistent artifacts.'),
'posttraining-closed-loop':(
 [('tasks','Versioned tasks, tools\\nand environment suite'),('snapshot','Frozen rollout\\npolicy snapshot'),('rollout','Trajectories and\\nexecution evidence'),('grade','Independent graders\\nand reward definitions'),('learn','Policy update with\\nreference / KL contract'),('candidate','Candidate checkpoint\\nand training provenance'),('eval','Hidden behavioral evals\\nand deployment metrics')],
 [('tasks','snapshot','eligible tasks'),('snapshot','rollout','behavior version'),('rollout','grade','actions and outcomes'),('grade','learn','defined learning signal'),('learn','candidate','updated policy'),('candidate','eval','independent assessment'),('candidate','snapshot','next explicit snapshot','dashed')],
 'Training reward, behavior-policy versions and independent behavioral evaluation serve different purposes in the post-training loop.'),
'agent-authority-boundary':(
 [('observe','Untrusted documents\\nand tool observations'),('plan','Model-generated\\nplan / proposed action'),('intent','Structured intent\\nwith immutable ID'),('authorize','Caller authority and\\npolicy decision'),('execute','Isolated tool worker\\nand bounded capability'),('ledger','Durable action ledger\\nand recovery state'),('result','Validated result\\nfor the next step')],
 [('observe','plan','data, not authority'),('plan','intent','proposed action'),('intent','authorize','requested capability'),('authorize','execute','permitted action only'),('execute','ledger','commit / failure state'),('ledger','result','recoverable outcome'),('result','observe','next observation','dashed')],
 'The model proposes an action; an external authorization boundary controls execution and a durable ledger supports recovery.'),
'robot-control-learning':(
 [('sensor','Sensors, timestamps\\nand calibration'),('perception','Perception and state\\nwith latency budget'),('proposal','Learned policy\\nproposal'),('safety','Real-time controller\\nand safety constraints'),('actuator','Actuation and\\nphysical environment'),('trace','Versioned trajectories\\nand outcomes'),('learn','Offline / simulated\\nlearning and validation')],
 [('sensor','perception','synchronized inputs'),('perception','proposal','bounded-age state'),('proposal','safety','proposed command'),('safety','actuator','admissible control'),('actuator','trace','observed consequences'),('trace','learn','recorded experience'),('learn','proposal','validated policy release','dashed')],
 'Learning and validation improve a policy while a bounded real-time control path governs physical actuation.'),
'evaluation-release-gates':(
 [('bundle','Immutable candidate\\nmodel + serving bundle'),('gates','Hard behavioral, safety\\nand contract gates'),('paired','Paired quality and\\nworkload-slice evidence'),('frontier','Cost / latency / quality\\nrelease decision'),('canary','Shadow, canary\\nand rollout stages'),('observe','Production guardrails\\nand regression capture'),('rollback','Known-good bundle\\nand rollback state')],
 [('bundle','gates','exact artifact'),('gates','paired','eligible candidate'),('paired','frontier','uncertainty and utility'),('frontier','canary','approved configuration'),('canary','observe','controlled exposure'),('observe','rollback','triggered mitigation'),('rollback','canary','coherent recovery','dashed')],
 'Hard gates precede utility comparisons, and release decisions bind the evaluated model to its actual serving configuration.'),
'experiment-assignment-unit':(
 [('question','Estimand, eligibility\\nand interference model'),('assign','Recorded unit-level\\nrandomization'),('policy','Versioned treatment\\nand carryover rule'),('measure','Outcome windows\\nand observation state'),('estimate','Design-respecting\\nestimate and uncertainty'),('decision','Guardrails, utility\\nand launch decision')],
 [('question','assign','unit and schedule'),('assign','policy','assignment identity'),('policy','measure','exposure / washout'),('measure','estimate','eligible outcomes'),('estimate','decision','effect and uncertainty')],
 'The randomized unit and observation window determine the analysis. More logged requests do not create more independent assignments.'),
}


def main():
    OUT.mkdir(exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    for name,(nodes,edges,caption) in SPECS.items():
        lines=['digraph G {', 'graph [layout=neato, bgcolor="white", pad="0.14", splines=true, overlap=false];',
               'node [shape=box, style="rounded,filled", fillcolor="#EDF4F5", color="#7B969F", fontname="DejaVu Sans", fontsize=10, width=1.6, height=0.55, margin="0.10,0.07"];',
               'edge [color="#617A85", fontcolor="#334F5C", fontname="DejaVu Sans", fontsize=8, arrowsize=0.65];']
        for index,(key,label) in enumerate(nodes):
            x=80+165*(index%3);y=250-105*(index//3)
            lines.append(f'{key} [label="{label}", pos="{x},{y}!", pin=true];')
        for edge in edges:
            a,b,label,*style=edge
            attributes='penwidth=1.0'
            if style:attributes+=', style=dashed, constraint=false'
            lines.append(f'{a} -> {b} [{attributes}];')
        lines.append('}')
        dot=WORK/(name+'.dot');dot.write_text('\n'.join(lines)+'\n')
        subprocess.run(['neato','-n2','-Tpdf',str(dot),'-o',str(OUT/('architecture-'+name+'.pdf'))],check=True)
    print(f'{len(SPECS)} original vector system diagrams rendered')

if __name__=='__main__':main()
