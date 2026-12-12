#!/usr/bin/env python3
"""Refresh the real-workload cells in place, preserving other notebook sections."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]


def cell(kind,source):
    source=source.strip()+'\n'
    result=dict(cell_type=kind,id=hashlib.sha256(source.encode()).hexdigest()[:12],
                metadata={'mimir_real_benchmark':True},source=source.splitlines(True))
    if kind=='code':result.update(execution_count=None,outputs=[])
    return result

DOCUMENTATION=r"""
## Usage réel : neuf optimiseurs et sept pertes

Ce tableau compare Mímir, PyTorch, TensorFlow/Keras et JAX sur le même MLP `784 → 128 → ReLU → 10` FP32. Les poids persistent entre les mises à jour. `REAL_SWEEP='full'` croise **9 optimiseurs × 7 pertes = 63 paires par batch**, puis les configurations de planner et les essais indépendants. `coverage` réduit à 15 paires : chaque optimiseur avec MSE, puis Adam avec chaque autre perte. Ce mode sert à vérifier la couverture fonctionnelle ; il ne remplace pas le factoriel complet. `quick` réduit les données et le travail, indépendamment de ce choix.

| Optimiseurs | Pertes et paramètres communs |
|---|---|
| `sgd`, `adam`, `adamw`, `lion`, `adafactor`, `radam`, `nadam`, `rmsprop`, `lamb` | `mse`, `mae`, `huber` (`huber_delta=1`), `charbonnier` (`charbonnier_eps=.001`), `gaussian_nll` (`gaussian_nll_sigma=1`), `bce`, `ce` |

- **Même problème par cas** : mêmes poids initiaux, images, labels one-hot, batches cycliques, nombre d'updates et évaluations. BCE ajoute une sigmoid finale dans tous les moteurs et compare des probabilités. CE utilise les logits et une moyenne sur les exemples ; les autres pertes utilisent une moyenne sur les éléments. La CE mesure ici les dix classes de MNIST : elle vérifie la même opération mathématique que la CE de tokens, sans prétendre benchmarker VAEText complet. Les valeurs brutes de pertes différentes ne sont pas comparées entre elles.
- **Optimisation comparable** : les mêmes équations et paramètres sont appliqués par les opérations natives de chaque backend, avec autodiff pour les concurrents. Les variantes explicites nécessaires à cette équivalence sont indiquées dans `mode` ; ce test ne mesure pas systématiquement l'optimiseur fourni par défaut par chaque bibliothèque. Chaque bloc d'optimisation regroupe les poids et le biais d'une couche Linear, notamment pour LAMB et Adafactor. Le chemin Adafactor suit le second moment non factorisé du moteur Mímir, avec clipping RMS, échelle des paramètres et pas relatif activé explicitement. Les paramètres communs (`beta1`, `beta2`, epsilon, RMSprop, Adafactor) sont déclarés dans `REAL_OPTIMIZER_PARAMETERS`. Les taux communs et décroissances sont visibles dans `REAL_OPTIMIZERS`, et conservés dans le protocole ; ce sont des réglages fixes, pas des taux optimaux pour chaque perte.
- **API et placement réels** : Mímir emploie `Model.trainStep` et `forwardPass`, avec son planner et son routeur natifs. CE passe par les API publiques forward, text-cross-entropy, backward et optimizer, car `trainStep` pixel ne prend pas CE en charge. PyTorch utilise son modèle/autograd, TensorFlow `GradientTape`/`tf.function`, JAX `jit(value_and_grad)`. Le temps chaud comprend préparation du batch, transferts, forward, loss, backward, update et synchronisation. Les compteurs et la trace Mímir montrent les routes observées, y compris les routes CPU autorisées par le planner.
- **Vérification avant chronométrage** : prédictions, perte et sondes des paramètres comparées à NumPy float64 ; huit updates consécutifs sur un batch commun vérifient les états des optimiseurs. Ces huit pas couvrent aussi le démarrage de la rectification RAdam. Les états et poids sont réinitialisés avant l'entraînement chronométré. Initialisation, allocation, premier pas et compilation sont exportés séparément.
- **Qualité distincte de la vitesse** : `REAL_MIN_TEST_ACCURACY` reste obligatoire pour classer un cas. Une paire peut être numériquement correcte et converger trop lentement avec ce budget ; elle reste visible comme `quality_failed` avec ses temps mesurés, sans être comptée comme une mesure de vitesse nulle. Augmenter le budget ou ajuster les taux communs constitue un nouveau protocole à documenter. L'entraînement termine toujours le même nombre d'updates, même après avoir atteint la précision cible.
- MNIST est téléchargé et vérifié par SHA256. Le train officiel est mélangé une fois ; le test officiel est séparé entre validation `[0:2000]` et test final `[2000:]`. `quick` prend des sous-ensembles et sert au contrôle fonctionnel. Pas d'augmentation.
- **Contraintes identiques** : un seul accélérateur, mêmes threads et affinité CPU, même plafond RSS+swap cumulé du processus et de ses workers, même délai par essai. Les processus sont isolés et lancés dans un ordre aléatoire. Le watchdog échantillonne à 50 ms : les pointes plus courtes peuvent lui échapper et les pages partagées peuvent être comptées plusieurs fois. Aucun quota artificiel de VRAM/HBM ; la RSS ne les mesure pas.
- **Rapports par cas** : débit d'entraînement avec validation périodique incluse, débit d'inférence, p50/p95/IQR, latences froides, temps processus total, RSS maximale, précision/MSE et temps observé pour atteindre la cible. `optimizer-loss-coverage.csv` montre les paires et essais réussis ; les graphiques sont séparés par perte. `real-pair-leaderboard.csv` compare aussi chaque paire séparément : un échec sur MAE ne masque pas un classement valide sur CE. Tous les cas, configurations et essais doivent réussir pour classer un framework globalement ; il faut deux concurrents complets. Les erreurs, OOM, délais et qualité insuffisante restent visibles et non classés.

La note de débit est la moyenne géométrique des ratios au meilleur, à poids égaux entre entraînement, inférence et cas ; elle est indépendante des microbenchmarks. `lifecycle_score_100` compare séparément temps processus total et pic RSS. Des écarts proches de l'IQR ne démontrent pas une différence statistiquement significative. La sonde d'allocation remplit et synchronise 16 Mio ; les caches d'allocation peuvent intervenir, JAX inclut le staging hôte. Les allocations accélérateur différées de Mímir sont incluses dans le premier pas. Le delta RSS de la sonde peut être nul ou négatif.

Le facteur `CONFIGURATION_PROFILE='recommended'` multiplie les 63 paires ; la cellule suivante affiche le nombre total de processus avant les essais. L'option `full` de ce profil de configuration balaie tous les réglages discrets et peut être très longue. Les résultats validés sont reprenables dans le même dossier ; l'installation des dépendances et le build restent hors des essais. Une session Colab ne fournit pas nécessairement CPU, GPU et TPU ensemble.
"""

CONFIG=r"""
# Real workload: independent from the microbenchmark score.
RUN_REAL_BENCH=True
CONFIGURATION_PROFILE='recommended'  # curated controls incl. CPU ISA and Vulkan staging | full (all combinations)
REAL_PROFILE=PROFILE  # quick = smoke on real data; standard = full MNIST split
REAL_TRIALS=2 if REAL_PROFILE=='standard' else 1
REAL_BATCHES=[32,128,512] if REAL_PROFILE=='standard' else [64]
REAL_HIDDEN=128
REAL_STEPS=400 if REAL_PROFILE=='standard' else 80
REAL_EVAL_EVERY=50 if REAL_PROFILE=='standard' else 40
# Full = all 9 x 7 pairs per batch. Coverage = 15 functional smoke pairs.
REAL_SWEEP='full'  # full | coverage; independent of quick/standard dataset size
REAL_OPTIMIZERS={
    'sgd':dict(lr=.2,weight_decay=0.),
    'adam':dict(lr=.001,weight_decay=0.),
    'adamw':dict(lr=.001,weight_decay=.01),
    'lion':dict(lr=.0001,weight_decay=.01),
    'adafactor':dict(lr=.001,weight_decay=0.),
    'radam':dict(lr=.001,weight_decay=0.),
    'nadam':dict(lr=.001,weight_decay=0.),
    # Stabilize tiny-gradient updates in the FP32/FP64 stateful check. The
    # same epsilon is used by every framework; validation stays unchanged.
    'rmsprop':dict(lr=.001,weight_decay=0.,eps=1e-5),
    'lamb':dict(lr=.001,weight_decay=.01),
}
REAL_RECON_LOSSES=['mse','mae','huber','charbonnier','gaussian_nll','bce','ce']
REAL_OPTIMIZER_PARAMETERS=dict(beta1=.9,beta2=.999,eps=1e-8,rmsprop_alpha=.99,
    adafactor_clip_threshold=1.,adafactor_decay_rate=-.8,adafactor_eps2=.001,
    adafactor_beta1=0.,adafactor_scale_parameter=True,adafactor_relative_step=True)
REAL_LOSS_PARAMETERS=dict(huber_delta=1.,charbonnier_eps=.001,gaussian_nll_sigma=1.)
REAL_VERIFICATION_STEPS=8  # repeated common batch; stateful numerical checks before reset
REAL_TARGET_ACCURACY=.85
REAL_MIN_TEST_ACCURACY=.75 if REAL_PROFILE=='standard' else .4  # convergence gate, separate from numerical validation
REAL_PROCESS_TIMEOUT_S=600 if BACKEND=='tpu' else 300
# Architecture inference covers eight registry families with the selected configuration profile.
# Keep it opt-in: the full matrix can launch very large numbers of isolated processes.
RUN_ARCHITECTURE_BENCH=False
ARCHITECTURE_ITERATIONS=30 if REAL_PROFILE=='standard' else 12
ARCHITECTURE_WARMUP=5 if REAL_PROFILE=='standard' else 3
ARCHITECTURE_TRIALS=5 if REAL_PROFILE=='standard' else 3
ARCHITECTURE_RUN_DIR=None  # optional persistent path to resume across notebook sessions
# Leave RAM for the notebook/build; apply the same limit to all frameworks.
_host_meminfo=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
_available_mib=int(_host_meminfo['MemAvailable'].split()[0])/1024
REAL_HOST_MEMORY_MIB=max(512,min(12288,int(_available_mib*.65)))  # monitored sum RSS+swap across process and its workers
REAL_MIMIR_OPTIONS=dict(planner_mode='cost',fusion=True,fusion_train=True,
    buffer_reuse=True,device_residency=True,allow_cpu_fallback=True)
assert REAL_PROFILE in {'quick','standard'} and REAL_TRIALS>=1
assert ARCHITECTURE_ITERATIONS>=5 and ARCHITECTURE_WARMUP>=1
assert ARCHITECTURE_TRIALS>=3
assert all(isinstance(b,int) and b>0 for b in REAL_BATCHES) and len(set(REAL_BATCHES))==len(REAL_BATCHES)
assert REAL_STEPS>0 and REAL_EVAL_EVERY>0 and REAL_HIDDEN>0
assert 0<=REAL_MIN_TEST_ACCURACY<=1 and 0<=REAL_TARGET_ACCURACY<=1
assert REAL_PROCESS_TIMEOUT_S>0 and REAL_HOST_MEMORY_MIB>0
assert REAL_SWEEP in {'full','coverage'} and REAL_VERIFICATION_STEPS>=8
assert REAL_OPTIMIZERS and set(REAL_OPTIMIZERS)<=set(['sgd','adam','adamw','lion','adafactor','radam','nadam','rmsprop','lamb'])
assert REAL_RECON_LOSSES and len(set(REAL_RECON_LOSSES))==len(REAL_RECON_LOSSES)
assert set(REAL_RECON_LOSSES)<=set(['mse','mae','huber','charbonnier','gaussian_nll','bce','ce'])
assert all(value>0 for value in REAL_LOSS_PARAMETERS.values())
assert all(o['lr']>0 and o['weight_decay']>=0 for o in REAL_OPTIMIZERS.values())
"""

PREPARE=r"""
if RUN_REAL_BENCH:
    import importlib.util
    real_source=REPO/'scripts/python/benchmarks'
    real_native_source=REPO/'scripts/cpp/benchmarks'
    required_real=['colab_real_suite.py','colab_real_worker.py','colab_real_model.cpp','colab_real_math.py',
                   'colab_architecture_suite.py','colab_architecture_worker.py','colab_gpu_policy.py']
    missing_real=[name for name in required_real
                  if not ((real_native_source if name.endswith('.cpp') else real_source)/name).is_file()]
    if missing_real:
        raise RuntimeError('Ancien instantane Mimir : '+str(missing_real)+'. Recharger la version actuelle du notebook puis relancer depuis la premiere cellule (configuration et extraction des sources comprises).')
    spec=importlib.util.spec_from_file_location('mimir_colab_real_suite',real_source/'colab_real_suite.py')
    REAL_SUITE=importlib.util.module_from_spec(spec);spec.loader.exec_module(REAL_SUITE)
    REAL_DIR=RUN_DIR/('real-workload-'+datetime.now(timezone.utc).strftime('%H%M%S')+'-'+os.urandom(3).hex());REAL_DIR.mkdir(exist_ok=False)
    REAL_DATA=REAL_DIR/'data'
    REAL_DATA_MANIFEST=REAL_SUITE.prepare_data(REAL_DATA,[REAL_HIDDEN],SEED,
        quick=REAL_PROFILE=='quick',archive=Path('/content/mimir-bench-cache/mnist.npz'))
    sizes=[REAL_HIDDEN*784,REAL_HIDDEN,10*REAL_HIDDEN,10]
    probe_indices=[];offset=0
    for size in sizes:
        probe_indices.extend((offset+np.unique(np.linspace(0,size-1,min(32,size),dtype=int))).tolist());offset+=size
    REAL_PAIRS=[(optimizer,recon_loss) for optimizer in REAL_OPTIMIZERS for recon_loss in REAL_RECON_LOSSES
        if REAL_SWEEP=='full' or recon_loss=='mse' or optimizer=='adam']
    if not REAL_PAIRS:raise ValueError('Aucune paire optimiseur/perte retenue')
    REAL_CASES=[dict(case=f'mnist-mlp-{REAL_HIDDEN}-batch-{batch}-{optimizer}-{recon_loss}',
        optimizer=optimizer,recon_loss=recon_loss,**REAL_LOSS_PARAMETERS,
        **dict(REAL_OPTIMIZER_PARAMETERS,**REAL_OPTIMIZERS[optimizer]),backend=BACKEND,
        data_dir=str(REAL_DATA),mimir_version=(REPO/'VERSION').read_text().strip(),hidden=REAL_HIDDEN,
        batch=batch,steps=REAL_STEPS,verification_steps=REAL_VERIFICATION_STEPS,
        eval_every=REAL_EVAL_EVERY,target_accuracy=REAL_TARGET_ACCURACY,probe_indices=probe_indices,mimir=REAL_MIMIR_OPTIONS,
        train_examples=(REAL_DATA/'train.labels.u8').stat().st_size,
        test_examples=(REAL_DATA/'test.labels.u8').stat().st_size)
        for batch in REAL_BATCHES for optimizer,recon_loss in REAL_PAIRS]
    # Add a native public-Model driver to the existing deferred CMake hook.
    real_hook='\nfunction(mimir_colab_add_real_benchmark)\n  if(TARGET mimir_core AND NOT TARGET mimir_colab_real)\n    add_executable(mimir_colab_real "${CMAKE_SOURCE_DIR}/scripts/cpp/benchmarks/colab_real_model.cpp")\n    target_compile_features(mimir_colab_real PRIVATE cxx_std_17)\n    target_link_libraries(mimir_colab_real PRIVATE mimir_core)\n    set_target_properties(mimir_colab_real PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")\n  endif()\nendfunction()\ncmake_language(DEFER CALL mimir_colab_add_real_benchmark)\n'
    original_hook=INJECT.read_text()
    if 'function(mimir_colab_add_real_benchmark)' not in original_hook:INJECT.write_text(original_hook+real_hook)
    run(CMAKE_ARGS+['-DCMAKE_PROJECT_INCLUDE='+str(INJECT)])
    run(['cmake','--build',BUILD,'-j',JOBS,'--target','mimir_colab_real'],timeout=2400)
    REAL_BINARY=BUILD/'bin/mimir_colab_real'
    REAL_WORKER=REAL_DIR/'sources/colab_real_worker.py'
    provenance=dict(launcher_sha256=REAL_SUITE.sha256(REPO/'run_mimir.sh'),profile=REAL_PROFILE,trials=REAL_TRIALS,cases=REAL_CASES,
        process_timeout_s=REAL_PROCESS_TIMEOUT_S,host_rss_plus_swap_limit_mib=REAL_HOST_MEMORY_MIB,
        min_test_accuracy=REAL_MIN_TEST_ACCURACY,cpu_affinity=CPU_AFFINITY,threads=THREADS,
        seed=SEED,dataset=REAL_DATA_MANIFEST,source_snapshot_sha256=globals().get('SOURCE_SHA256'),
        sources={p.name:REAL_SUITE.sha256(p) for source_dir in (real_source,real_native_source)
                 for pattern in ('colab_real_*','colab_architecture_*')
                 for p in source_dir.glob(pattern) if p.is_file()},
        contract='persistent weights; public model/autograd APIs; common explicit optimizer equations; synchronized forward/loss/backward/update; fixed validation schedule; held-out inference',
        training_sweep=dict(mode=REAL_SWEEP,optimizers=REAL_OPTIMIZERS,recon_losses=REAL_RECON_LOSSES,
            optimizer_parameters=REAL_OPTIMIZER_PARAMETERS,loss_parameters=REAL_LOSS_PARAMETERS,pairs=REAL_PAIRS,verification_steps=REAL_VERIFICATION_STEPS,
            output_activation='sigmoid for bce; logits otherwise',
            reduction='mean over batch*10 except categorical ce mean over batch',
            optimizer_blocks='per Linear layer: weights and bias concatenated; shared by every adapter'),
        fp32=True,tf32=False,mimir_options=REAL_MIMIR_OPTIONS,cmake_args=list(map(str,CMAKE_ARGS)),
        mimir_layers='production planner; native loss and optimizer routing; CE uses public forward/loss/backward/optimizer APIs; see counters and diagnostic audit',
        gpu_memory_limit='physical capacity only; no artificial VRAM/HBM cap',memory_poll_s=.05)
    provenance['sources']['colab_gpu_policy.py']=REAL_SUITE.sha256(real_source/'colab_gpu_policy.py')
    (REAL_DIR/'protocol.json').write_text(json.dumps(provenance,indent=2))
    (REAL_DIR/'sources').mkdir(exist_ok=True)
    for source_dir in (real_source,real_native_source):
        for pattern in ('colab_real_*','colab_architecture_*'):
            for p in source_dir.glob(pattern):
                if p.is_file():shutil.copy2(p,REAL_DIR/'sources'/p.name)
    shutil.copy2(real_source/'colab_gpu_policy.py',REAL_DIR/'sources/colab_gpu_policy.py')
    print('Paires optimiseur/perte :',len(REAL_PAIRS),'par batch ; balayage',REAL_SWEEP)
    print('Usage reel :',len(REAL_CASES),'cas,',REAL_TRIALS,'essais,',REAL_STEPS,'updates/cas ;',REAL_DIR)
"""

MATRIX=r"""
if RUN_REAL_BENCH:
    matrix_path=REPO/'scripts/python/benchmarks/colab_config_matrix.py'
    if not matrix_path.is_file():raise RuntimeError('Instantané incomplet : colab_config_matrix.py absent')
    matrix_spec=importlib.util.spec_from_file_location('mimir_colab_config_matrix',matrix_path)
    CONFIG_MATRIX=importlib.util.module_from_spec(matrix_spec);matrix_spec.loader.exec_module(CONFIG_MATRIX)
    REAL_BASE_CASES=list(REAL_CASES)
    CONFIGURATIONS=list(CONFIG_MATRIX.select(CONFIGURATION_PROFILE,MIMIR_GPU_RUNTIMES if BACKEND=='cuda' else []))
    REAL_CASES=[]
    for configuration in CONFIGURATIONS:
        for base_case in REAL_BASE_CASES:
            case=dict(base_case)
            case['configuration_id']=configuration['configuration_id']
            case['case']=base_case['case']+'-cfg-'+configuration['configuration_id']
            case['mimir']=dict(base_case.get('mimir',{}),**configuration['mimir_options'])
            case['mimir_environment']=dict(configuration['environment'])
            case['mimir_environment']['MIMIR_PLANNER_JSON']=str(REAL_DIR/'planner-dumps'/(case['case']+'.json'))
            REAL_CASES.append(case)
    (REAL_DIR/'planner-dumps').mkdir(exist_ok=True)
    provenance['cases']=REAL_CASES
    provenance['sources'][matrix_path.name]=REAL_SUITE.sha256(matrix_path)
    provenance['configuration_sweep']=dict(mode=CONFIGURATION_PROFILE,
        discrete_settings=['GPU runtime enablement','planner enable/mode','buffer reuse','inference fusion',
            'training fusion','runtime autotune','cost model','planner dump','device residency','OpenMP wait policy'],
        configurations=len(CONFIGURATIONS),validated_gpu_runtimes=list(MIMIR_GPU_RUNTIMES if BACKEND=='cuda' else []),
        comparison_frameworks=FRAMEWORKS,architecture='MNIST MLP (shared existing workload)',
        resume_completed_trials=True,
        estimated_processes=len(REAL_CASES)*len(FRAMEWORKS)*REAL_TRIALS)
    (REAL_DIR/'protocol.json').write_text(json.dumps(provenance,indent=2))
    shutil.copy2(matrix_path,REAL_DIR/'sources'/matrix_path.name)
    print('Matrice',CONFIGURATION_PROFILE+':',len(CONFIGURATIONS),'configurations x',
        len(REAL_BASE_CASES),'cas x',len(FRAMEWORKS),'frameworks x',REAL_TRIALS,
        'essai(s) =',provenance['configuration_sweep']['estimated_processes'],'processus.')
    if CONFIGURATION_PROFILE=='recommended':
        full_count=CONFIG_MATRIX.configuration_count(MIMIR_GPU_RUNTIMES if BACKEND=='cuda' else [])
        print('Option full:',full_count,'configurations (factoriel exhaustif; peut demander plusieurs dizaines de milliers de processus).')
    print('Le balayage est reprenable : les résultats terminés et validés sont conservés dans',REAL_DIR)
"""

MEASURE=r"""
if RUN_REAL_BENCH:
    if not VALIDATED:raise RuntimeError('Validation Mimir requise avant les essais reels')
    REAL_RECORDS=REAL_SUITE.run_suite(REAL_DIR,REAL_CASES,FRAMEWORKS,PYTHONS,REAL_BINARY,REAL_WORKER,
        RUNTIME_ENV,CPU_AFFINITY,REAL_TRIALS,REAL_PROCESS_TIMEOUT_S,REAL_HOST_MEMORY_MIB,
        REAL_MIN_TEST_ACCURACY,SEED,INSTALL_ERRORS)
    source_paths={p.name:p for source_dir in (real_source,real_native_source)
                  for pattern in ('colab_real_*','colab_architecture_*')
                  for p in source_dir.glob(pattern) if p.is_file()}
    # Include helpers registered by later cells, such as colab_config_matrix.py.
    source_paths.update({name:(real_native_source if name.endswith('.cpp') else real_source)/name
                         for name in provenance['sources']})
    current_sources={name:REAL_SUITE.sha256(path) for name,path in source_paths.items() if path.is_file()}
    missing_sources=sorted(set(provenance['sources'])-set(current_sources))
    added_sources=sorted(set(current_sources)-set(provenance['sources']))
    changed_sources=sorted(name for name in set(provenance['sources'])&set(current_sources)
                           if provenance['sources'][name]!=current_sources[name])
    assert provenance['sources']==current_sources, ('Sources du benchmark modifiees pendant les essais : '
        f'manquantes={missing_sources}, ajoutees={added_sources}, modifiees={changed_sources}')
    assert REAL_DATA_MANIFEST['files']=={p.name:REAL_SUITE.sha256(p) for p in sorted(REAL_DATA.iterdir()) if p.suffix in {'.u8','.f32'}}, 'Donnees modifiees pendant les essais'
"""

REPORT=r"""
if RUN_REAL_BENCH:
    REAL_DETAIL,REAL_BOARD=REAL_SUITE.summarize(REAL_RECORDS,REAL_CASES,FRAMEWORKS,REAL_TRIALS)
    pair_boards=[]
    for optimizer,recon_loss in REAL_PAIRS:
        pair_cases=[case for case in REAL_CASES if case['optimizer']==optimizer and case['recon_loss']==recon_loss]
        pair_ids={case['case'] for case in pair_cases}
        _,pair_board=REAL_SUITE.summarize([record for record in REAL_RECORDS if record['case'] in pair_ids],
            pair_cases,FRAMEWORKS,REAL_TRIALS)
        pair_boards.append(pair_board.assign(optimizer=optimizer,recon_loss=recon_loss))
    REAL_PAIR_BOARD=pd.concat(pair_boards,ignore_index=True)
    display(REAL_PAIR_BOARD[['optimizer','recon_loss','rank','framework','coverage','score_100','status']])
    REAL_PAIR_BOARD.to_csv(REAL_DIR/'real-pair-leaderboard.csv',index=False)
    # Keep diagnostic controls (in particular scalar ISA) out of a single
    # configuration's performance claim. Preserve strict coverage per group.
    configuration_boards=[]
    for configuration in CONFIGURATIONS:
        cid=configuration['configuration_id']
        cases=[case for case in REAL_CASES if case.get('configuration_id')==cid]
        ids={case['case'] for case in cases}
        _,board=REAL_SUITE.summarize([record for record in REAL_RECORDS if record['case'] in ids],
                                   cases,FRAMEWORKS,REAL_TRIALS)
        configuration_boards.append(board.assign(configuration_id=cid,
            configuration=json.dumps(configuration['mimir_options'],sort_keys=True),
            cpu_isa=configuration['environment'].get('MIMIR_CPU_ISA','auto'),
            omp_wait_policy=configuration['environment'].get('OMP_WAIT_POLICY','passive')))
    REAL_CONFIGURATION_BOARD=pd.concat(configuration_boards,ignore_index=True)
    display(REAL_CONFIGURATION_BOARD)
    REAL_CONFIGURATION_BOARD.to_csv(REAL_DIR/'real-configuration-leaderboard.csv',index=False)
    display(REAL_BOARD[['rank','framework','coverage','score_100','lifecycle_rank','lifecycle_score_100','status']])
    with pd.option_context('display.max_colwidth',None):display(REAL_DETAIL)
    REAL_DETAIL.to_csv(REAL_DIR/'real-detail.csv',index=False)
    REAL_BOARD.to_csv(REAL_DIR/'real-leaderboard.csv',index=False)
    REAL_COVERAGE=(REAL_DETAIL.groupby(['framework','optimizer','recon_loss'],dropna=False)
        .agg(cases_requested=('case','size'),cases_ok=('status',lambda values:int((values=='ok').sum())),
             trials_ok=('trials_ok','sum'),trials_requested=('trials_requested','sum')).reset_index())
    display(REAL_COVERAGE)
    REAL_COVERAGE.to_csv(REAL_DIR/'optimizer-loss-coverage.csv',index=False)
    errors='\n\n'.join(f"{r['framework']} | {r['case']} | essai {r['trial']+1}\n{r.get('error','')}\n{r.get('log_tail','')}"
        for r in REAL_RECORDS if r['status']!='ok')
    (REAL_DIR/'errors.txt').write_text(errors)
    if errors:print(errors)
    report='<html><head><meta charset="utf-8"></head><body><h1>Usage reel sous contraintes</h1>'
    report+='<p>Score = moyenne geometrique des debits relatifs au meilleur, entrainement et inference, poids egaux par paire optimiseur/perte et batch; aucune perte brute ne sert de score commun. Qualite minimale et budgets obligatoires sur tous les essais. Ce score est distinct des microbenchmarks.</p>'
    report+=REAL_BOARD.to_html(index=False,escape=True)+REAL_CONFIGURATION_BOARD.to_html(index=False,escape=True)+REAL_PAIR_BOARD.to_html(index=False,escape=True)+REAL_COVERAGE.to_html(index=False,escape=True)+REAL_DETAIL.to_html(index=False,escape=True)+'</body></html>'
    (REAL_DIR/'report.html').write_text(report)
    print('Rapport usage reel :',REAL_DIR/'report.html')
    print('Speedup_vs_mimir > 1 : le concurrent est plus rapide ; < 1 : Mimir est plus rapide.')
    print('time_to_goal absent : seuil non atteint aux evaluations observees ; jamais impute a zero.')
    all_valid=REAL_DETAIL[REAL_DETAIL.status=='ok']
    if not all_valid.empty:
        import matplotlib.pyplot as plt
        for recon_loss in REAL_RECON_LOSSES:
            valid=all_valid[all_valid.recon_loss==recon_loss]
            if valid.empty:continue
            fig,axes=plt.subplots(1,2,figsize=(max(13,min(28,len(valid.case.unique())*.35)),5))
            for ax,metric,title in zip(axes,['train_examples_per_s','inference_examples_per_s'],['Entrainement + validation','Inference tenue a part']):
                valid.pivot(index='case',columns='framework',values=metric).plot.bar(ax=ax,logy=True)
                ax.set_title(recon_loss+' : '+title);ax.set_ylabel('Images/s (log)')
            plt.tight_layout();plt.savefig(REAL_DIR/('throughput-'+recon_loss+'.png'),dpi=160);plt.show()
    # The existing final archive includes this entire subdirectory and its logs.
"""


def main():
    path=ROOT/'Colab-bench-multi-framework.ipynb'
    notebook=json.loads(path.read_text())
    updates=[('markdown','## Usage réel :',DOCUMENTATION),
             ('code','# Real workload:',CONFIG),
             ('code',"required_real=['colab_real_suite.py'",PREPARE),
             ('code','CONFIG_MATRIX.select(CONFIGURATION_PROFILE',MATRIX),
             ('code','REAL_RECORDS=REAL_SUITE.run_suite(',MEASURE),
             ('code','REAL_DETAIL,REAL_BOARD=REAL_SUITE.summarize(',REPORT)]
    for kind,marker,source in updates:
        matches=[existing for existing in notebook['cells']
                 if existing['cell_type']==kind and marker in ''.join(existing['source'])]
        if len(matches)!=1:
            raise RuntimeError(f'Expected one real-benchmark cell for {marker!r}, found {len(matches)}')
        existing=matches[0]
        existing['source']=(source.strip()+'\n').splitlines(True)
        existing.setdefault('metadata',{})['mimir_real_benchmark']=True
        if kind=='code':existing.update(execution_count=None,outputs=[])
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')


if __name__=='__main__':main()
