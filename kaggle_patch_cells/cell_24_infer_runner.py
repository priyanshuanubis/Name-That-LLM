if not FAST_COMMIT:
    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]
    MODELS = [
        {"name": "q14v5", "type": "l24", "path": B14, "adapters": AQ14V5, "keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8, "max_len": 384, "twin": 0.35, "gauss": 0.70},
        {"name": "q8v5", "type": "l24", "path": B8, "adapters": AQ8V5, "keep": 24, "layers": LAYERS, "w": 2.0, "bs": 16, "max_len": 384, "twin": 0.35, "gauss": 0.44, "dp": True},
        {"name": "ll8v5", "type": "l24", "path": BL, "adapters": ALL8V5, "keep": 24, "layers": LAYERS, "w": 1.0, "bs": 16, "max_len": 384, "twin": 0.35, "dp": True},
        {"name": "n14b_clean", "type": "l24", "path": B14, "adapters": [OQ4, N14B], "adapter_weights": [0.72, 0.28], "keep": N14BC['keep'], "layers": N14BC['layers'],
         "w": 2.5, "bs": 8, "max_len": N14BC['max_len'], "twin": 0.35, "no_final_norm": True, "eos_id": N14BC['eos_id']},
        {"name": "q25_14", "type": "l24", "path": B25_14, "adapters": [Q25_14], "keep": Q25_14C['keep'], "layers": Q25_14C['layers'], "w": 1.0,
         "bs": 8, "max_len": Q25_14C['max_len'], "twin": 0.35, "no_final_norm": True, "eos_id": Q25_14C['eos_id']},
        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},
    ]
    OUT = '/kaggle/working/submission.parquet'
    cmd = [sys.executable, 'infer.py', '--data', DATA, '--models', json.dumps(MODELS),
           '--prefit_core', PREFIT, '--tfidf_w', '0', '--distort_w', '0', '--svc_w', '0',
           '--adapt_w', '1.0', '--adapt_thr', '0.15', '--sinkhorn', '0.30', '--sinkhorn_target_mix', '0.35',
           '--native_dir', NATIVE, '--native_base', NATIVE_BASE, '--native_share', '0.40', '--native_cent', '1',
           '--native_deadline', str(NB_T0 + RUN_LIMIT_S),
           '--group_embed_base', NATIVE_BASE, '--group_embed_assets', NATIVE, '--group_sim', '0.70',
           '--gsq_dir', GSQ_ASSETS, '--gsq_share', '0.0325', '--gsq_deadline', str(NB_T0 + RUN_LIMIT_S - 9000), '--gsq_timeout', '5400',
           '--comp_path', '/kaggle/working/comp_logit.npy', '--comp_w', str(COMP_W), '--out', OUT, '--save_final_logits', FINAL_LOGITS]
    if FAST_COMMIT:
        ids = pd.read_csv(os.path.join(DATA, 'test.csv')).id
        pd.DataFrame({'id': ids, 'model': 'gpt-5.5'}).to_parquet(OUT, index=False)
        sys.path.insert(0, os.getcwd())
        from ntl660_readout import core_votes
        smoke = core_votes(PREFIT, pd.read_csv(os.path.join(DATA, 'test.csv')).text.fillna('').tolist())
        assert set(smoke) == {'svc4', 'tfidf', 'distort'} and all(len(v) == len(ids) and np.isfinite(v).all() for v in smoke.values())
        print('prefit core votes smoke ok', {k: v.shape for k, v in smoke.items()})
    else:
        print('infer exit code', run(cmd, env=dict(os.environ, NTL_PIPE_WORKERS='1')))