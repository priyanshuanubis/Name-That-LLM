if not FAST_COMMIT:
    # ============================================================
    # V2 POST-PROCESSING: SIBLING RESIDUAL, SYNCHRONIZED ODDS, TYPOGRAPHIC PRIORS & HIGH-PURITY GROUP REFINEMENT
    # ============================================================
    if not FAST_COMMIT and os.path.exists(OUT):
        try:
            print('Starting V2 Post-Processing Stage...', flush=True)
            from scipy.optimize import linear_sum_assignment
            from pngy_residual import Residual
            query_df = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
            train_df = pd.read_csv(os.path.join(DATA, 'train.csv'))
            labels = sorted(train_df.model.unique())

            if os.path.exists(FINAL_LOGITS):
                z_raw = np.load(FINAL_LOGITS)
                key = 'logits' if 'logits' in z_raw else 'logp' if 'logp' in z_raw else list(z_raw.keys())[0]
                base_lp = np.asarray(z_raw[key], dtype=np.float64)
                if 'labels' in z_raw:
                    z_labels = list(z_raw['labels'])
                    base_lp = base_lp[:, [z_labels.index(l) for l in labels]]
            else:
                base_lp = np.log(1.0 / 18.0 * np.ones((len(query_df), 18)))

            post_model = Residual(labels).fit(train_df.text.fillna('').astype(str), train_df.model)
            refined_lp = post_model.predict_log_probability(base_lp, query_df.text.fillna('').astype(str))
            refined_preds = np.asarray(labels)[refined_lp.argmax(1)]

            current_sub = pd.read_parquet(OUT)
            current_preds = current_sub.model.values.copy()

            _v1_glm_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])
            _protect = np.zeros(len(query_df), dtype=bool)
            _report = json.loads((V1_OUT / 'report.json').read_text()) if (V1_OUT / 'report.json').is_file() else {}
            if _report.get('status') == 'applied':
                with np.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v:
                    assert _v['ids'].tolist() == query_df.id.astype(str).tolist() == current_sub.id.astype(str).tolist()
                    assert set(_v['labels'].tolist()) == set(labels)
                    _post = _v['logits'][:, [_v['labels'].tolist().index(c) for c in labels]]
                assert np.array_equal(np.asarray(labels)[_post.argmax(1)], current_preds)
                from prefix_decisions import fable_return
                _protect = fable_return(base_lp, _post, labels)
                _before_sib = refined_preds.copy()
                try:
                    delta = _post - base_lp
                    adjusted = refined_lp.copy()
                    for prefix in ('claude-', 'gpt-', 'gemini-'):
                        group = np.flatnonzero([l.startswith(prefix) for l in labels])
                        within = delta[:, group]
                        adjusted[:, group] += .55 * np.clip(within - within.mean(axis=1, keepdims=True), -3., 3.)
                    win = refined_lp.argmax(1)
                    other = adjusted.argmax(1)
                    family = np.asarray([l.split('-')[0] for l in labels])
                    top = np.sort(refined_lp, axis=1)
                    keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < .8)
                    refined_preds[keep] = np.asarray(labels)[other[keep]]
                    # Synchronize refined_lp with sibling_odds updates on kept rows
                    if keep.any():
                        refined_lp[keep] = adjusted[keep]
                    print('sibling odds: answers changed', int((refined_preds != _before_sib).sum()), flush=True)
                except Exception as _e_sib:
                    refined_preds = _before_sib
                    print('sibling odds left out:', repr(_e_sib), flush=True)

            _v1_glm_mask |= _protect
            print('Additional protected decisions', int(_protect.sum()), flush=True)
            _sibling_updated = 0
            for _i in range(len(query_df)):
                if not _v1_glm_mask[_i]:
                    if current_preds[_i] != refined_preds[_i]:
                        current_preds[_i] = refined_preds[_i]
                        _sibling_updated += 1
            print(f'Applied mass-preserving sibling updates to {_sibling_updated} non-GLM predictions', flush=True)

            P_final = np.exp(refined_lp - refined_lp.max(1, keepdims=True))
            P_final /= P_final.sum(1, keepdims=True)
            if _report.get('status') == 'applied':
                _pp = np.exp(_post - _post.max(1, keepdims=True))
                _pp /= _pp.sum(1, keepdims=True)
                with np.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v_p:
                    _v1_sel_mask = _v_p['sel_mask'] if 'sel_mask' in _v_p else ~np.isclose(_post, base_lp, atol=1e-5).all(axis=1)
                if _v1_sel_mask.any():
                    # Align P_final with V1 posterior on V1-selected rows (preserving protection)
                    _keep_v1 = _v1_sel_mask & _v1_glm_mask
                    if _keep_v1.any():
                        P_final[_keep_v1] = _pp[_keep_v1]
                    _non_glm_sel = _v1_sel_mask & (~_v1_glm_mask)
                    if _non_glm_sel.any():
                        # Preserve updated non-GLM logits while blending V1 family signal gently
                        P_final[_non_glm_sel] = 0.5 * P_final[_non_glm_sel] + 0.5 * _pp[_non_glm_sel]
                        P_final[_non_glm_sel] /= P_final[_non_glm_sel].sum(1, keepdims=True)
                    print(f'Aligned typographic filter probabilities with V1 posterior on {_v1_sel_mask.sum()} texts', flush=True)

            # Typographic invariants (strict masks + soft Bayesian priors for quote style)
            _SPACED_ALLOWED = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}
            _SPACED_FORBIDDEN = np.array([l not in _SPACED_ALLOWED for l in labels])
            _NO_CURLY = np.array([l.startswith('claude-') or l.startswith('glm-') for l in labels])
            _NO_GEMINI = np.array([l.startswith('gemini-') for l in labels])
            _SOFT_NO_STRAIGHT_DQ = np.array([
                l in {'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'qwen3.8-max', 'gemini-3.7-flash'}
                for l in labels
            ])
            _SOFT_NO_CURLY_DQ = np.array([
                l.startswith('claude-') or l.startswith('glm-') or l in {'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash'}
                for l in labels
            ])

            _typo_fixed = 0
            for _i, _t in enumerate(query_df.text.fillna('').astype(str)):
                _has_spaced = ' — ' in _t
                _has_curly = any(c in _t for c in ('’', '‘', '“', '”'))
                _has_em = '—' in _t
                # Apply soft quote penalties
                if '"' in _t:
                    P_final[_i, _SOFT_NO_STRAIGHT_DQ] *= 0.15
                if '“' in _t or '”' in _t:
                    P_final[_i, _SOFT_NO_CURLY_DQ] *= 0.15
                if P_final[_i].sum() > 0:
                    P_final[_i] /= P_final[_i].sum()

                _violates = (
                    (_has_spaced and current_preds[_i] not in _SPACED_ALLOWED)
                    or (_has_curly and (current_preds[_i].startswith('claude-') or current_preds[_i].startswith('glm-')))
                    or (_has_em and current_preds[_i].startswith('gemini-'))
                )
                if _has_spaced:
                    _m = P_final[_i].copy(); _m[_SPACED_FORBIDDEN] = 0.0
                    if _m.sum() > 0: P_final[_i] = _m / _m.sum()
                if _has_curly:
                    _m = P_final[_i].copy(); _m[_NO_CURLY] = 0.0
                    if _m.sum() > 0: P_final[_i] = _m / _m.sum()
                if _has_em:
                    _m = P_final[_i].copy(); _m[_NO_GEMINI] = 0.0
                    if _m.sum() > 0: P_final[_i] = _m / _m.sum()

                if _violates:
                    current_preds[_i] = labels[P_final[_i].argmax()]
                    _typo_fixed += 1

            # Post-Blend High-Purity Prompt-Group Injective Refinement (Sub-Sinkhorn + Conservative Hungarian)
            _emb_path = '/kaggle/temp/qgroups/group_emb.npy'
            if os.path.exists(_emb_path):
                try:
                    _Eq = np.load(_emb_path).astype(np.float32)
                    if len(_Eq) == len(query_df) and np.isfinite(_Eq).all():
                        def _high_purity_agglo(S, cap=18, thr=0.78):
                            n = len(S); A = S.copy(); np.fill_diagonal(A, -np.inf)
                            sz = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
                            while True:
                                ok = (sz[:, None] + sz[None, :] <= cap) & alive[:, None] & alive[None, :]
                                M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
                                if not np.isfinite(M[i, j]) or M[i, j] < thr:
                                    break
                                new = (sz[i] * A[i] + sz[j] * A[j]) / (sz[i] + sz[j])
                                A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
                                sz[i] += sz[j]; alive[j] = False; lab[lab == j] = i
                            return lab

                        _grps = _high_purity_agglo(_Eq @ _Eq.T, cap=18, thr=0.78)
                        _, _inv, _cnt = np.unique(_grps, return_inverse=True, return_counts=True)
                        _eligible = np.flatnonzero((_cnt >= 2) & (_cnt <= 18))
                        _lp_work = np.where(P_final > 0, np.log(np.clip(P_final, 1e-12, 1.0)), -1e9)
                        _grp_changed = 0
                        for _g in _eligible:
                            _idx = np.flatnonzero(_inv == _g)
                            _L = _lp_work[_idx].copy()
                            # Sub-Sinkhorn (col sums <= 1)
                            _Q = np.exp(_L - _L.max(1, keepdims=True))
                            _Q = np.where(_L <= -1e8, 0.0, _Q)
                            _Q /= np.clip(_Q.sum(1, keepdims=True), 1e-12, None)
                            for _ in range(25):
                                _cs = _Q.sum(0, keepdims=True)
                                _Q *= np.where(_cs > 1.0, 1.0 / np.clip(_cs, 1e-12, None), 1.0)
                                _Q /= np.clip(_Q.sum(1, keepdims=True), 1e-12, None)
                            _logQ = np.where(_Q > 0, np.log(np.clip(_Q, 1e-12, 1.0)), -1e9)
                            _L_sub = 0.75 * _L + 0.25 * _logQ
                            # Conservative Hungarian boost for uncertain rows (margin < 1.4)
                            _r_ind, _c_ind = linear_sum_assignment(-_L_sub)
                            for _r, _c in zip(_r_ind, _c_ind):
                                if _L_sub[_r, _c] <= -1e8:
                                    continue
                                _s = np.sort(_L_sub[_r])
                                if (_s[-1] - _s[-2]) < 1.4:
                                    _L_sub[_r, _c] += 0.40
                            _new_cls = _L_sub.argmax(1)
                            for _k_pos, _row_i in enumerate(_idx):
                                _cand = labels[_new_cls[_k_pos]]
                                if _cand != current_preds[_row_i] and P_final[_row_i, _new_cls[_k_pos]] > 0:
                                    current_preds[_row_i] = _cand
                                    _grp_changed += 1
                        print(f'High-purity group injective refinement: {len(_eligible)} clusters, {_grp_changed} predictions refined', flush=True)
                except Exception as _e_grp:
                    print('Group injective refinement skipped:', repr(_e_grp), flush=True)

            current_sub['model'] = current_preds
            assert current_sub['model'].isin(labels).all() and len(current_sub) == len(query_df)
            current_sub.to_parquet(OUT, index=False)
            print(f'V2 Post-Processing Complete: corrected {_typo_fixed} invariant violations', flush=True)
            print(current_sub.model.value_counts().to_string(), flush=True)
        except Exception as _e_v2:
            raise
