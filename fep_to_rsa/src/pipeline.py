# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================

import os, numpy as np
import pandas as pd
import statsmodels.api as sm, warnings
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
from .progress import step
from .utils import ensure_dir, fig_base, tab_path, save_df, coerce_numeric
# Prepare a ROC-style view relating false positive and true positive rates.
from .plotting import bar_series, bar_pairs, line_xy, line_ci, hist1d, scatter_xy, roc_curve_plot
from .stats_helpers import fit_glm_binom_endog_exog, bic_llf, lr_test, wilson_ci, ece_mce_bins, fast_bca_interval
from .pipeline_APPENDIX import run_appendix

warnings.filterwarnings("ignore", category=FutureWarning)

def _resolve_input(default_name='filteredCorpus.csv'):
    # Combine columns from another table using its index alignment.
    cand = [default_name, os.path.join('.', default_name), os.path.join('..', default_name)]
    for c in cand:
        if os.path.isfile(c):
            return c
    for root, _, files in os.walk('.'):
        if default_name in files:
            # Combine columns from another table using its index alignment.
            return os.path.join(root, default_name)
    raise FileNotFoundError(f"Input CSV '{default_name}' not found. Use --input to specify.")

def load_and_build(input_csv: str):
    # Load a tabular dataset from disk into a DataFrame.
    raw = pd.read_csv(input_csv)
    # Build y
    y = None
    if 'numOutcome' in raw.columns:
        # Normalize values to a NumPy array and a consistent dtype.
        y = (coerce_numeric(raw['numOutcome']).fillna(0) > 0).astype(int)
    elif 'outcome' in raw.columns:
        v = raw['outcome']
        if np.issubdtype(v.dtype, np.number):
            # Normalize values to a NumPy array and a consistent dtype.
            y = (coerce_numeric(v).fillna(0) > 0).astype(int)
        else:
            # Normalize values to a NumPy array and a consistent dtype.
            y = v.astype(str).str.strip().str.lower().isin(['1','true','t','y','yes','correct','win','won','success']).astype(int)
    elif 'clickStatus' in raw.columns:
        # Normalize values to a NumPy array and a consistent dtype.
        y = raw['clickStatus'].astype(str).str.strip().str.lower().isin(['1','true','t','y','yes','target','correct']).astype(int)
    else:
        raise ValueError('Cannot construct binary outcome y from CSV; expected numOutcome/outcome/clickStatus.')
    # disc
    d12 = coerce_numeric(raw.get('D1D2Diff', np.nan))
    t1 = coerce_numeric(raw.get('targetD1Diff', np.nan))
    t2 = coerce_numeric(raw.get('targetD2Diff', np.nan))
    disc = d12.where(d12.notna(), t1 - t2)
    # clarity
    clarity = 0.5*(t1.abs() + t2.abs())
    # lengths
    len_tokens = coerce_numeric(raw.get('numCleanWords', raw.get('numRawWords', np.nan)))
    len_chars  = coerce_numeric(raw.get('numCleanChars', raw.get('numRawChars', np.nan)))
    # Normalize values to a NumPy array and a consistent dtype.
    cond = raw.get('condition', 'unknown').astype(str)
    worker = raw.get('workerid_uniq', raw.get('workerid', 'worker-unknown')).astype(str)

    df = pd.DataFrame({
        # Normalize values to a NumPy array and a consistent dtype.
        'y': y.astype(int),
        'disc': coerce_numeric(disc),
        'clarity': coerce_numeric(clarity),
        'len_tokens': coerce_numeric(len_tokens),
        'len_chars': coerce_numeric(len_chars),
        'condition': cond,
        'worker': worker
    })
    mask = np.isfinite(df['y']) & np.isfinite(df['disc']) & np.isfinite(df['clarity']) & np.isfinite(df['len_tokens']) & np.isfinite(df['len_chars'])
    # Flatten the index back into columns for a clean result.
    df = df.loc[mask].reset_index(drop=True)
    return df

# Control randomness to make results reproducible across runs.
def run_all(input_csv: str=None, output_dir: str='./output', seed: int=0, n_jobs: int=1):
    if input_csv is None:
        input_csv = _resolve_input()
    # Ensure the target directory exists before writing files.
    ensure_dir(output_dir)
    # Combine columns from another table using its index alignment.
    out_fig = os.path.join(output_dir, 'fig')
    out_tab = os.path.join(output_dir, 'tables')
    # Ensure the target directory exists before writing files.
    ensure_dir(out_fig); ensure_dir(out_tab)

    # Prepare or derive feature columns for subsequent steps.
    with step(0, 'Load CSV + build features + split + standardize'):
        data = load_and_build(input_csv)
        # Control randomness to make results reproducible across runs.
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        groups = data['worker'].to_numpy()
        (train_idx, test_idx) = list(gss.split(data, groups=groups))[0]
        # Flatten the index back into columns for a clean result.
        train = data.iloc[train_idx].reset_index(drop=True)
        test  = data.iloc[test_idx].reset_index(drop=True)
        scaler = StandardScaler()
        feats = ['disc','clarity','len_tokens','len_chars']
        train_z = train.copy(); test_z = test.copy()
        Ztrain = scaler.fit_transform(train[feats])
        Ztest  = scaler.transform(test[feats])
        for j,f in enumerate(feats):
            train_z[f'z_{f}'] = Ztrain[:,j]; test_z[f'z_{f}'] = Ztest[:,j]

    with step(1, 'Condition overview'):
        # Group rows by key(s) to compute summary columns.
        g = train.groupby('condition', as_index=False).agg(n=('y','size'), acc=('y','mean'),
                    disc=('disc','mean'), clarity=('clarity','mean'), len_tokens=('len_tokens','mean'), len_chars=('len_chars','mean'))
        # Wilson CI per condition
        ci_lo=[]; ci_hi=[]
        for _,row in g.iterrows():
            k = int(round(row['acc']*row['n']))
            # Obtain a binomial-style interval using a helper (no algorithmic detail here).
            lo, hi = wilson_ci(k, int(row['n']), alpha=0.05)
            ci_lo.append(max(row['acc']-lo,0.0)); ci_hi.append(max(hi-row['acc'],0.0))
        # Save a tabular dataset to disk in CSV format.
        save_df(g, tab_path(out_tab, 1, 'condition_overview'))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 1, 'condition_overview')
        import numpy as _np
        # Combine multiple arrays into a single aligned structure.
        _yerr = _np.vstack([_np.array(ci_lo), _np.array(ci_hi)])
        bar_pairs(_np.arange(len(g)), g['acc'].to_numpy(float), 'Condition', 'Accuracy', base,
                  tick_labels=g['condition'].tolist(), yerr=_yerr, rotation=15)

    with step(2, 'Stepwise BIC'):
        import numpy as np
        import pandas as pd
        # Normalize values to a NumPy array and a consistent dtype.
        X1 = sm.add_constant(train_z[['z_disc']]).astype('float64')
        X2 = sm.add_constant(train_z[['z_disc','z_clarity']]).astype('float64')
        X3 = sm.add_constant(train_z[['z_disc','z_clarity','z_len_tokens']]).astype('float64')
        X4 = sm.add_constant(train_z[['z_disc','z_clarity','z_len_tokens','z_len_chars']]).astype('float64')
        ytr = train_z['y']
        r1,_ = fit_glm_binom_endog_exog(ytr, X1, clusters=train_z['worker'], link='logit', robust=True)
        r2,_ = fit_glm_binom_endog_exog(ytr, X2, clusters=train_z['worker'], link='logit', robust=True)
        r3,_ = fit_glm_binom_endog_exog(ytr, X3, clusters=train_z['worker'], link='logit', robust=True)
        r4,_ = fit_glm_binom_endog_exog(ytr, X4, clusters=train_z['worker'], link='logit', robust=True)
        rows = [('disc', bic_llf(r1)), ('disc+clarity', bic_llf(r2)), ('disc+clarity+len_tokens', bic_llf(r3)), ('full', bic_llf(r4))]
        df_bic = pd.DataFrame(rows, columns=['model','bic'])
        # Save a tabular dataset to disk in CSV format.
        save_df(df_bic, tab_path(out_tab, 2, 'stepwise_bic'))
        df_plot = df_bic.copy()
        if np.isclose(df_plot['bic'].iloc[-1], df_plot['bic'].iloc[-2]):
            # Flatten the index back into columns for a clean result.
            df_plot = df_plot.iloc[:-1].reset_index(drop=True)
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 2, 'stepwise_bic')
        bar_pairs(np.arange(len(df_plot)), df_plot['bic'].to_numpy(float), 'Model index', 'BIC (LLF-based)', base,
                  tick_labels=df_plot['model'].tolist(), rotation=20)

    with step(3, 'GLM coefficients'):
        # Normalize values to a NumPy array and a consistent dtype.
        Xf = sm.add_constant(train_z[['z_disc','z_clarity','z_len_chars']]).astype('float64')
        res, rob = fit_glm_binom_endog_exog(train_z['y'], Xf, clusters=train_z['worker'], link='logit', robust=True)
        if rob is None:
            import pandas as pd, numpy as np
            rob = pd.DataFrame({'term':res.params.index, 'coef':res.params.values, 'se':res.bse, 'df_t':[np.nan]*len(res.params)})
        # Save a tabular dataset to disk in CSV format.
        save_df(rob, tab_path(out_tab, 3, 'glm_coeffs_clustered'))
        from scipy.stats import t as student_t
        # Normalize values to a NumPy array and a consistent dtype.
        G = train_z['worker'].astype('category').cat.categories.size
        tcrit = student_t.ppf(0.975, df=max(G-1,1))
        terms = [t for t in ['z_disc','z_clarity','z_len_chars'] if t in rob['term'].values]
        vals = [float(rob.loc[rob['term']==t, 'coef'].values[0]) for t in terms]
        se   = [float(rob.loc[rob['term']==t, 'se'].values[0]) for t in terms]
        import numpy as np
        # Combine multiple arrays into a single aligned structure.
        yerr = np.vstack([tcrit*np.array(se), tcrit*np.array(se)])
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 3, 'glm_coefficients_clustered')
        bar_series(vals, ['disc','clarity','len_chars'], 'Term', 'Coefficient (log-odds per SD)', base, yerr=yerr)

    with step(4, 'Assumption tests A1–A5'):
        absdisc = train_z['disc'].abs().to_numpy(float)
        r = float(np.corrcoef(absdisc, train_z['y'].to_numpy(int))[0,1])
        cond_dum = pd.get_dummies(train_z['condition'], prefix='cond', drop_first=True, dtype=float)
        # Stack or combine multiple tables along rows or columns.
        X_restr = sm.add_constant(pd.concat([train_z[['z_disc']], cond_dum], axis=1)).astype('float64')
        ints = cond_dum.mul(train_z['z_disc'].to_numpy(), axis=0); ints.columns = [c.replace('cond_','z_disc_x_') for c in ints.columns]
        # Stack or combine multiple tables along rows or columns.
        X_full = sm.add_constant(pd.concat([train_z[['z_disc']], cond_dum, ints], axis=1)).astype('float64')
        resA2F = sm.GLM(train_z['y'], X_full, family=sm.families.Binomial()).fit()
        resA2R = sm.GLM(train_z['y'], X_restr, family=sm.families.Binomial()).fit()
        lr_a2, df_a2, p_a2 = lr_test(resA2F, resA2R, df_diff=(X_full.shape[1]-X_restr.shape[1]))
        # Normalize values to a NumPy array and a consistent dtype.
        Xa3 = sm.add_constant(train_z[['z_clarity','z_disc']]).astype('float64')
        resA3,_ = fit_glm_binom_endog_exog(train_z['y'], Xa3, clusters=train_z['worker'], link='logit', robust=True)
        se_clarity = float(resA3.bse[resA3.params.index.get_loc('z_clarity')]) if hasattr(resA3,'bse') else float('nan')
        t_a3 = float(resA3.params.get('z_clarity', np.nan)/se_clarity) if np.isfinite(se_clarity) else np.nan
        se_disc = float(resA3.bse[resA3.params.index.get_loc('z_disc')]) if hasattr(resA3,'bse') else float('nan')
        t_a4 = float(resA3.params.get('z_disc', np.nan)/se_disc) if np.isfinite(se_disc) else np.nan
        # Normalize values to a NumPy array and a consistent dtype.
        X_base = sm.add_constant(train_z[['z_disc','z_clarity']]).astype('float64')
        # Stack or combine multiple tables along rows or columns.
        X_a5   = sm.add_constant(pd.concat([train_z[['z_disc','z_clarity']], cond_dum], axis=1)).astype('float64')
        resA5F = sm.GLM(train_z['y'], X_a5, family=sm.families.Binomial()).fit()
        resA5R = sm.GLM(train_z['y'], X_base, family=sm.families.Binomial()).fit()
        lr_a5, df_a5, p_a5 = lr_test(resA5F, resA5R, df_diff=(X_a5.shape[1]-X_base.shape[1]))
        df_assump = pd.DataFrame({'test':['A1_corr','A2_slope_invariance_LR','A3_clarity>0 (t)','A4_disc!=0 (t)','A5_LR_intercepts'],
                                  'stat':[r, lr_a2, t_a3, t_a4, lr_a5], 'df':[np.nan, df_a2, np.nan, np.nan, df_a5],
                                  'p_value':[np.nan, p_a2, np.nan, np.nan, p_a5]})
        # Save a tabular dataset to disk in CSV format.
        save_df(df_assump, tab_path(out_tab, 4, 'assumption_tests'))
        vals = [abs(r), -np.log10(max(p_a2, 1e-300)), abs(t_a3), abs(t_a4), -np.log10(max(p_a5, 1e-300))]
        labels = ['A1(r)','A2(-log10 p)','A3(|t|)','A4(|t|)','A5(-log10 p)']
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 4, 'assumption_tests')
        bar_series(vals, labels, 'Test', 'Value', base)

    with step(5, 'LR drop clarity'):
        # Normalize values to a NumPy array and a consistent dtype.
        Xfull = sm.add_constant(train_z[['z_disc','z_clarity','z_len_chars']]).astype('float64')
        Xred  = sm.add_constant(train_z[['z_disc','z_len_chars']]).astype('float64')
        resF = sm.GLM(train_z['y'], Xfull, family=sm.families.Binomial()).fit()
        resR = sm.GLM(train_z['y'], Xred, family=sm.families.Binomial()).fit()
        lr, dfdiff, p = lr_test(resF, resR, df_diff=(Xfull.shape[1]-Xred.shape[1]))
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'LR_chi2':[lr], 'df':[dfdiff], 'p_value':[p]}), tab_path(out_tab, 5, 'lr_drop_clarity'))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 5, 'lr_drop_clarity')
        bar_series([lr], ['LR chi2'], 'stat', 'value', base)

    with step(6, 'Hold-out metrics'):
        Xtr = train_z[['z_disc','z_clarity','z_len_chars']].to_numpy(float)
        Xte = test_z[['z_disc','z_clarity','z_len_chars']].to_numpy(float)
        ytr = train_z['y'].to_numpy(int); yte = test_z['y'].to_numpy(int)
        # Control randomness to make results reproducible across runs.
        clf = LogisticRegression(penalty='l2', C=10.0, solver='lbfgs', max_iter=2000, n_jobs=1, random_state=seed)
        clf.fit(Xtr, ytr)
        pte = clf.predict_proba(Xte)[:,1]
        # Normalize values to a NumPy array and a consistent dtype.
        acc = float(accuracy_score(yte, (pte>=0.5).astype(int)))
        ll  = float(log_loss(yte, pte, labels=[0,1]))
        br  = float(brier_score_loss(yte, pte))
        auc = float(roc_auc_score(yte, pte))
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'metric':['accuracy','log_loss','brier','auc'], 'value':[acc,ll,br,auc]}),
                # Build a canonical table path labeled by number and name.
                tab_path(out_tab, 6, 'holdout_metrics'))
        test_df_metrics = pd.DataFrame({'y':yte, 'p':pte, 'worker': test_z['worker']})
        rows = []
        for name in ['accuracy','log_loss','brier','auc']:
            if name=='accuracy':
                def stat(df):
                    p = df['p'].to_numpy(float); y = df['y'].to_numpy(int)
                    # Compute a simple descriptive statistic over the given axis.
                    return float(np.mean((p>=0.5)==(y==1)))
                # Normalize values to a NumPy array and a consistent dtype.
                rng = np.random.default_rng(seed+707); uniq = test_df_metrics['worker'].astype('category').cat.categories.to_list()
                boots = []
                for _ in range(400):
                    take = rng.choice(uniq, size=len(uniq), replace=True)
                    # Stack or combine multiple tables along rows or columns.
                    resamp = pd.concat([test_df_metrics.loc[test_df_metrics['worker']==w] for w in take], ignore_index=True)
                    boots.append(stat(resamp))
                # Compute empirical cut points for quantile-based binning.
                lo = float(np.quantile(boots, 0.025)); hi = float(np.quantile(boots, 0.975)); theta = stat(test_df_metrics)
            elif name=='log_loss':
                def stat(df):
                    return float(log_loss(df['y'], df['p'], labels=[0,1]))
                # Normalize values to a NumPy array and a consistent dtype.
                rng = np.random.default_rng(seed+708); uniq = test_df_metrics['worker'].astype('category').cat.categories.to_list()
                boots = []
                for _ in range(400):
                    take = rng.choice(uniq, size=len(uniq), replace=True)
                    # Stack or combine multiple tables along rows or columns.
                    resamp = pd.concat([test_df_metrics.loc[test_df_metrics['worker']==w] for w in take], ignore_index=True)
                    boots.append(stat(resamp))
                # Compute empirical cut points for quantile-based binning.
                lo = float(np.quantile(boots, 0.025)); hi = float(np.quantile(boots, 0.975)); theta = stat(test_df_metrics)
            elif name=='brier':
                def stat(df):
                    from sklearn.metrics import brier_score_loss
                    return float(brier_score_loss(df['y'], df['p']))
                # Normalize values to a NumPy array and a consistent dtype.
                rng = np.random.default_rng(seed+709); uniq = test_df_metrics['worker'].astype('category').cat.categories.to_list()
                boots = []
                for _ in range(400):
                    take = rng.choice(uniq, size=len(uniq), replace=True)
                    # Stack or combine multiple tables along rows or columns.
                    resamp = pd.concat([test_df_metrics.loc[test_df_metrics['worker']==w] for w in take], ignore_index=True)
                    boots.append(stat(resamp))
                # Compute empirical cut points for quantile-based binning.
                lo = float(np.quantile(boots, 0.025)); hi = float(np.quantile(boots, 0.975)); theta = stat(test_df_metrics)
            else:
                def stat(df):
                    return float(roc_auc_score(df['y'], df['p']))
                # Normalize values to a NumPy array and a consistent dtype.
                rng = np.random.default_rng(seed+710); uniq = test_df_metrics['worker'].astype('category').cat.categories.to_list()
                boots = []
                for _ in range(400):
                    take = rng.choice(uniq, size=len(uniq), replace=True)
                    # Stack or combine multiple tables along rows or columns.
                    resamp = pd.concat([test_df_metrics.loc[test_df_metrics['worker']==w] for w in take], ignore_index=True)
                    boots.append(stat(resamp))
                # Compute empirical cut points for quantile-based binning.
                lo = float(np.quantile(boots, 0.025)); hi = float(np.quantile(boots, 0.975)); theta = stat(test_df_metrics)
            rows.append((name, theta, lo, hi))
        df_ci = pd.DataFrame(rows, columns=['metric','hat','bca_lo','bca_hi'])
        # Save a tabular dataset to disk in CSV format.
        save_df(df_ci, tab_path(out_tab, 6, 'holdout_metrics_bootstrap_CI'))
        labels = df_ci['metric'].tolist(); vals = df_ci['hat'].to_numpy(float)
        # Combine multiple arrays into a single aligned structure.
        yerr = np.vstack([vals - df_ci['bca_lo'].to_numpy(float), df_ci['bca_hi'].to_numpy(float) - vals])
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 6, 'holdout_metrics')
        bar_series(vals, labels, 'Metric', 'Value', base, yerr=yerr, rotation=10)

    with step(7, 'Calibration equal-width'):
        # Generate evenly spaced coordinates for plotting or bin edges.
        bins = np.linspace(0,1,11)
        ece, mce, rec = ece_mce_bins(pte, yte, bins)
        df_bins = pd.DataFrame(rec, columns=['bin','n','conf','acc','gap'])
        # Save a tabular dataset to disk in CSV format.
        save_df(df_bins, tab_path(out_tab, 7, 'calibration_equal_width_bins'))
        ci_lo = []; ci_hi = []
        for _, row in df_bins.iterrows():
            k = int(round(row['acc']*row['n']))
            # Obtain a binomial-style interval using a helper (no algorithmic detail here).
            lo, hi = wilson_ci(k, int(row['n']), alpha=0.05)
            ci_lo.append(max(row['acc']-lo, 0.0)); ci_hi.append(max(hi-row['acc'], 0.0))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 7, 'calibration_equal_width')
        line_ci(df_bins['conf'].to_numpy(float), df_bins['acc'].to_numpy(float), 'Confidence', 'Accuracy',
                base, yerr_low=np.array(ci_lo), yerr_high=np.array(ci_hi), use_markers=True, linewidth=1.5)
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'ECE':[ece], 'MCE':[mce]}), tab_path(out_tab, 7, 'calibration_equal_width_summary'))

    with step(8, 'Calibration equal-frequency'):
        # Generate evenly spaced coordinates for plotting or bin edges.
        q = np.quantile(pte, np.linspace(0,1,11)); q[0]=0.0; q[-1]=1.0
        ece, mce, rec = ece_mce_bins(pte, yte, q)
        df_bins = pd.DataFrame(rec, columns=['bin','n','conf','acc','gap'])
        # Save a tabular dataset to disk in CSV format.
        save_df(df_bins, tab_path(out_tab, 8, 'calibration_equal_freq_bins'))
        ci_lo = []; ci_hi = []
        for _, row in df_bins.iterrows():
            k = int(round(row['acc']*row['n']))
            # Obtain a binomial-style interval using a helper (no algorithmic detail here).
            lo, hi = wilson_ci(k, int(row['n']), alpha=0.05)
            ci_lo.append(max(row['acc']-lo, 0.0)); ci_hi.append(max(hi-row['acc'], 0.0))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 8, 'calibration_equal_freq')
        line_ci(df_bins['conf'].to_numpy(float), df_bins['acc'].to_numpy(float), 'Confidence', 'Accuracy',
                base, yerr_low=np.array(ci_lo), yerr_high=np.array(ci_hi), use_markers=True, linewidth=1.5)
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'ECE':[ece], 'MCE':[mce]}), tab_path(out_tab, 8, 'calibration_equal_freq_summary'))

    df_all = pd.DataFrame({'y':yte, 'p':pte, 'worker': test_z['worker']})

    with step(9, 'Two-stage policy (acceptance rate)'):
        qs = np.array([0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.95])
        vals = []; lo = []; hi = []
        for q in qs:
            # Request a confidence interval from a utility (implementation abstracted).
            theta, (a,b), boots = fast_bca_interval(df_all, 'worker', 'accept_rate', {'q': float(q)},
                                                    # Control randomness to make results reproducible across runs.
                                                    B=400, alpha=0.05, seed=seed+900, n_jobs=n_jobs)
            vals.append(theta); lo.append(max(theta - a, 0.0)); hi.append(max(b - theta, 0.0))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 9, 'two_stage_accept_rate')
        line_ci(qs, np.array(vals), 'Threshold q', 'Acceptance rate', base, yerr_low=np.array(lo), yerr_high=np.array(hi),
                use_markers=True, linewidth=1.5)
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'q':qs, 'w_hat':vals, 'lo':np.array(vals)-np.array(lo), 'hi':np.array(vals)+np.array(hi)}),
                # Build a canonical table path labeled by number and name.
                tab_path(out_tab, 9, 'two_stage_accept_rate_CI'))

    with step(10, 'Two-stage policy (accepted log loss)'):
        qs = np.array([0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.95])
        vals = []; lo = []; hi = []
        for q in qs:
            # Request a confidence interval from a utility (implementation abstracted).
            theta, (a,b), boots = fast_bca_interval(df_all, 'worker', 'accepted_log_loss', {'q': float(q)},
                                                    # Control randomness to make results reproducible across runs.
                                                    B=400, alpha=0.05, seed=seed+910, n_jobs=n_jobs)
            vals.append(theta); lo.append(max(theta - a, 0.0)); hi.append(max(b - theta, 0.0))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 10, 'two_stage_accepted_logloss')
        line_ci(qs, np.array(vals), 'Threshold q', 'Accepted-set log loss', base, yerr_low=np.array(lo), yerr_high=np.array(hi),
                use_markers=True, linewidth=1.5)
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'q':qs, 'll_hat':vals, 'lo':np.array(vals)-np.array(lo), 'hi':np.array(vals)+np.array(hi)}),
                # Build a canonical table path labeled by number and name.
                tab_path(out_tab, 10, 'two_stage_accepted_logloss_CI'))

    with step(11, 'Two-stage policy (coverage-weighted gain)'):
        base_ll = float(log_loss(yte, pte, labels=[0,1]))
        qs = np.array([0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.95])
        vals = []; lo = []; hi = []
        for q in qs:
            # Request a confidence interval from a utility (implementation abstracted).
            theta, (a,b), boots = fast_bca_interval(df_all, 'worker', 'gain_w', {'q': float(q), 'base_ll': base_ll},
                                                    # Control randomness to make results reproducible across runs.
                                                    B=400, alpha=0.05, seed=seed+920, n_jobs=n_jobs)
            vals.append(theta); lo.append(max(theta - a, 0.0)); hi.append(max(b - theta, 0.0))
        # Build a canonical figure path labeled by number and name.
        base = fig_base(out_fig, 11, 'two_stage_gain')
        line_ci(qs, np.array(vals), 'Threshold q', 'Coverage-weighted gain (nats)', base, yerr_low=np.array(lo), yerr_high=np.array(hi),
                use_markers=True, linewidth=1.5)
        # Save a tabular dataset to disk in CSV format.
        save_df(pd.DataFrame({'q':qs, 'gain_w':vals, 'lo':np.array(vals)-np.array(lo), 'hi':np.array(vals)+np.array(hi)}),
                # Build a canonical table path labeled by number and name.
                tab_path(out_tab, 11, 'two_stage_gain_CI'))

    # Control randomness to make results reproducible across runs.
    run_appendix({'fig': out_fig, 'tables': out_tab}, train_z, test_z, None, None, None, None, yte, pte, seed=seed, n_jobs=n_jobs)