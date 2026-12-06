"""M2 cancellation experiments; development and final test are separate commands."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from src.classification.baseline import evaluate
from src.data.booking_input import validate_booking_input
from src.data.prepare import get_task_data
from src.evaluation.results import save_result
from src.settings import load_config
from src.tuning.folds import load_training_data
from src.tuning.search import run_search

ROOT = Path(__file__).resolve().parents[2]
COMMAND = 'python -m src.classification.milestone2 develop'
RULE = 'Maximum validation F1 over declared candidates and thresholds; ties prefer threshold nearest 0.5, then declaration order, then lower threshold.'
THRESHOLDS = tuple(i / 100 for i in range(10, 91, 5))


def candidates():
    linear = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, class_weight=None)
    forest = RandomForestClassifier(n_estimators=100, n_jobs=1)
    boost = HistGradientBoostingClassifier(early_stopping=False)
    for name, model, family, dense, grid in [
        ('logistic', linear, 'linear', False, {'model__C': [0.1, 1.0, 10.0], 'model__class_weight': [None, 'balanced']}),
        ('forest', forest, 'tree', False, {'model__max_depth': [12, None], 'model__min_samples_leaf': [1, 5], 'model__class_weight': [None, 'balanced']}),
        ('boost', boost, 'tree', True, {'model__max_leaf_nodes': [15, 31], 'model__learning_rate': [0.05, 0.1], 'model__class_weight': [None, 'balanced']}),
    ]:
        for stage, space in [('baseline', {}), ('tuned', grid)]:
            yield f'{name}_{stage}', model, family, dense, space, stage, 'original'
    for representation in ('pca', 'lda'):
        yield f'logistic_{representation}', linear, 'linear', False, {}, 'baseline', representation


def probabilities(pipeline, X):
    labels = list(pipeline.classes_)
    if set(labels) != {0, 1}:
        raise ValueError('Expected binary class labels 0 and 1')
    return pipeline.predict_proba(X)[:, labels.index(1)]


def metrics_for(y, scores, threshold):
    metrics, matrix, notes = evaluate(y, scores, threshold)
    return dict(metrics=metrics, confusion_matrix=matrix, metric_notes=notes,
                decision_threshold=threshold, positive_class=1)


def threshold_choice(y, scores):
    results = [metrics_for(y, scores, t) for t in THRESHOLDS]
    best = max(results, key=lambda r: (r['metrics']['f1'], -abs(r['decision_threshold']-.5), -r['decision_threshold']))
    return best, results


def checksum(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix.lower() in {'.json', '.yaml', '.csv'}:
        content = content.replace(b'\r\n', b'\n')
    return hashlib.sha256(content).hexdigest()


def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def load_classification(directory):
    """Load only trusted local artifacts; check model identity and threshold."""
    directory = Path(directory)
    freeze = json.loads((directory / 'freeze.json').read_text(encoding='utf-8'))
    artifact = directory / 'classification.joblib'
    record_path = directory / (freeze['candidate'] + '_validation.json')
    if checksum(artifact) != freeze['artifact_sha256'] or checksum(record_path) != freeze['validation_record_sha256']:
        raise ValueError('Frozen pipeline or validation evidence changed')
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if freeze['threshold'] != record['selected_threshold']['decision_threshold'] or freeze['threshold'] not in THRESHOLDS:
        raise ValueError('Frozen threshold differs from validation evidence')
    pipeline = joblib.load(artifact)
    if list(pipeline.classes_) != freeze['class_labels']:
        raise ValueError('Class ordering changed')
    return pipeline, freeze


def predict_booking(pipeline, booking, config, threshold):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid threshold')
    row = validate_booking_input('classification', booking, config=config)
    p = float(probabilities(pipeline, row)[0])
    return {'is_canceled': int(p >= threshold), 'cancellation_probability': p, 'decision_threshold': threshold}


def develop(root, out, config, *, smoke=False):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    out.mkdir(parents=True, exist_ok=False)
    data = load_training_data('classification', root, config=config)
    X, y = get_task_data('classification', root, 'validation', config=config)
    rows, thresholds, curves = [], [], []
    best = None
    for index, (name, model, family, dense, space, stage, representation) in enumerate(candidates()):
        if smoke and stage == 'tuned':
            continue
        print(f'Running {name}', flush=True)
        result = run_search(data, model, space, config=config, project_root=root,
                            model_family=family, representation=representation,
                            pca_components=.95, require_dense=dense, stage=stage, command=COMMAND + (' --smoke' if smoke else ''))
        cv = result.record
        save_result(cv, out / f'{name}_cv.json', overwrite=False)
        scores = probabilities(result.pipeline, X)
        fixed = metrics_for(y, scores, .5)
        chosen, trials = threshold_choice(y, scores)
        for trial in trials:
            thresholds.append(dict(candidate=name, threshold=trial['decision_threshold'], **trial['metrics']))
        figure = out / f'{name}_confusion.png'
        display = ConfusionMatrixDisplay(np.array(fixed['confusion_matrix']), display_labels=[0, 1])
        display.plot(); display.ax_.set_title(f'{name} — threshold 0.5')
        display.figure_.savefig(figure, bbox_inches='tight'); plt.close(display.figure_)
        record = dict(cv, evaluation_subset='validation', validation_set_evaluated=True,
                      selection_rule=RULE, **fixed, selected_threshold=chosen, figure_paths=[str(figure.relative_to(root)) if figure.is_relative_to(root) else str(figure)])
        record['classification_decision'] = dict(method='predict_proba >= decision_threshold',
            positive_class=1, class_labels=result.pipeline.classes_.tolist(),
            fixed_threshold=0.5, threshold_selection_pool='validation')
        record['row_counts'] = dict(train=len(data.y), validation=len(y))
        record['limitations'] = [
            'CV chooses hyperparameters using estimator.predict; validation chooses candidate and threshold.',
            'Validation scores are selection estimates and may be optimistic after multiple comparisons.',
            'H2 is a later snapshot; booking-entry timing and future-period generalization remain provisional.']
        save_result(record, out / f'{name}_validation.json', overwrite=False)
        rows.append(dict(candidate=name, cv_f1=cv['metrics']['primary_cv_score'], fit_seconds=cv['train_seconds'], search_seconds=cv['search_seconds'], **fixed['metrics'], selected_threshold=chosen['decision_threshold'], selected_f1=chosen['metrics']['f1']))
        curves.append((name, scores))
        key = (chosen['metrics']['f1'], -abs(chosen['decision_threshold']-.5), -index, -chosen['decision_threshold'])
        if best is None or key > best[0]:
            best = (key, name, result.pipeline, chosen)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'comparison.csv', index=False)
    pd.DataFrame(thresholds).to_csv(out / 'threshold_comparison.csv', index=False)
    ax = table.set_index('candidate')[['cv_f1', 'f1', 'selected_f1']].plot.barh()
    ax.set_xlabel('F1'); ax.figure.tight_layout(); ax.figure.savefig(out / 'comparison.png'); plt.close(ax.figure)
    for label, curve_fn, xname, yname in [('roc', roc_curve, 'False positive rate', 'True positive rate'), ('pr', precision_recall_curve, 'Recall', 'Precision')]:
        fig, ax = plt.subplots()
        for name, scores in curves:
            a, b, _ = curve_fn(y, scores)
            ax.plot(a if label == 'roc' else b, b if label == 'roc' else a, label=name)
        ax.set(xlabel=xname, ylabel=yname); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / f'{label}.png'); plt.close(fig)
    if smoke:
        print('Smoke run only: no model freeze or test authorization.', flush=True)
        return
    _, name, pipeline, chosen = best
    artifact = out / 'classification.joblib'
    joblib.dump(pipeline, artifact, compress=3)
    restored = joblib.load(artifact)
    np.testing.assert_array_equal(probabilities(pipeline, X), probabilities(restored, X))
    threshold = chosen['decision_threshold']
    freeze = dict(candidate=name, selection_rule=RULE, fit_pool='train', features=list(X.columns),
                  checksum_scheme='sha256; JSON/YAML/CSV normalize CRLF to LF',
                  contribution_owner='Youssef Gerges',
                  threshold=threshold, positive_class=1, class_labels=pipeline.classes_.tolist(),
                  artifact_sha256=checksum(artifact), validation_record_sha256=checksum(out / f'{name}_validation.json'),
                  config_sha256=checksum(root / 'config.yaml'),
                  manifest_sha256=checksum(root / config['paths']['data_outputs'] / 'split_manifest.csv'))
    write_json(out / 'freeze.json', freeze)
    print(f'Frozen {name}, threshold={threshold}, validation F1={chosen["metrics"]["f1"]:.6f}', flush=True)


def final(root, out, config, *, approved=False):
    if not approved:
        raise ValueError('Final evaluation requires explicit approval of frozen selection')
    destination = out / 'final_test.json'
    if destination.exists():
        raise FileExistsError(destination)
    pipeline, freeze = load_classification(out)
    if checksum(root / 'config.yaml') != freeze['config_sha256'] or checksum(root / config['paths']['data_outputs'] / 'split_manifest.csv') != freeze['manifest_sha256']:
        raise ValueError('Frozen config or manifest changed')
    record = json.loads((out / (freeze['candidate'] + '_validation.json')).read_text(encoding='utf-8'))
    X, y = get_task_data('classification', root, 'test', config=config)
    if list(X.columns) != freeze['features']:
        raise ValueError('Feature order changed')
    record.update(metrics_for(y, probabilities(pipeline, X), freeze['threshold']))
    record.update(evaluation_subset='test', stage='final', selection_complete=True, test_set_evaluated=True,
                  command='python -m src.classification.milestone2 final', freeze=freeze, figure_paths=[],
                  limitations=['H2 is a later snapshot; booking-entry timing remains provisional.', 'Group-random test does not measure future-period drift.'])
    record['classification_decision']['decision_threshold'] = freeze['threshold']
    record['row_counts']['test'] = len(y)
    save_result(record, destination, overwrite=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['develop', 'final'])
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/classification_m2')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--approved-final', action='store_true', help='Confirm team approval of frozen selection before test access')
    args = parser.parse_args()
    if args.stage == 'final' and (not args.approved_final or args.smoke):
        parser.error('Final evaluation requires --approved-final after review; no smoke flag.')
    if args.smoke and args.output == ROOT / 'outputs/classification_m2':
        parser.error('Use --output outputs/tmp/classification_smoke for smoke runs.')
    config = load_config(ROOT / 'config.yaml')
    with threadpool_limits(limits=1):
        if args.stage == 'develop':
            develop(ROOT, args.output.resolve(), config, smoke=args.smoke)
        else:
            final(ROOT, args.output.resolve(), config, approved=args.approved_final)
