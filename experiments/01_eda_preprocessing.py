"""EDA and pooled fragrance notes; retain standalone legacy markers for 415 features."""
import re
import unicodedata
from collections import Counter
import pandas as pd
from common import cfg, save_json


def clean_notes(value):
    if pd.isna(value):
        return []
    # Preserve Unicode letters and digits; punctuation becomes a separator inside a phrase.
    value = unicodedata.normalize('NFC', str(value)).casefold()
    tokens = []
    for note in re.split(r'[;,]', value):
        note = ''.join(c if c.isalnum() else ' ' for c in note)
        note = '_'.join(note.split())
        if note:
            tokens.append(note)
    return list(dict.fromkeys(tokens))  # deduplicate within the same tier only


def main():
    raw = pd.read_csv(cfg.DATA, dtype={'id': str})
    required = ['id', 'name', *cfg.NOTE_COLUMNS, cfg.EXTERNAL_LABEL, 'character']
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    if raw.id.isna().any() or raw.id.str.strip().eq('').any() or raw.id.duplicated().any():
        raise ValueError('ID must be unique and nonempty. Resolve duplicate/missing IDs first.')
    pd.DataFrame({'column': raw.columns, 'dtype': raw.dtypes.astype(str).values,
                  'missing': raw.isna().sum().values,
                  'missing_percent': raw.isna().mean().values * 100}).to_csv(cfg.PRE/'eda_columns.csv', index=False)
    data = raw.copy()
    for col, prefix in cfg.NOTE_COLUMNS.items():
        data[prefix + '_clean'] = data[col].map(lambda x: ' '.join(clean_notes(x)))
    cols = [p + '_clean' for p in cfg.NOTE_COLUMNS.values()]
    complete = data[cols].ne('').all(axis=1)
    data.loc[~complete].to_csv(cfg.PRE/'excluded_incomplete_pyramid.csv', index=False)
    data = data.loc[complete].copy().reset_index(drop=True)
    data['combined_notes'] = [' '.join(f'{p} {v}' for p, v in zip(cfg.NOTE_COLUMNS.values(), row))
                              for row in data[cols].itertuples(index=False, name=None)]
    data.to_csv(cfg.PRE/'cleaned.csv', index=False)
    data[cfg.EXTERNAL_LABEL].value_counts().rename_axis('family').reset_index(name='count').to_csv(cfg.PRE/'family_distribution.csv', index=False)
    rows = []
    for p in cfg.NOTE_COLUMNS.values():
        counts = Counter(note for v in data[p+'_clean'] for note in v.split())
        rows.extend({'tier': p, 'note': n, 'count': c} for n,c in counts.most_common())
    pd.DataFrame(rows).to_csv(cfg.PRE/'note_frequency_by_tier.csv', index=False)
    stats = {'raw_rows': len(raw), 'raw_columns': len(raw.columns), 'duplicate_rows': int(raw.duplicated().sum()),
             'retained_rows': len(data), 'excluded_incomplete_pyramid': int((~complete).sum()),
             'missing_by_tier_after_cleaning': {c: int((~raw[c].map(lambda x: bool(clean_notes(x)))).sum()) for c in cfg.NOTE_COLUMNS}}
    save_json(cfg.PRE/'eda_summary.json', stats)
    print('EDA:', stats)

if __name__ == '__main__':
    main()
