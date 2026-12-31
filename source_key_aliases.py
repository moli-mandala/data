"""Preserve public IDs when a reviewed source correction rejoins parse fragments."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def apply_source_key_aliases(aliases, previous_registry, next_registry, active_ids, paths=None):
    paths = paths if paths is not None else sorted((ROOT / 'data/other/form_aliases').glob('*.csv'))
    active_keys = {r['Source_Key']: r['Form_ID'] for r in next_registry
                   if r.get('Status') == 'active' and r.get('Source_Key')}
    previous = defaultdict(set)
    known_ids = set()
    for row in previous_registry:
        known_ids.add(row['Form_ID'])
        if row.get('Source_Key'):
            previous[row['Source_Key']].add(row['Form_ID'])
    replacements = {}
    for path in paths:
        with Path(path).open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                # A row that never had a source key is retired by its public ID instead.
                retired_id = row.get('Retired_Form_ID') or ''
                # So is a word that has no source key and takes over the address of another row.
                target_id = row.get('Target_Form_ID') or ''
                old, target = retired_id or row['Retired_Source_Key'], target_id or row['Target_Source_Key']
                if old == target or not row['Reason'].strip():
                    raise ValueError(f'{path}: invalid source alias {old}')
                target_id = target_id if target_id in active_ids else active_keys.get(target)
                if not target_id:
                    raise ValueError(f'{path}: missing active source alias target {target}')
                if old in active_keys:
                    raise ValueError(f'{path}: cannot alias still-active source key {old}')
                if retired_id and known_ids and retired_id not in known_ids:
                    raise ValueError(f'{path}: unknown retired ID {retired_id}')
                for old_id in [retired_id] if retired_id else previous[old]:
                    if old_id == target_id:
                        continue
                    if old_id in active_ids:
                        raise ValueError(f'{path}: source alias would replace active ID {old_id}')
                    if replacements.get(old_id, target_id) != target_id:
                        raise ValueError(f'{path}: conflicting source alias for {old_id}')
                    replacements[old_id] = target_id
    # Existing legacy URLs that ended at a retired opaque ID must follow it too.
    for alias, target in list(aliases.items()):
        if target in replacements:
            aliases[alias] = replacements[target]
    aliases.update(replacements)
    return len(replacements)
