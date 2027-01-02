"""Preserve public IDs when a reviewed source correction rejoins parse fragments."""
import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIASES = ROOT / 'data/other/form_aliases'
# An entry of CDIAL or one of its numbered head-forms.
CDIAL_NUMBER = re.compile(r'\d+[a-z]?(?:-\d+)?')


def retired_numbers(folder=ALIASES):
    """{old: new} for the entries of CDIAL that have another number now.

    Source files that were linked before keep the old one, as 12642-2 for 12643, and unify_cldf.py reads it so.
    """
    numbers = {}
    for path in sorted(folder.glob('*.csv')):
        with path.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                old = row.get('Retired_Form_ID') or ''
                if CDIAL_NUMBER.fullmatch(old):
                    numbers[old] = row['Target_ID']
    return numbers


def apply_source_key_aliases(aliases, previous_registry, next_registry, active_ids, paths=None):
    paths = paths if paths is not None else sorted(ALIASES.glob('*.csv'))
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
                old, target = retired_id or row['Retired_Source_Key'], row.get('Target_Source_Key') or ''
                # So is a target without one: a dictionary entry (CDIAL 5490) or a donor record.
                target_id = row.get('Target_ID') or ''
                if old in (target, target_id) or bool(target) == bool(target_id) or not row['Reason'].strip():
                    raise ValueError(f'{path}: invalid source alias {old}')
                if target_id:
                    new_id = target_id if target_id in active_ids else aliases.get(target_id)
                    if new_id not in active_ids:
                        raise ValueError(f'{path}: missing active target {target_id}')
                elif target not in active_keys:
                    raise ValueError(f'{path}: missing active source alias target {target}')
                else:
                    new_id = active_keys[target]
                if old in active_keys:
                    raise ValueError(f'{path}: cannot alias still-active source key {old}')
                # The registry has the words, and no entry of CDIAL.
                if retired_id and known_ids and not CDIAL_NUMBER.fullmatch(retired_id) and retired_id not in known_ids:
                    raise ValueError(f'{path}: unknown retired ID {retired_id}')
                for old_id in [retired_id] if retired_id else previous[old]:
                    if old_id == new_id:
                        continue
                    if old_id in active_ids:
                        raise ValueError(f'{path}: source alias would replace active ID {old_id}')
                    if replacements.setdefault(old_id, new_id) != new_id:
                        raise ValueError(f'{path}: conflicting source alias for {old_id}')
    # Existing legacy URLs that ended at a retired opaque ID must follow it too.
    for alias, target in list(aliases.items()):
        if target in replacements:
            aliases[alias] = replacements[target]
    aliases.update(replacements)
    return len(replacements)
