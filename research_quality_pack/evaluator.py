"""Structural smoke evaluator. Semantic acceptance requires human/source review."""
import argparse
import json
from pathlib import Path


def evaluate(case, result):
    issues = []
    if result.get('status') not in ('complete', 'partial', 'failed', 'clarification'):
        issues.append('invalid status')
    if result.get('status') in ('complete', 'partial') and not str(result.get('answer', '')).strip():
        issues.append('missing answer')
    if result.get('status') in ('partial', 'failed') and not result.get('limitations'):
        issues.append('missing limitations')
    sources = result.get('sources', [])
    ids = [s.get('id') for s in sources]
    if any(not i for i in ids) or len(ids) != len(set(ids)):
        issues.append('missing or duplicate source IDs')
    for claim in result.get('claims', []):
        refs = claim.get('source_ids', [])
        if claim.get('verified') and not refs:
            issues.append('verified claim without source')
        if any(ref not in ids for ref in refs):
            issues.append('unknown citation ID')
    if case['intent'] != 'workflow' and result.get('intent') != case['intent']:
        issues.append('intent mismatch')
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path, help='JSON object keyed by case ID')
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name('cases.json').read_text())
    results = json.loads(args.results.read_text())
    failures = 0
    for case in cases:
        issues = evaluate(case, results[case['id']]) if case['id'] in results else ['not executed']
        failures += bool(issues)
        print(case['id'], ':', '; '.join(issues) if issues else 'structural pass; semantic review pending')
    print(f'{len(cases)-failures}/{len(cases)} structural passes')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
