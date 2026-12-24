"""Bind a joint author checkpoint to its actual parents and the frozen feature archive."""
from pathlib import Path

from src.data.history.sources import digest
from src.infrastructure.cache import digest as request_digest
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json
from .adapter import require
from . import combined


def verify(data_ref, directory, record, source):
    # The material guard already verifies file contents against the evidence table.
    cfg = read_json(directory/'config.json')
    assets = record['asset_files']
    paths = source['files']
    evidence = record['evidence_files']

    def fingerprint(name):
        return evidence[paths[name]]

    def doc(name):
        require(paths[name] in evidence, 'Unbound training input')
        return read_json(Path(paths[name]))

    require(record['isolation']==source['origin']=='paired_archive_v1'
            and cfg['mode']=='jev_joint_mlx' and source['recipe']=='joint_single_rank_v1'
            and data_ref==record['data_ref']==source['data']
            and cfg['assets']==dict(assets, **{'learning.json':sha256_file(directory/'learning.json')})
            and digest({k:v for k,v in cfg.items() if k not in ('assets','prompt_sha256')})==source['behavior'],
            'Joint Judge version or data binding differs')
    first, second, third = [doc(s+'_recipe') for s in ('personal','paired','joint')]
    f, s, t = [doc(k+'_done') for k in ('personal','paired','joint')]
    teacher = doc('teacher')
    binding = teacher['binding']
    model = cfg['runtime']
    files = dict(binding['weights'], **{'config.json':binding['config'],'tokenizer.json':second['tokenizer']})
    require(model['files']==files and model['revision']==binding['recipe']['revision']
            and all(evidence[str(Path(model['model'])/k)]==v for k,v in files.items())
            and first['parent_binding']==second['parent_binding']==binding
            and first['lora']==second['lora']==third['lora']==binding['recipe']['lora']
            and first['tokenizer']==second['tokenizer']
            and binding['corpus']==fingerprint('corpus') and binding['training']==fingerprint('trainer')
            and doc('corpus')['splits']['train']['sha256']==fingerprint('distillation')
            and teacher['status']=='complete' and teacher['seen']==teacher['total']
            and f['parent']==first['parent']==teacher['adapter_sha256']==fingerprint('teacher_adapter'),
            'Joint Judge distillation source or backbone mismatch')
    require(first['source']['source']==fingerprint('first_config')
            and first['source']['training']==doc('first_config')['training']==digest(doc('personal_data'))
            and f['checkpoint']==second['personal_checkpoint']
            and f['checkpoint']['sha256']==doc('checkpoint')['sha256']==fingerprint('personal_state')
            and doc('checkpoint')['binding']==first and doc('checkpoint')['step']==f['checkpoint']['step']
            and f['adapter']==s['parent']==second['parent']==fingerprint('personal_adapter')
            and second['manifest']==fingerprint('pairs') and second['source']['source']==fingerprint('reference')
            and second['source']['training']==doc('pairs')['sha256']==fingerprint('paired_data')
            and second['samples']==s['total']==doc('pairs')['pairs']
            and s['step']==second['updates'] and third['previous']==fingerprint('paired_recipe')
            and s['adapter']==t['parent']==third['parent']==fingerprint('paired_adapter'),
            'Joint Judge personal checkpoint or paired archive mismatch')
    inventory, training = doc('inventory'), doc('training')
    protocol = training['protocol']
    extractor = cfg['extractor']
    require(data_ref==inventory['data']
            and record['development']==source['development']==inventory['sources']['judge_development']
            and record['fixed']==source['fixed']==inventory['sources']['fixed_test']
            and inventory['paired']==second['source']['training']
            and training['ready'] and training['status']=='complete'
            and inventory['pairs_sha256']==training['source']==fingerprint('blind_pairs')
            and protocol['inventory']==fingerprint('inventory')
            and third['source']['manifest']==fingerprint('training')
            and third['source']['training']==training['sha256']==fingerprint('joint_data')
            and third['program']==fingerprint('joint_trainer')
            and third['objective']==second['objective']==source['recipe']
            and third['phase']=='deepseek_stage3' and t['step']==third['updates']
            and third['samples']==training['pairs']==training['events']==t['total']
            and t['adapter']==fingerprint('joint_adapter')==assets['adapter.safetensors']
            and assets['paired.json']==fingerprint('joint_recipe'),
            'Incomplete or mismatched joint training chain')
    require(protocol['model']==third['source']['provider']==extractor['feature_llm']
            and protocol['client']==extractor['client']
            and protocol['after_truncation']==extractor['after_truncation']
            and protocol['protocol']==combined.PROTOCOL==cfg['extraction_protocol']
            and protocol['format']==request_digest((directory/'prompt.md').read_text())
            and cfg['share_ref']==extractor['share_ref'] and cfg['share_sha256']==extractor['share_sha256']
            and assets['base_layout.json']==fingerprint('layout')
            and doc('columns')==doc('channel')['feature_names'] and len(doc('columns'))==392
            and fingerprint('columns')==second['source']['columns']==third['source']['columns']==training['columns']
            and first['question']==second['question']==third['question']==digest(read_json(directory/'question.json'))
            and model['echo']==doc('echo')['delta']==doc('reference')['echo'],
            'Joint Judge prompt, tokenizer question or feature layout mismatch')
